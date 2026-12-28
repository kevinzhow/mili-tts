#!/usr/bin/env python3
"""Standalone stage-by-stage training step micro-profiler for mili_tts_zh.

Times encode/prosody/decode, vocoder (full vs cropped), spectral_loss, critics, gan_scale, backward,
and optimizer step separately across FP32, BF16, cropped+BF16, and cropped+BF16+compile modes.
Ready for both CPU dry-runs (CUDA_VISIBLE_DEVICES='') and CUDA GPU profiling.
"""
import argparse
import json
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.losses import (
    WEIGHTS,
    Discriminators,
    TrainingSystem,
    autocast_ctx,
    crop_vocoder_inputs,
    crops,
    discriminator_loss,
    generator_gan_loss,
    masked_mean,
    masked_std,
    resolve_gan_scale,
)
from mili_tts.mili_tts_zh.train import RECIPE, apply_compile


def make_synthetic_batch(cfg: Config, batch_size: int, frames_per_utt: int, device: str) -> dict:
    """Create a realistic synthetic Mandarin zh-l1-1 batch matching BucketSampler shapes."""
    tok_len = max(12, frames_per_utt // 12)
    tokens = torch.randint(13, 72, (batch_size, tok_len), dtype=torch.long, device=device)
    tokens[:, 0] = 1  # <bos>
    tokens[:, -1] = 2  # <eos>
    stress = torch.zeros_like(tokens)
    is_final = tokens >= 34
    stress[is_final] = torch.randint(1, 6, (int(is_final.sum().item()),), dtype=torch.long, device=device)

    base_dur = frames_per_utt // tok_len
    durations = torch.full((batch_size, tok_len), base_dur, dtype=torch.long, device=device)
    durations[:, -1] += frames_per_utt - int(durations[0].sum().item())

    return {
        "tokens": tokens,
        "stress": stress,
        "durations": durations,
        "token_lengths": torch.full((batch_size,), tok_len, dtype=torch.long, device=device),
        "frame_lengths": torch.full((batch_size,), frames_per_utt, dtype=torch.long, device=device),
        "voices": torch.randint(0, len(cfg.voices), (batch_size,), dtype=torch.long, device=device),
        "wave": torch.randn(batch_size, frames_per_utt * cfg.hop, dtype=torch.float32, device=device) * 0.1,
        "mel": torch.randn(batch_size, frames_per_utt, cfg.n_mels, dtype=torch.float32, device=device),
        "prosody": torch.stack(
            (
                torch.zeros(batch_size, frames_per_utt, device=device),
                torch.ones(batch_size, frames_per_utt, device=device),
                torch.zeros(batch_size, frames_per_utt, device=device),
            ),
            dim=-1,
        ),
        "pitch_trusted": torch.ones(batch_size, frames_per_utt, dtype=torch.float32, device=device),
    }


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def profile_mode(
    mode: str,
    device: str,
    batch_size: int,
    frames_per_utt: int,
    warmup: int,
    steps: int,
    crop_frames: int,
    gan_active: bool,
    gan_scale_every: int,
) -> dict:
    amp = "bf16" if "bf16" in mode else None
    use_crop = crop_frames if "crop" in mode else 0
    use_compile = "compile" in mode

    cfg = Config(voices=tuple(f"spk_{i:03d}" for i in range(16)))
    system = TrainingSystem(cfg).to(device)
    critics = Discriminators().to(device)
    if use_compile:
        apply_compile(system)

    cuda = device.startswith("cuda")
    adam_extra = {"fused": True} if cuda else {}
    optimizer = torch.optim.AdamW(system.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.01, **adam_extra)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.0, **adam_extra)

    recipe = dict(RECIPE)
    recipe["gan_start"] = 0 if gan_active else 10**9
    recipe["gan_scale_every"] = gan_scale_every
    gan_state = {"scale": None, "last_step": None}
    batch = make_synthetic_batch(cfg, batch_size, frames_per_utt, device)

    if cuda:
        torch.cuda.reset_peak_memory_stats()

    stages = ("encode_prosody_decode", "vocoder", "spectral_loss", "critics", "gan_scale", "backward", "optimizer", "total_step")
    timings = {s: [] for s in stages}
    m = system.model

    for it in range(warmup + steps):
        step_num = it
        _sync(device)
        t_step0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        # Stage 1: encode + duration + expand + prosody + decode + mel_head
        t0 = time.perf_counter()
        with autocast_ctx(batch["tokens"].device.type, amp):
            hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"])
            output = m.duration(hidden, token_mask).float()
            present = batch["durations"] > 0
            duration_loss = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
            pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
            pause_loss = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
            frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["voices"])
            prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
            prediction, target = prediction.float(), batch["prosody"]
            trusted = batch["pitch_trusted"]
            pitch_loss = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
            sung = frame_mask * target[..., 1] * trusted
            enough = (sung.sum(1) >= 10).float()
            pitch_spread = masked_mean((masked_std(prediction[..., 0], sung) - masked_std(target[..., 0], sung)).abs(), enough)
            voicing_loss = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
            energy_loss = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
            acoustic = m.decode(prosody_hidden, target.to(prosody_hidden.dtype), frame_mask)
            mel_target = (batch["mel"] - cfg.mel_mean) / cfg.mel_scale
            mel_head_loss = masked_mean((system.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        _sync(device)
        t_enc = (time.perf_counter() - t0) * 1000.0

        # Stage 2: SourceFilter vocoder (full vs cropped)
        t0 = time.perf_counter()
        if use_crop > 0:
            ac_in, f0_log_in, target_wave, voc_lengths, _ = crop_vocoder_inputs(
                acoustic, target[..., 0], batch["wave"], lengths, cfg.hop, use_crop
            )
        else:
            ac_in, f0_log_in, target_wave, voc_lengths = acoustic, target[..., 0], batch["wave"], lengths
        phase = 2 * math.pi * torch.rand(len(voc_lengths), device=device)
        wave = m.vocoder(ac_in, m.frequency(f0_log_in), voc_lengths, phase=phase)
        _sync(device)
        t_voc = (time.perf_counter() - t0) * 1000.0

        # Stage 3: Deduplicated SpectralLoss
        t0 = time.perf_counter()
        stft, mel = system.spectral(wave, target_wave, voc_lengths * cfg.hop)
        _sync(device)
        t_spec = (time.perf_counter() - t0) * 1000.0

        loss = (
            WEIGHTS["duration"] * duration_loss
            + WEIGHTS["pause"] * pause_loss
            + WEIGHTS["pitch"] * pitch_loss
            + WEIGHTS["pitch_spread"] * pitch_spread
            + WEIGHTS["voicing"] * voicing_loss
            + WEIGHTS["energy"] * energy_loss
            + WEIGHTS["mel_head"] * mel_head_loss
            + WEIGHTS["stft"] * stft
            + WEIGHTS["mel"] * mel
        )
        recon = WEIGHTS["stft"] * stft + WEIGHTS["mel"] * mel

        # Stage 4 & 5: Critics + gan_scale (when GAN active)
        t_crit = 0.0
        t_gscale = 0.0
        if gan_active:
            t0 = time.perf_counter()
            fake, real, index = crops(wave, target_wave, voc_lengths * cfg.hop, recipe["crop_samples"], recipe["crops"])
            critic_optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(batch["tokens"].device.type, amp):
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
            critic_optimizer.step()
            critics.requires_grad_(False)
            with autocast_ctx(batch["tokens"].device.type, amp):
                with torch.no_grad():
                    real_features = critics(real)
                adv, fm = generator_gan_loss(real_features, critics(fake))
            gan = adv + recipe["feature_matching"] * fm
            _sync(device)
            t_crit = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            scale = resolve_gan_scale(recon, gan, wave, index, step_num, recipe, gan_state)
            loss = loss + scale * gan
            _sync(device)
            t_gscale = (time.perf_counter() - t0) * 1000.0

        # Stage 6: Generator backward
        t0 = time.perf_counter()
        loss.backward()
        if gan_active:
            critics.requires_grad_(True)
        _sync(device)
        t_bwd = (time.perf_counter() - t0) * 1000.0

        # Stage 7: Clip + optimizer step
        t0 = time.perf_counter()
        nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        _sync(device)
        t_opt = (time.perf_counter() - t0) * 1000.0
        t_tot = (time.perf_counter() - t_step0) * 1000.0

        if it >= warmup:
            timings["encode_prosody_decode"].append(t_enc)
            timings["vocoder"].append(t_voc)
            timings["spectral_loss"].append(t_spec)
            timings["critics"].append(t_crit)
            timings["gan_scale"].append(t_gscale)
            timings["backward"].append(t_bwd)
            timings["optimizer"].append(t_opt)
            timings["total_step"].append(t_tot)

    med = {k: round(statistics.median(v), 2) for k, v in timings.items()}
    peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if cuda else 0.0
    return {
        "mode": mode,
        "device": device,
        "amp": amp or "fp32",
        "vocoder_crop_frames": use_crop,
        "compile": use_compile,
        "gan_active": gan_active,
        "gan_scale_every": gan_scale_every,
        "batch_frames": batch_size * frames_per_utt,
        "peak_vram_mib": peak_mib,
        "median_ms": med,
        "steps_per_sec": round(1000.0 / max(med["total_step"], 1e-6), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-by-stage training step micro-profiler for mili_tts_zh.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--frames-per-utt", type=int, default=300)
    parser.add_argument("--crop-frames", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--gan", action="store_true", help="include adversarial critics + gan_scale")
    parser.add_argument("--gan-scale-every", type=int, default=10)
    parser.add_argument("--modes", default="fp32,bf16,crop_bf16,crop_bf16_compile")
    args = parser.parse_args()

    results = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        res = profile_mode(
            mode=mode,
            device=args.device,
            batch_size=args.batch_size,
            frames_per_utt=args.frames_per_utt,
            warmup=args.warmup,
            steps=args.steps,
            crop_frames=args.crop_frames,
            gan_active=args.gan,
            gan_scale_every=args.gan_scale_every,
        )
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)

    base_ms = results[0]["median_ms"]["total_step"]
    print("\nMode                 | Enc/Dec | Vocoder | SpecLoss | Critics | GanScale | Backward | Optim | Total ms | Speedup | VRAM MiB")
    print("-" * 124)
    for r in results:
        m = r["median_ms"]
        sp = base_ms / max(m["total_step"], 1e-6)
        print(
            f"{r['mode']:<20} | {m['encode_prosody_decode']:7.2f} | {m['vocoder']:7.2f} | {m['spectral_loss']:8.2f} | "
            f"{m['critics']:7.2f} | {m['gan_scale']:8.2f} | {m['backward']:8.2f} | {m['optimizer']:5.2f} | "
            f"{m['total_step']:8.2f} | {sp:6.2f}x | {r['peak_vram_mib']:8.1f}"
        )


if __name__ == "__main__":
    main()
