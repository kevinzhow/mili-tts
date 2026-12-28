"""Unit tests for all M2 training speedups:
  1. Deduplicated SpectralLoss exact numerical parity (atol=1e-6).
  2. Vocoder frame cropping (--vocoder-crop-frames) interior-frame parity & short/long mixed batches.
  3. Configurable --gan-scale-every EMA caching + --lr-schedule cosine + BF16 AMP step.
  4. Bounded int16-waveform LRU AnnotatedDataset + multi-worker DataLoader.
  5. Cross-lingual --warm-start-from against a synthetic ja-l1-1 checkpoint (0 NaN).
"""
import math
from pathlib import Path

import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset, BucketSampler, make_batch_loader
from mili_tts.mili_tts_zh.losses import (
    Discriminators,
    SpectralLoss,
    TrainingSystem,
    crop_vocoder_inputs,
    learning_rate,
    magnitude,
    optimize_step,
    resolve_gan_scale,
)
from mili_tts.mili_tts_zh.model import PHASE_STEPS, SourceFilter
from mili_tts.mili_tts_zh.text import SYMBOL_TO_ID, annotation_identity
from mili_tts.mili_tts_zh.train import LANGUAGE_SPECIFIC_KEYS, RECIPE, warm_start_from_state


def test_spectral_loss_dedup_exact_numerical_parity():
    torch.manual_seed(0)
    spec = SpectralLoss(sample_rate=24000)
    pred = torch.randn(2, 24000)
    target = torch.randn(2, 24000)
    lengths = torch.tensor([24000, 18432], dtype=torch.long)

    stft_dedup, mel_dedup = spec(pred, target, lengths)

    # Naive reference computing mel STFT separately (matching original losses.py)
    total = pred.new_zeros((), dtype=torch.float32)
    for fft, hop in spec.resolutions:
        win = getattr(spec, f"window_{fft}")
        p, t = magnitude(pred, fft, hop, win), magnitude(target, fft, hop, win)
        mask = (torch.arange(p.shape[-1])[None] * hop < lengths[:, None]).float()[:, None]
        logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (
            mask.sum() * p.shape[1]
        ).clamp_min(1)
        conv = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
        total = total + logarithmic + conv.mean()
    stft_ref = total / len(spec.resolutions)

    p_mel_ref, t_mel_ref = spec.log_mel(pred), spec.log_mel(target)
    mask_m = (torch.arange(p_mel_ref.shape[-1])[None] * spec.mel[1] < lengths[:, None]).float()[:, None]
    mel_ref = ((p_mel_ref - t_mel_ref).abs() * mask_m).sum() / (mask_m.sum() * p_mel_ref.shape[1]).clamp_min(1)

    assert torch.allclose(stft_dedup, stft_ref, atol=1e-6, rtol=0.0)
    assert torch.allclose(mel_dedup, mel_ref, atol=1e-6, rtol=0.0)


def test_vocoder_crop_matches_full_utterance_interior_and_handles_short_and_long():
    torch.manual_seed(42)
    cfg = Config(voices=("spk0",))
    voc = SourceFilter(cfg).eval()
    # Non-zero weights at realistic model scale so harmonic + noise filters actively shape audio
    with torch.no_grad():
        voc.harmonic.weight.normal_(0.0, 0.01)
        voc.noise.weight.normal_(0.0, 0.01)

    # Mixed batch: utt 0 is long (160 frames > crop=64), utt 1 is short (40 frames < crop=64)
    lengths = torch.tensor([160, 40], dtype=torch.long)
    t_max = int(lengths.max().item())
    acoustic = torch.randn(2, t_max, cfg.channels)
    log_f0 = torch.full((2, t_max), 0.1)  # constant F0 so exact starting phase is analytical
    f0_hz = (cfg.pitch_reference_hz * torch.exp(log_f0)).clamp(cfg.f0_min, cfg.f0_max)
    target_wave = torch.randn(2, t_max * cfg.hop)
    full_noise = torch.randn(2, t_max * cfg.hop)

    # Full-utterance vocoding
    full_wave = voc(acoustic, f0_hz, lengths, noise=full_noise, phase=torch.zeros(2))

    # Deterministic crop: utt 0 starts at frame 40 (len 64), utt 1 starts at frame 0 (len 40)
    crop_frames = 64
    starts = torch.tensor([40, 0], dtype=torch.long)
    ac_c, f0_log_c, wave_c, crop_lengths, used_starts = crop_vocoder_inputs(
        acoustic, log_f0, target_wave, lengths, cfg.hop, crop_frames, starts=starts
    )
    assert crop_lengths.tolist() == [64, 40]
    assert ac_c.shape == (2, 64, cfg.channels)
    assert wave_c.shape == (2, 64 * cfg.hop)

    # Slice the exact matching noise and compute exact accumulated pulse phase at start frame
    f0_hz_c = (cfg.pitch_reference_hz * torch.exp(f0_log_c)).clamp(cfg.f0_min, cfg.f0_max)
    crop_noise = torch.zeros(2, 64 * cfg.hop)
    init_phase = torch.zeros(2)
    for i in range(2):
        s_f = int(used_starts[i].item())
        seg_l = int(crop_lengths[i].item())
        crop_noise[i, : seg_l * cfg.hop] = full_noise[i, s_f * cfg.hop : (s_f + seg_l) * cfg.hop]
        # Exact float32 cumsum phase accumulation matching pulse_train()
        within = torch.cumsum(torch.full((cfg.hop,), float(f0_hz[i, 0].item()) / cfg.sample_rate, dtype=torch.float32), dim=0)
        frame_cycles = float(within[-1].item())
        step_int = round((frame_cycles - math.floor(frame_cycles)) * PHASE_STEPS)
        cyc_start = ((s_f * step_int) % PHASE_STEPS) / PHASE_STEPS
        init_phase[i] = 2.0 * math.pi * cyc_start

    crop_wave = voc(ac_c, f0_hz_c, crop_lengths, noise=crop_noise, phase=init_phase)

    # Compare interior frames [2 : N-2] on long utt (utt 0) and full valid range on short utt (utt 1)
    margin = 2 * cfg.hop
    s0 = int(used_starts[0].item()) * cfg.hop
    n0 = int(crop_lengths[0].item()) * cfg.hop
    ref_seg = full_wave[0, s0 + margin : s0 + n0 - margin]
    diff_long = (crop_wave[0, margin : n0 - margin] - ref_seg).abs().max().item()
    rel_long = diff_long / max(float(ref_seg.abs().max().item()), 1e-6)
    # Pulse-train float32 phase addition (cycles + phase / 2pi) introduces ~2e-4 (-74 dB) rounding on harmonic peaks.
    assert diff_long < 5e-4 and rel_long < 5e-4, f"long utt interior mismatch: abs={diff_long}, rel={rel_long}"

    n1 = int(crop_lengths[1].item()) * cfg.hop
    diff_short = (crop_wave[1, :n1] - full_wave[1, :n1]).abs().max().item()
    assert diff_short < 1e-5, f"short utt mismatch: {diff_short}"


def test_cosine_lr_gan_scale_every_and_bf16_cropped_step():
    # Cosine schedule hits warmup peak then decays cleanly to min_lr_ratio
    lr_start = learning_rate(0, 3e-4, warmup=10, half_life=100, schedule="cosine", total_steps=100, min_lr_ratio=0.05)
    lr_peak = learning_rate(10, 3e-4, warmup=10, half_life=100, schedule="cosine", total_steps=100, min_lr_ratio=0.05)
    lr_end = learning_rate(100, 3e-4, warmup=10, half_life=100, schedule="cosine", total_steps=100, min_lr_ratio=0.05)
    assert math.isclose(lr_start, 3e-5, rel_tol=1e-5)
    assert math.isclose(lr_peak, 3e-4, rel_tol=1e-5)
    assert math.isclose(lr_end, 3e-4 * 0.05, rel_tol=1e-5)

    # End-to-end step with vocoder_crop_frames=48, gan_scale_every=5, amp=bf16 on CPU
    cfg = Config(voices=("spk0",))
    system = TrainingSystem(cfg)
    critics = Discriminators()
    opt = torch.optim.AdamW(system.parameters(), lr=3e-4)
    c_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4)

    batch = {
        "tokens": torch.tensor([[1, 13, 34, 14, 35, 2], [1, 15, 36, 2, 0, 0]], dtype=torch.long),
        "stress": torch.tensor([[0, 0, 1, 0, 2, 0], [0, 0, 3, 0, 0, 0]], dtype=torch.long),
        "durations": torch.tensor([[10, 15, 30, 15, 30, 10], [8, 12, 16, 8, 0, 0]], dtype=torch.long),
        "token_lengths": torch.tensor([6, 4], dtype=torch.long),
        "frame_lengths": torch.tensor([110, 44], dtype=torch.long),
        "voices": torch.tensor([0, 0], dtype=torch.long),
        "wave": torch.randn(2, 110 * cfg.hop) * 0.1,
        "mel": torch.randn(2, 110, cfg.n_mels),
        "prosody": torch.stack((torch.zeros(2, 110), torch.ones(2, 110), torch.zeros(2, 110)), dim=-1),
        "pitch_trusted": torch.ones(2, 110),
    }
    recipe = {
        **RECIPE,
        "gan_start": 0,
        "gan_scale_every": 5,
        "vocoder_crop_frames": 48,
        "amp": "bf16",
        "lr_schedule": "cosine",
        "total_steps": 20,
    }
    gan_state = {"scale": None, "last_step": None}
    m0 = optimize_step(system, critics, opt, c_opt, batch, step=0, recipe=recipe, gan_state=gan_state)
    assert gan_state["last_step"] == 0 and gan_state["scale"] is not None
    cached_scale = gan_state["scale"]
    m1 = optimize_step(system, critics, opt, c_opt, batch, step=1, recipe=recipe, gan_state=gan_state)
    # Step 1 reused cached scale without recomputing autograd.grad
    assert gan_state["last_step"] == 0
    assert math.isclose(m1["gan_scale"], cached_scale, rel_tol=1e-5)
    assert math.isfinite(m0["loss"]) and math.isfinite(m1["loss"])


def test_bounded_int16_lru_dataset_and_dataloader(tmp_path):
    cfg = Config(voices=("spk0",))
    feat_dir = tmp_path / "features" / "train"
    ann_dir = tmp_path / "annotations"
    feat_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    rows = []
    for i in range(6):
        frames = 40 + i * 4
        wave = torch.sin(torch.linspace(0, 20, frames * cfg.hop)) * 0.5
        torch.save(
            {
                "wave": wave.float(),
                "mel": torch.zeros(frames, cfg.n_mels, dtype=torch.float32),
                "prosody": torch.stack((torch.zeros(frames), torch.ones(frames), torch.zeros(frames)), dim=-1),
            },
            feat_dir / f"c{i}.pt",
        )
        rows.append({
            "id": f"c{i}",
            "split": "train",
            "speaker": "spk0",
            "text": f"测试{i}",
            "text_hash": f"h{i}",
            "path": f"train/c{i}.pt",
            "frames": frames,
            "tokens": [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["b"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]],
            "stress": [0, 0, 1, 0],
            "durations": [4, 10, frames - 18, 4],
            "acoustic": cfg.acoustic_fingerprint,
            "input": annotation_identity(),
            "annotation": "fp_test",
        })
    import json
    (ann_dir / "annotations.json").write_text(json.dumps({"complete": True, "fingerprint": "fp_test"}), encoding="utf-8")
    (ann_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    ds = AnnotatedDataset(ann_dir / "train.jsonl", cfg, cache_max_items=3)
    for i in range(6):
        item = ds[i]
        assert item["wave"].dtype == torch.float32
        assert len(ds._cache) <= 3  # strictly bounded LRU
    # Check int16 round-trip accuracy (< 1/32767)
    cached_item = ds[5]
    assert cached_item["wave"].abs().max().item() <= 0.501
    sampler = BucketSampler(ds.lengths, frame_budget=200, max_batch=3, seed=7)
    loader = make_batch_loader(ds, sampler, num_steps=2, num_workers=2, pin_memory=False)
    batches = list(loader)
    assert len(batches) == 2 and all(b["wave"].ndim == 2 for b in batches)


def test_warm_start_from_cross_lingual_checkpoint(tmp_path):
    # Build a synthetic Japanese ja-l1-1 checkpoint with different token/stress/voice embedding shapes.
    src_cfg = Config(voices=("ja_spk_0", "ja_spk_1"))
    src_system = TrainingSystem(src_cfg)
    src_critics = Discriminators()
    src_state = {k: v.clone() for k, v in src_system.state_dict().items()}
    # Simulate ja-l1-1 vocabulary (56 tokens, 4 pitch values) so embedding shapes differ from zh-l1-1.
    src_state["model.tokens.weight"] = torch.randn(56, src_cfg.channels)
    src_state["model.stress.weight"] = torch.randn(4, src_cfg.channels)
    src_ckpt = tmp_path / "prior_base_last.pt"
    torch.save(
        {
            "system": src_state,
            "critics": src_critics.state_dict(),
            "input": {"layout": "ja-l1-1", "pitch_values": 4},
        },
        src_ckpt,
    )

    cfg = Config(voices=("zh_spk_0", "zh_spk_1", "zh_spk_2"))
    system = TrainingSystem(cfg)
    critics = Discriminators()

    orig_tokens = system.model.tokens.weight.detach().clone()
    orig_stress = system.model.stress.weight.detach().clone()
    orig_voices = system.model.voices.weight.detach().clone()
    orig_frame_voices = system.model.frame_voices.weight.detach().clone()

    info = warm_start_from_state(system, critics, src_ckpt, load_critics=True)
    assert info["source_layout"] == "ja-l1-1"
    assert info["system_transferred"] == len(system.state_dict()) - len(LANGUAGE_SPECIFIC_KEYS)
    assert set(info["system_skipped"]) == set(LANGUAGE_SPECIFIC_KEYS)
    assert info["critics_transferred"] == len(critics.state_dict())
    assert info["critics_skipped"] == []

    # Language/speaker embeddings remain freshly initialized for Mandarin zh-l1-1
    assert torch.equal(system.model.tokens.weight, orig_tokens)
    assert torch.equal(system.model.stress.weight, orig_stress)
    assert torch.equal(system.model.voices.weight, orig_voices)
    assert torch.equal(system.model.frame_voices.weight, orig_frame_voices)

    # Zero NaNs or Infs anywhere in model or critics
    for name, p in list(system.named_parameters()) + list(critics.named_parameters()):
        assert torch.isfinite(p).all(), f"non-finite param {name}"
