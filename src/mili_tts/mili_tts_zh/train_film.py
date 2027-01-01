"""Train a FiLMVoiceAdapterV1 (~126 KiB Q8_0 .film.gguf) on a frozen zh-en-l1-1 trunk.

Loads either a sanitized PyTorch trunk state (`last.pt`, with optional pretrained `mel_head` and
MPD+MRD `critics`) or a standalone safetensors directory (`model.safetensors` + `config.json`),
freezes 100% of trunk parameters, verifies bit-exact trunk immutability via SHA256 before and
after training, and saves resumable checkpoints (`last_film.pt`, `best_film.pt`) plus FP16
safetensors ready for `mili-tts-zh export-film-gguf`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import config as checkpoint
from .config import Config
from .data import AnnotatedDataset, BucketSampler, StepBucketBatchSampler, collate, to_device
from .export_film_gguf import FILM_1D_DTYPES, QUANT_MODES, export_film_gguf
from .film_adapter import FiLMV1Config, FiLMVoiceAdapterV1, MiliTTSV1FiLM, trunk_checksum
from .input_spec import InputSpec, resolve_input_spec
from .losses import (
    Discriminators,
    SpectralLoss,
    autocast_ctx,
    build_unvoiced_harmonic_mask,
    crops as sample_crops,
    default_unvoiced_obstruent_ids,
    generator_gan_loss_fast,
    masked_mean,
    masked_std,
    precompute_mrd_mags,
    run_critics_batched_d,
    run_critics_fast,
    unvoiced_harmonic_loss,
)
from .model import Attention, MiliTTS
from .train import atomic_save, check_leakage, default_device, read_state

FILM_CKPT_FORMAT = 1

DEFAULT_FILM_WEIGHTS: dict[str, float] = {
    "duration": 2.0,
    "pause": 1.5,
    "pitch": 2.0,
    "pitch_spread": 3.0,
    "voicing": 1.0,
    "energy": 1.0,
    "mel_head": 2.0,
    "stft": 8.0,
    "mel": 10.0,
    "unvoiced_harmonic": 5.0,
}


@dataclass
class LoadedTrunk:
    trunk: MiliTTS
    mel_head: nn.Linear | None
    critics_state: dict[str, torch.Tensor] | None
    input_spec: InputSpec
    trunk_sha256: str
    trunk_double_sum: float
    source_kind: str


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad_(False)
    module.eval()


def load_frozen_trunk(trunk_checkpoint: Path | str, device: str | torch.device = "cpu") -> LoadedTrunk:
    """Load and freeze a trunk from `.pt` or a `model.safetensors` + `config.json` folder."""
    path = Path(trunk_checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"trunk checkpoint not found: {path}")

    dev = torch.device(device)
    mel_head: nn.Linear | None = None
    critics_state: dict[str, torch.Tensor] | None = None

    if path.is_dir() or path.suffix == ".safetensors":
        folder = path.parent if path.is_file() else path
        cfg_raw, card, weights = checkpoint.load(folder)
        spec = resolve_input_spec(card["input"])
        cfg = replace(cfg_raw, dropout=0.0)
        trunk = MiliTTS(cfg, input_spec=spec)
        trunk.load_state_dict(weights, strict=True)
        source_kind = "safetensors"
    elif path.suffix == ".pt":
        state = read_state(path, device="cpu")
        cfg_raw = Config.from_dict(state["config"])
        spec = resolve_input_spec(state["input"])
        cfg = replace(cfg_raw, dropout=0.0)
        trunk = MiliTTS(cfg, input_spec=spec)
        sys_sd = state["system"]
        model_sd = {k[6:]: v for k, v in sys_sd.items() if k.startswith("model.")}
        trunk.load_state_dict(model_sd, strict=True)
        mel_sd = {k[9:]: v for k, v in sys_sd.items() if k.startswith("mel_head.")}
        if mel_sd:
            mel_head = nn.Linear(cfg.channels, cfg.n_mels)
            mel_head.load_state_dict(mel_sd, strict=True)
            mel_head.to(dev)
            _freeze_module(mel_head)
        if isinstance(state.get("critics"), dict):
            critics_state = state["critics"]
        source_kind = "pt"
    else:
        raise ValueError(
            f"unsupported trunk checkpoint {path}; pass a .pt state file, a model.safetensors file, "
            "or a directory containing model.safetensors and config.json"
        )

    trunk.to(dev)
    _freeze_module(trunk)
    ck = trunk_checksum(trunk)
    return LoadedTrunk(
        trunk=trunk,
        mel_head=mel_head,
        critics_state=critics_state,
        input_spec=spec,
        trunk_sha256=str(ck["sha256"]),
        trunk_double_sum=float(ck["double_sum"]),
        source_kind=source_kind,
    )


def parse_base_voice_index(raw: str | int | None, voices: tuple[str, ...]) -> int | None:
    """Resolve CLI `--base-voice-index` (`-1`/`mean`, integer index, or trunk voice name)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"base_voice_index must be -1, 'mean', an index, or a voice name; got {raw!r}")
    if isinstance(raw, int):
        if raw == -1:
            return None
        if 0 <= raw < len(voices):
            return raw
        raise ValueError(f"base_voice_index {raw} out of range for trunk voices {voices}")

    text = str(raw).strip()
    if not text or text.lower() in ("mean", "none", "-1"):
        return None
    if text in voices:
        return voices.index(text)
    try:
        idx = int(text)
    except ValueError as exc:
        raise ValueError(
            f"invalid base_voice_index {raw!r}; expected -1, 'mean', an index in 0..{len(voices) - 1}, "
            f"or one of {list(voices)}"
        ) from exc
    if idx == -1:
        return None
    if 0 <= idx < len(voices):
        return idx
    raise ValueError(f"base_voice_index {idx} out of range for trunk voices {voices}")


def set_prosody_dropout(trunk: MiliTTS, p: float, train_mode: bool) -> None:
    """Toggle dropout on frozen duration and prosody_stack modules without unfreezing weights."""
    for mod in (trunk.duration, trunk.prosody_stack):
        for sub in mod.modules():
            if isinstance(sub, nn.Dropout):
                sub.p = p
            elif isinstance(sub, Attention):
                sub.dropout = p
        mod.train(train_mode)


def compute_film_objective(
    wrapper: MiliTTSV1FiLM,
    mel_head: nn.Linear | None,
    spectral: SpectralLoss,
    unv_tokens: torch.Tensor,
    batch: dict[str, Any],
    teacher_prob: float,
    weights: dict[str, float],
    amp: str | None = None,
    random_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    m, c = wrapper.trunk, wrapper.config
    device_type = batch["tokens"].device.type
    with autocast_ctx(device_type, amp):
        hidden, token_mask = wrapper.encode(batch["tokens"], batch["stress"], batch["token_lengths"])
        output = wrapper.duration_logits(hidden, token_mask)
        present = batch["durations"] > 0
        duration = masked_mean(
            (output[..., 0] - torch.log1p(batch["durations"].float())).square(),
            token_mask & present,
        )
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(
            F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"),
            pausable,
        )

        frames, frame_mask, lengths = wrapper.expand(hidden, batch["durations"], token_mask)
        prosody_hidden, prediction = wrapper.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        pitch = masked_mean(
            (prediction[..., 0] - target[..., 0]).abs(),
            frame_mask * (trusted + 0.1 * (1 - trusted)),
        )
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        pred_sp = masked_std(prediction[..., 0], sung)
        rec_sp = masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((pred_sp - rec_sp).abs() + 1.5 * F.relu(rec_sp - pred_sp), enough)
        voicing = masked_mean(
            F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"),
            frame_mask,
        )
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)

        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_prob
        condition = torch.where(teacher[:, None, None], target, MiliTTS.hard_prosody(prediction.detach()))
        acoustic = wrapper.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        if mel_head is not None and float(weights.get("mel_head", 0.0)) > 0.0:
            mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
            mel_head_loss = masked_mean((mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        else:
            mel_head_loss = acoustic.new_zeros((), dtype=torch.float32)

    phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
    wave, harmonic_wave, noise_wave = wrapper.vocode(
        acoustic,
        m.frequency(target[..., 0]),
        lengths,
        phase=phase,
        return_components=True,
    )
    unv_mask = build_unvoiced_harmonic_mask(
        batch["tokens"],
        batch["durations"],
        target[..., 1],
        lengths,
        unv_tokens,
    )
    unv_loss = unvoiced_harmonic_loss(harmonic_wave, batch["wave"], unv_mask, lengths, c.hop)
    stft_loss, mel_loss = spectral(wave, batch["wave"], lengths * c.hop)

    terms = {
        "duration": duration,
        "pause": pause,
        "pitch": pitch,
        "pitch_spread": pitch_spread,
        "voicing": voicing,
        "energy": energy,
        "mel_head": mel_head_loss,
        "stft": stft_loss,
        "mel": mel_loss,
        "unvoiced_harmonic": unv_loss,
    }
    base_loss = sum(float(weights[k]) * v for k, v in terms.items())
    with torch.no_grad():
        pitch_st = masked_mean((prediction[..., 0] - target[..., 0]).abs() * (12.0 / math.log(2.0)), sung)
        spread_ratio = masked_mean(pred_sp / rec_sp.clamp_min(1e-3), enough)
        bsz, s_max = unv_mask.shape
        mf = unv_mask.float()
        eh = (harmonic_wave.float().reshape(bsz, s_max, c.hop).square().sum(-1) * mf).sum()
        en = (noise_wave.float().reshape(bsz, s_max, c.hop).square().sum(-1) * mf).sum()
        unv_sh = eh / (eh + en + 1e-12)
    stats = {
        "base_loss": float(base_loss.item()),
        "duration": float(duration.item()),
        "mel": float(mel_loss.item()),
        "stft": float(stft_loss.item()),
        "pitch_st": float(pitch_st.item()),
        "spread": float(spread_ratio.item()),
        "unv_sh": float(unv_sh.item()),
    }
    return base_loss, wave, lengths, stats


@torch.inference_mode()
def evaluate_film(
    wrapper: MiliTTSV1FiLM,
    mel_head: nn.Linear | None,
    spectral: SpectralLoss,
    unv_tokens: torch.Tensor,
    val_loader: DataLoader,
    device: torch.device,
    weights: dict[str, float],
    amp: str | None = None,
) -> dict[str, float]:
    wrapper.eval()
    set_prosody_dropout(wrapper.trunk, 0.0, train_mode=False)
    tf_mels, tf_stfts, pr_mels, p_sts, sp_rs, unv_shs = [], [], [], [], [], []
    for batch in val_loader:
        batch = to_device(batch, device)
        _, _, _, st_tf = compute_film_objective(
            wrapper, mel_head, spectral, unv_tokens, batch, 1.0, weights, amp=amp, random_phase=False
        )
        _, _, _, st_pr = compute_film_objective(
            wrapper, mel_head, spectral, unv_tokens, batch, 0.0, weights, amp=amp, random_phase=False
        )
        tf_mels.append(st_tf["mel"])
        tf_stfts.append(st_tf["stft"])
        pr_mels.append(st_pr["mel"])
        p_sts.append(st_pr["pitch_st"])
        sp_rs.append(st_pr["spread"])
        unv_shs.append(st_tf["unv_sh"])
    return {
        "val_tf_mel": round(float(np.mean(tf_mels)), 4),
        "val_tf_stft": round(float(np.mean(tf_stfts)), 4),
        "val_pred_mel": round(float(np.mean(pr_mels)), 4),
        "pitch_st": round(float(np.mean(p_sts)), 3),
        "spread": round(float(np.mean(sp_rs)), 3),
        "unv_sh": round(float(np.mean(unv_shs)), 4),
    }


def _cosine_lr(step: int, total_steps: int, warmup: int, lr: float, min_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return lr * (step / float(warmup))
    prog = (step - warmup) / max(total_steps - warmup, 1)
    prog = min(1.0, max(0.0, prog))
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _save_film_state(
    path: Path,
    *,
    step: int,
    voice: str,
    base_voice_index: int | None,
    adapter: FiLMVoiceAdapterV1,
    optimizer: torch.optim.Optimizer,
    critics: Discriminators | None,
    critic_optimizer: torch.optim.Optimizer | None,
    sampler: BucketSampler,
    gan_scale: float,
    best_val_mel: float,
    best_step: int,
    frozen_trunk_sha256: str,
    history: list[dict[str, Any]],
    cuda: bool,
) -> None:
    payload = {
        "format": FILM_CKPT_FORMAT,
        "step": int(step),
        "voice": voice,
        "base_voice_index": base_voice_index,
        "adapter_config": adapter.config.to_dict(),
        "adapter": {k: v.detach().float().cpu().contiguous() for k, v in adapter.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "critics": (
            {k: v.detach().float().cpu().contiguous() for k, v in critics.state_dict().items()}
            if critics is not None
            else None
        ),
        "critic_optimizer": critic_optimizer.state_dict() if critic_optimizer is not None else None,
        "sampler": sampler.state(),
        "gan_scale": float(gan_scale),
        "best_val_mel": float(best_val_mel),
        "best_step": int(best_step),
        "frozen_trunk_sha256": frozen_trunk_sha256,
        "history": history,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None,
    }
    atomic_save(payload, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mili-tts-zh train-film",
        description=(
            "Train a compact FiLMVoiceAdapterV1 (~126 KiB Q8_0 .film.gguf) on a frozen zh-en-l1-1 trunk. "
            "Accepts either a .pt trunk state (last.pt) or a model.safetensors + config.json folder."
        ),
    )
    parser.add_argument(
        "--trunk-checkpoint",
        type=Path,
        required=True,
        help="Frozen trunk checkpoint (.pt state file, model.safetensors, or directory containing model.safetensors + config.json)",
    )
    parser.add_argument("--train", type=Path, required=True, help="Training annotation JSONL manifest")
    parser.add_argument("--validation", type=Path, required=True, help="Validation annotation JSONL manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for FiLM checkpoints and safetensors")
    parser.add_argument("--voice", required=True, help="Target voice name (must match `speaker` in the manifests)")
    parser.add_argument(
        "--base-voice-index",
        default="-1",
        help="Base trunk voice index (-1 or 'mean' to average all trunk voices, an integer index, or a trunk voice name; default: -1)",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Resume adapter training from an existing last_film.pt")

    parser.add_argument("--steps", type=int, default=5000, help="Total training steps (default: 5000)")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Peak adapter AdamW learning rate (default: 3e-4)")
    parser.add_argument("--min-learning-rate", type=float, default=3e-5, help="Final cosine adapter learning rate (default: 3e-5)")
    parser.add_argument("--warmup", type=int, default=200, help="Linear warmup steps (default: 200)")
    parser.add_argument("--critic-lr", type=float, default=5e-5, help="Peak discriminator learning rate (default: 5e-5)")
    parser.add_argument("--critic-min-lr", type=float, default=1e-5, help="Final cosine discriminator learning rate (default: 1e-5)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Adapter AdamW weight decay (default: 1e-4)")
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Gradient norm clip (default: 10.0)")
    parser.add_argument("--teacher-prob", type=float, default=0.5, help="Prosody teacher-forcing probability (default: 0.5)")
    parser.add_argument("--prosody-dropout", type=float, default=0.15, help="Dropout on frozen duration and prosody_stack during training (default: 0.15)")

    parser.add_argument("--batch-frames", type=int, default=4096, help="Bucket sampler frame budget per batch (default: 4096)")
    parser.add_argument("--max-batch", type=int, default=12, help="Maximum utterances per batch (default: 12)")
    parser.add_argument("--val-batch-size", type=int, default=4, help="Validation batch size (default: 4)")
    parser.add_argument("--eval-every", type=int, default=500, help="Validation interval in steps (default: 500)")
    parser.add_argument("--save-every", type=int, default=500, help="Checkpoint interval in steps (default: 500)")
    parser.add_argument("--log-every", type=int, default=50, help="Progress logging interval in steps (default: 50)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes (default: 0)")
    parser.add_argument("--cache-max-items", type=int, default=2048, help="Bounded waveform LRU cache entries (default: 2048)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")

    parser.add_argument("--encoder-rank", type=int, default=16, help="Low-rank residual rank for encoder layers (default: 16)")
    parser.add_argument("--prosody-rank", type=int, default=24, help="Low-rank residual rank for prosody layers (default: 24)")
    parser.add_argument("--acoustic-rank", type=int, default=24, help="Low-rank residual rank for acoustic layers (default: 24)")
    parser.add_argument("--vocoder-rank", type=int, default=24, help="Low-rank residual rank for vocoder heads (default: 24)")

    parser.add_argument("--no-gan", action="store_true", help="Disable discriminator/GAN loss (faster CPU or smoke runs)")
    parser.add_argument("--gan-ratio", type=float, default=0.7, help="Target gradient norm ratio for GAN vs base loss (default: 0.7)")
    parser.add_argument("--gan-scale-every", type=int, default=8, help="Recompute EMA gan_scale every N steps (default: 8)")
    parser.add_argument("--feature-matching", type=float, default=2.0, help="Feature-matching loss weight (default: 2.0)")
    parser.add_argument("--crop-samples", type=int, default=8192, help="Waveform crop length in samples for critics (default: 8192)")
    parser.add_argument("--crops", type=int, default=2, help="Number of random crops per utterance for critics (default: 2)")

    parser.add_argument("--device", default=default_device(), help="Compute device (cpu, cuda, cuda:0, mps)")
    parser.add_argument(
        "--amp",
        choices=("auto", "none", "bf16"),
        default="auto",
        help="Mixed precision mode ('auto' enables bf16 on CUDA with bf16 support and 'none' on CPU)",
    )

    parser.add_argument("--export-gguf", type=Path, default=None, help="Optional output path to export .film.gguf after training")
    parser.add_argument("--export-quant", choices=QUANT_MODES, default="q8_0", help="GGUF quantization when --export-gguf is set (default: q8_0)")
    parser.add_argument("--export-film-1d-dtype", choices=FILM_1D_DTYPES, default="f16", help="1D FiLM dtype when --export-gguf is set (default: f16)")
    parser.add_argument("--export-license", default="Apache-2.0", help="SPDX license string for --export-gguf (default: Apache-2.0)")
    parser.add_argument("--trunk-gguf", type=Path, default=None, help="Optional trunk .gguf for shape check and film.base_trunk_sha256 during --export-gguf")
    parser.add_argument("--phase-noise", type=float, default=None, help="Optional film.phase_noise metadata override for --export-gguf")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.learning_rate <= 0.0 or args.min_learning_rate < 0.0:
        raise ValueError("--learning-rate must be > 0 and --min-learning-rate >= 0")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if not (0.0 <= args.teacher_prob <= 1.0):
        raise ValueError("--teacher-prob must be in [0.0, 1.0]")
    if not (0.0 <= args.prosody_dropout < 1.0):
        raise ValueError("--prosody-dropout must be in [0.0, 1.0)")
    if args.batch_frames < 1 or args.max_batch < 1 or args.val_batch_size < 1:
        raise ValueError("--batch-frames, --max-batch, and --val-batch-size must be >= 1")
    if args.eval_every < 1 or args.save_every < 1 or args.log_every < 1:
        raise ValueError("--eval-every, --save-every, and --log-every must be >= 1")
    if args.gan_ratio < 0.0 or args.gan_scale_every < 1 or args.crop_samples < 1 or args.crops < 1:
        raise ValueError("invalid GAN hyperparameter")
    if not str(args.voice).strip():
        raise ValueError("--voice must be non-empty")


def train_film(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    if args.amp == "auto":
        amp = "bf16" if (cuda and torch.cuda.is_bf16_supported()) else None
    else:
        amp = None if args.amp == "none" else args.amp
        if amp == "bf16" and not cuda:
            raise ValueError("--amp bf16 requires a CUDA device")

    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"{out_dir} is not empty; pass --resume <last_film.pt> or choose a new output directory")

    torch.manual_seed(int(args.seed))
    loaded = load_frozen_trunk(args.trunk_checkpoint, device=device)
    trunk = loaded.trunk
    mel_head = loaded.mel_head
    pre_ck = trunk_checksum(trunk)

    voice = str(args.voice).strip()
    base_voice_index = parse_base_voice_index(args.base_voice_index, trunk.config.voices)

    weights = dict(DEFAULT_FILM_WEIGHTS)
    if mel_head is None:
        weights["mel_head"] = 0.0

    if voice in trunk.config.voices:
        ds_cfg = trunk.config
    else:
        ds_cfg = replace(trunk.config, voices=(voice,), phase_noise=(trunk.config.phase_noise[0],))

    train_ds = AnnotatedDataset(
        args.train,
        ds_cfg,
        cache_max_items=int(args.cache_max_items),
        compact_wave=cuda,
    )
    val_ds = AnnotatedDataset(
        args.validation,
        ds_cfg,
        cache_max_items=min(int(args.cache_max_items), 300),
        compact_wave=False,
    )
    check_leakage(train_ds, val_ds)
    if train_ds.annotation != val_ds.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if (
        train_ds.input_spec.symbols != loaded.input_spec.symbols
        or train_ds.input_spec.pitch_values != loaded.input_spec.pitch_values
    ):
        raise ValueError(
            f"dataset input layout ({train_ds.input_spec.layout}, {len(train_ds.input_spec.symbols)} symbols, "
            f"pitch_values={train_ds.input_spec.pitch_values}) does not match trunk "
            f"({loaded.input_spec.layout}, {len(loaded.input_spec.symbols)} symbols, "
            f"pitch_values={loaded.input_spec.pitch_values})"
        )

    adapter = FiLMVoiceAdapterV1.for_trunk(
        trunk,
        encoder_rank=int(args.encoder_rank),
        prosody_rank=int(args.prosody_rank),
        acoustic_rank=int(args.acoustic_rank),
        vocoder_rank=int(args.vocoder_rank),
    ).to(device)
    wrapper = MiliTTSV1FiLM(trunk, adapter=adapter, base_voice_index=base_voice_index)
    wrapper.freeze_trunk()

    spectral = SpectralLoss(trunk.config.sample_rate).to(device)
    unv_ids = default_unvoiced_obstruent_ids(loaded.input_spec)
    unv_tokens = torch.zeros(len(loaded.input_spec.symbols), dtype=torch.bool, device=device)
    if unv_ids:
        unv_tokens[sorted(unv_ids)] = True

    use_gan = (not bool(args.no_gan)) and float(args.gan_ratio) > 0.0
    critics: Discriminators | None = None
    critic_opt: torch.optim.Optimizer | None = None
    adam_extra = {"fused": True} if cuda else {}

    if use_gan:
        critics = Discriminators().to(device)
        if loaded.critics_state is not None:
            critics.load_state_dict(loaded.critics_state, strict=True)
        if cuda:
            critics = critics.to(memory_format=torch.channels_last)
        critics.train()
        critic_opt = torch.optim.AdamW(
            critics.parameters(),
            lr=float(args.critic_lr),
            betas=(0.8, 0.99),
            weight_decay=0.0,
            **adam_extra,
        )

    gen_opt = torch.optim.AdamW(
        adapter.parameters(),
        lr=float(args.learning_rate),
        betas=(0.8, 0.99),
        weight_decay=float(args.weight_decay),
        **adam_extra,
    )
    sampler = BucketSampler(train_ds.lengths, int(args.batch_frames), int(args.max_batch), seed=int(args.seed))

    step = 0
    gan_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    best_val_mel = float("inf")
    best_step = 0
    history: list[dict[str, Any]] = []

    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume_state.get("format") != FILM_CKPT_FORMAT:
            raise ValueError(f"{args.resume} is not a FiLM checkpoint of format {FILM_CKPT_FORMAT}")
        if resume_state.get("frozen_trunk_sha256") != pre_ck["sha256"]:
            raise ValueError(
                f"resume checkpoint trunk SHA256 ({resume_state.get('frozen_trunk_sha256')}) "
                f"does not match loaded trunk ({pre_ck['sha256']})"
            )
        if FiLMV1Config.from_dict(resume_state["adapter_config"]) != adapter.config:
            raise ValueError("resume checkpoint adapter_config does not match requested FiLM ranks/dimensions")
        adapter.load_state_dict(resume_state["adapter"], strict=True)
        gen_opt.load_state_dict(resume_state["optimizer"])
        if use_gan and critics is not None and critic_opt is not None:
            if isinstance(resume_state.get("critics"), dict):
                critics.load_state_dict(resume_state["critics"], strict=True)
            if isinstance(resume_state.get("critic_optimizer"), dict):
                critic_opt.load_state_dict(resume_state["critic_optimizer"])
        sampler.load_state(resume_state["sampler"])
        step = int(resume_state["step"])
        gan_scale = torch.tensor(float(resume_state.get("gan_scale", 1.0)), device=device, dtype=torch.float32)
        best_val_mel = float(resume_state.get("best_val_mel", float("inf")))
        best_step = int(resume_state.get("best_step", 0))
        history = list(resume_state.get("history", []))
        if resume_state.get("torch_rng") is not None:
            torch.set_rng_state(resume_state["torch_rng"].cpu())
        if cuda and resume_state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in resume_state["cuda_rng"]])

    if step >= int(args.steps):
        raise ValueError(f"checkpoint is already at step {step} >= --steps {args.steps}")

    out_dir.mkdir(parents=True, exist_ok=True)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.val_batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    if step == 0:
        val0 = evaluate_film(wrapper, mel_head, spectral, unv_tokens, val_loader, device, weights, amp=amp)
        history.append({"step": 0, **val0})
        print(json.dumps({"event": "val", "voice": voice, "step": 0, **val0}), flush=True)

    remaining = int(args.steps) - step
    train_loader = DataLoader(
        train_ds,
        batch_sampler=StepBucketBatchSampler(sampler, remaining),
        num_workers=int(args.num_workers),
        pin_memory=cuda,
        collate_fn=collate,
    )

    last_pt = out_dir / "last_film.pt"
    best_pt = out_dir / "best_film.pt"
    t0 = time.perf_counter()

    adapter.train()
    trunk.eval()
    if float(args.prosody_dropout) > 0.0:
        set_prosody_dropout(trunk, float(args.prosody_dropout), train_mode=True)

    for batch in train_loader:
        if step >= int(args.steps):
            break
        step += 1
        cur_lr = _cosine_lr(step, int(args.steps), int(args.warmup), float(args.learning_rate), float(args.min_learning_rate))
        for g in gen_opt.param_groups:
            g["lr"] = cur_lr
        if critic_opt is not None:
            cur_clr = _cosine_lr(step, int(args.steps), int(args.warmup), float(args.critic_lr), float(args.critic_min_lr))
            for g in critic_opt.param_groups:
                g["lr"] = cur_clr

        batch = to_device(batch, device)
        base_loss, wave, lengths, stats = compute_film_objective(
            wrapper,
            mel_head,
            spectral,
            unv_tokens,
            batch,
            teacher_prob=float(args.teacher_prob),
            weights=weights,
            amp=amp,
            random_phase=True,
        )

        d_loss_val: float | None = None
        if use_gan and critics is not None and critic_opt is not None:
            fake_c, real_c, _ = sample_crops(
                wave,
                batch["wave"],
                lengths * trunk.config.hop,
                size=int(args.crop_samples),
                count=int(args.crops),
            )
            mags_r = precompute_mrd_mags(critics, real_c)
            mags_f_det = precompute_mrd_mags(critics, fake_c.detach())
            critic_opt.zero_grad(set_to_none=True)
            with autocast_ctx(device.type, amp):
                d_loss, r_feats = run_critics_batched_d(
                    critics,
                    real_c,
                    fake_c.detach(),
                    mags_r,
                    mags_f_det,
                    channels_last=cuda,
                    inplace=cuda,
                )
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), float(args.grad_clip))
            critic_opt.step()
            d_loss_val = float(d_loss.item())

            critics.requires_grad_(False)
            mags_f = precompute_mrd_mags(critics, fake_c)
            with autocast_ctx(device.type, amp):
                f_scores, f_feats = run_critics_fast(
                    critics, fake_c, mags_f, channels_last=cuda, inplace=cuda
                )
                adv, fm = generator_gan_loss_fast(r_feats, f_scores, f_feats, use_compiled_fm=False)
            gan = adv + float(args.feature_matching) * fm
            critics.requires_grad_(True)

            if step % int(args.gan_scale_every) == 1 or int(args.gan_scale_every) == 1:
                g_base = torch.autograd.grad(base_loss.float(), wave, retain_graph=True)[0]
                g_gan = torch.autograd.grad(gan.float(), wave, retain_graph=True)[0]
                n_base = g_base.detach().float().norm()
                n_gan = g_gan.detach().float().norm().clamp_min(1e-6)
                target_s = (float(args.gan_ratio) * n_base / n_gan).clamp(0.1, 20.0)
                gan_scale = 0.9 * gan_scale + 0.1 * target_s

            total_loss = base_loss + gan_scale.detach() * gan
        else:
            total_loss = base_loss

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"non-finite FiLM training loss at step {step}: {total_loss.item()}")

        gen_opt.zero_grad(set_to_none=True)
        total_loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), float(args.grad_clip))
        gen_opt.step()

        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            log_rec: dict[str, Any] = {
                "event": "train",
                "voice": voice,
                "step": step,
                "lr": round(cur_lr, 8),
                "loss": round(float(total_loss.item()), 4),
                "mel": round(stats["mel"], 4),
                "stft": round(stats["stft"], 4),
                "elapsed_s": round(elapsed, 2),
            }
            if d_loss_val is not None:
                log_rec["d_loss"] = round(d_loss_val, 4)
                log_rec["gan_scale"] = round(float(gan_scale.item()), 3)
            print(json.dumps(log_rec), flush=True)

        do_eval = (step % int(args.eval_every) == 0) or (step == int(args.steps))
        do_save = (step % int(args.save_every) == 0) or (step == int(args.steps))

        if do_eval:
            val = evaluate_film(wrapper, mel_head, spectral, unv_tokens, val_loader, device, weights, amp=amp)
            history.append({"step": step, **val})
            print(json.dumps({"event": "val", "voice": voice, "step": step, **val}), flush=True)
            if val["val_tf_mel"] < best_val_mel or not best_pt.exists():
                best_val_mel = float(val["val_tf_mel"])
                best_step = step
                _save_film_state(
                    best_pt,
                    step=step,
                    voice=voice,
                    base_voice_index=base_voice_index,
                    adapter=adapter,
                    optimizer=gen_opt,
                    critics=critics,
                    critic_optimizer=critic_opt,
                    sampler=sampler,
                    gan_scale=float(gan_scale.item()),
                    best_val_mel=best_val_mel,
                    best_step=best_step,
                    frozen_trunk_sha256=pre_ck["sha256"],
                    history=history,
                    cuda=cuda,
                )
                adapter.save(
                    out_dir,
                    f"{voice}_best",
                    extra_meta={
                        "step": step,
                        "val": val,
                        "base_voice_index": base_voice_index,
                        "frozen_trunk_sha256": pre_ck["sha256"],
                    },
                )
            adapter.train()
            trunk.eval()
            if float(args.prosody_dropout) > 0.0:
                set_prosody_dropout(trunk, float(args.prosody_dropout), train_mode=True)

        if do_save:
            _save_film_state(
                last_pt,
                step=step,
                voice=voice,
                base_voice_index=base_voice_index,
                adapter=adapter,
                optimizer=gen_opt,
                critics=critics,
                critic_optimizer=critic_opt,
                sampler=sampler,
                gan_scale=float(gan_scale.item()),
                best_val_mel=best_val_mel,
                best_step=best_step,
                frozen_trunk_sha256=pre_ck["sha256"],
                history=history,
                cuda=cuda,
            )

    set_prosody_dropout(trunk, 0.0, train_mode=False)
    wrapper.eval()
    post_ck = trunk_checksum(trunk)
    if post_ck != pre_ck:
        raise RuntimeError(f"frozen trunk mutated during FiLM training: pre={pre_ck} post={post_ck}")

    final_sf = adapter.save(
        out_dir,
        voice,
        extra_meta={
            "steps": step,
            "best_step": best_step,
            "best_val_tf_mel": best_val_mel,
            "base_voice_index": base_voice_index,
            "frozen_trunk_sha256": post_ck["sha256"],
            "frozen_trunk_double_sum": post_ck["double_sum"],
            "history": history,
        },
    )

    best_sf = out_dir / f"{voice}_best_film_fp16.safetensors"
    chosen_sf = best_sf if best_sf.is_file() else final_sf

    exported_info: dict[str, Any] | None = None
    if args.export_gguf is not None:
        exported_info = export_film_gguf(
            chosen_sf,
            args.export_gguf,
            license_str=str(args.export_license),
            voice_name=voice,
            base_voice_index=-1 if base_voice_index is None else base_voice_index,
            quant=str(args.export_quant),
            film_1d_dtype=str(args.export_film_1d_dtype),
            trunk_gguf=args.trunk_gguf,
            pytorch_trunk_sha256=post_ck["sha256"],
            phase_noise=args.phase_noise,
        )

    summary = {
        "voice": voice,
        "base_voice_index": base_voice_index,
        "trunk_source_kind": loaded.source_kind,
        "steps": step,
        "best_step": best_step,
        "best_val_tf_mel": best_val_mel,
        "last_checkpoint": str(last_pt),
        "best_checkpoint": str(best_pt),
        "best_safetensors": str(chosen_sf),
        "final_safetensors": str(final_sf),
        "frozen_trunk_sha256": post_ck["sha256"],
        "frozen_trunk_bit_exact": True,
        "adapter_params": adapter.param_summary(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "exported_gguf": exported_info,
        "history": history,
    }
    (out_dir / "train_film_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    train_film(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
