"""MiliTTS (zh-l1-1 / en-l1-1) training, resume, cross-lingual warm-start, add-voice branching, and checkpoint export."""
import argparse
from collections import defaultdict
import dataclasses
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

import torch

from . import config as checkpoint
from .config import Config, source
from .data import (
    AnnotatedDataset,
    BucketSampler,
    CudaPrefetcher,
    FixedBatchBucketSampler,
    collate,
    make_batch_loader,
    split_batch,
    to_device,
)
from .input_spec import en_input_spec, resolve_input_spec, zh_en_input_spec
from .losses import WEIGHTS, CudaGraphCritics, Discriminators, TrainingSystem, accumulate_step, optimize_step
from .model import Attention, MiliTTS

TRAINING_FORMAT = 1
IDENTITY_KEYS = ("name", "version", "license", "data")
OPTIONAL_IDENTITY_KEYS = ("source", "description")
LANGUAGE_SPECIFIC_KEYS = frozenset({
    "model.tokens.weight",
    "model.stress.weight",
    "model.voices.weight",
    "model.frame_voices.weight",
})
RECIPE = {
    "batch_frames": 9000,
    "max_batch": 32,
    "learning_rate": 3e-4,
    "warmup": 1000,
    "lr_half_life": 100000,
    "lr_schedule": "exp",
    "min_lr_ratio": 0.05,
    "total_steps": 100000,
    "grad_clip": 10.0,
    "gan_start": 8000,
    "gan_ratio": 0.7,
    "gan_ramp": 3000,
    "gan_scale_every": 1,
    "feature_matching": 30.0,
    "gan_scale_max": 2000.0,
    "crop_samples": 8192,
    "crops": 2,
    "d_every": 1,
    "reuse_d_real": True,
    "fast_critics": True,
    "fixed_batch": None,
    "cudagraph_critics": False,
    "async_prefetch": False,
    "vocoder_crop_frames": 0,
    "amp": None,
    "compile": False,
    "teacher_hold": 3000,
    "teacher_ramp": 7000,
    "teacher_final": 0.0,
    "validation_size": 32,
    "seed": 20261113,
    "weights": WEIGHTS,
    "freeze_encoder": False,
    "micro_batch_frames": None,
}


def freeze_encoder_modules(system: TrainingSystem) -> int:
    frozen = 0
    for module in (system.model.tokens, system.model.stress, system.model.voices, system.model.encoder):
        for param in module.parameters():
            param.requires_grad_(False)
            frozen += param.numel()
    return frozen


def set_model_dropout(model: MiliTTS, dropout: float) -> int:
    p = float(dropout)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout must be in [0.0, 1.0), got {p}")
    updated = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = p
            updated += 1
        elif isinstance(module, Attention):
            module.dropout = p
            updated += 1
    model.config = dataclasses.replace(model.config, dropout=p)
    return updated


SAVE_EVERY, LOG_EVERY = 1000, 10


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _raw_state_dict(module):
    """Strip any torch.compile `_orig_mod.` prefix and store contiguous tensors for full checkpoint portability."""
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.contiguous() for k, v in module.state_dict().items()}


def read_state(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format") != TRAINING_FORMAT:
        raise ValueError(f"{path} is not a training state of format {TRAINING_FORMAT}")
    if not isinstance(state.get("input"), dict):
        raise ValueError(f"{path} is missing a valid input identity: {state.get('input')}")
    resolve_input_spec(state["input"])
    return state


def model_from_state(path, device="cpu"):
    state = read_state(path)
    model = MiliTTS(Config.from_dict(state["config"]), input_spec=resolve_input_spec(state["input"]))
    model.load_state_dict({k.removeprefix("model."): v for k, v in state["system"].items() if k.startswith("model.")})
    model.step = state["step"]
    return model.to(device).eval()


def read_json(path, keys):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not set(value) <= set(keys):
        raise ValueError(f"{path} may give {', '.join(keys)} only")
    return value


def read_identity(path):
    identity = read_json(path, IDENTITY_KEYS + OPTIONAL_IDENTITY_KEYS)
    missing = set(IDENTITY_KEYS) - set(identity)
    if missing:
        raise ValueError(f"{path} must contain {', '.join(IDENTITY_KEYS)}")
    return identity


def save_checkpoint(folder, model, identity, step, compat_zh_layout: bool = False):
    src = identity.get("source")
    if not (isinstance(src, dict) and src.get("repository") and src.get("commit")):
        src = source()
    input_override = None
    if compat_zh_layout:
        en_native = en_input_spec(compat_zh_layout=False)
        en_compat = en_input_spec(compat_zh_layout=True)
        zhen_native = zh_en_input_spec(compat_zh_layout=False)
        zhen_compat = zh_en_input_spec(compat_zh_layout=True)
        model_spec = getattr(model, "input_spec", None)
        if model_spec is not None and model_spec.symbols == en_native.symbols and model_spec.pitch_values == en_native.pitch_values:
            input_override = en_compat.identity
        elif model_spec is not None and model_spec.symbols == zhen_native.symbols and model_spec.pitch_values == zhen_native.pitch_values:
            input_override = zhen_compat.identity
        else:
            raise ValueError("compat_zh_layout is only supported for en-l1-1 or zh-en-l1-1 models")
    checkpoint.save(folder, model, {**identity, "source": src}, step, input_identity_override=input_override)


def added_voices(old, new):
    known = len(old.voices)
    if (
        new.voices[:known] != old.voices
        or dataclasses.replace(old, voices=new.voices, phase_noise=new.phase_noise, dropout=new.dropout) != new
    ):
        return None
    return list(new.voices[known:])


def parse_anchor_voices(spec: str, old_voices: tuple[str, ...], new_voices: list[str]):
    """Parse flat 'SSB1,SSB2' or per-voice 'suqing=SSB1,SSB2;luchuan=SSB3,SSB4' anchor specs."""
    spec = spec.strip()
    if not spec:
        return None
    if "=" not in spec:
        names = [v.strip() for v in spec.split(",") if v.strip()]
        return [old_voices.index(v) for v in names]
    mapping: dict[str, list[int]] = {}
    for entry in spec.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"malformed per-voice anchor entry {entry!r}; expected 'voice=a1,a2'")
        target, anchors_raw = entry.split("=", 1)
        target = target.strip()
        if target not in new_voices:
            raise ValueError(f"anchor target {target!r} is not in added voices {new_voices}")
        anchors = [v.strip() for v in anchors_raw.split(",") if v.strip()]
        if not anchors:
            raise ValueError(f"anchor list for {target!r} is empty")
        mapping[target] = [old_voices.index(v) for v in anchors]
    return [mapping.get(v, []) for v in new_voices]


def load_with_new_voices(system, weights, known, anchor_indices=None):
    """Load base weights and initialize appended voice rows from shared or per-voice anchor speaker means."""
    current = system.state_dict()
    tables = ("model.voices.weight", "model.frame_voices.weight")
    if set(weights) != set(current) or any(weights[k].shape != current[k].shape for k in current if k not in tables):
        raise ValueError("the state's weights are not those of this model")
    extra = len(current[tables[0]]) - known
    per_voice = (
        anchor_indices is not None
        and len(anchor_indices) > 0
        and isinstance(anchor_indices[0], (list, tuple))
    )
    if per_voice and len(anchor_indices) != extra:
        raise ValueError(f"per-voice anchor_indices length {len(anchor_indices)} != appended voices {extra}")
    for name in tables:
        base_table = weights[name]
        if per_voice:
            rows = [
                base_table[list(idxs)].mean(0, keepdim=True) if idxs else base_table.mean(0, keepdim=True)
                for idxs in anchor_indices
            ]
            init_rows = torch.cat(rows, dim=0)
        elif anchor_indices:
            init_rows = base_table[list(anchor_indices)].mean(0, keepdim=True).expand(extra, -1)
        else:
            init_rows = base_table.mean(0, keepdim=True).expand(extra, -1)
        current[name] = torch.cat((base_table, init_rows), dim=0)
    system.load_state_dict({**weights, **{name: current[name] for name in tables}})


def warm_start_from_state(system: TrainingSystem, critics: Discriminators, src_path: Path | str, load_critics: bool = True) -> dict:
    """Transfer all shape-matching language-agnostic weights from another chibi-tts state (e.g. ja-l1-1 last.pt).

    Re-initializes language/speaker embeddings (`tokens`, `stress`, `voices`, `frame_voices`) for the target input spec.
    Fails loudly if any transferred tensor contains NaN/Inf.
    """
    src_path = Path(src_path)
    state = torch.load(src_path, map_location="cpu", weights_only=True)
    if "system" not in state:
        raise ValueError(f"{src_path} does not contain a 'system' state_dict")

    src_sys = state["system"]
    dst_sys = system.state_dict()
    transferred_sys: list[str] = []
    skipped_sys: list[str] = []
    merged_sys = dict(dst_sys)

    for k, dst_t in dst_sys.items():
        if k in LANGUAGE_SPECIFIC_KEYS:
            skipped_sys.append(k)
            continue
        src_t = src_sys.get(k)
        if src_t is not None and src_t.shape == dst_t.shape:
            if not torch.isfinite(src_t).all():
                raise ValueError(f"warm-start source tensor {k} contains non-finite values")
            merged_sys[k] = src_t.to(dtype=dst_t.dtype)
            transferred_sys.append(k)
        else:
            skipped_sys.append(k)
    system.load_state_dict(merged_sys)

    transferred_critics: list[str] = []
    skipped_critics: list[str] = []
    if load_critics and isinstance(state.get("critics"), dict):
        src_c = state["critics"]
        dst_c = critics.state_dict()
        merged_c = dict(dst_c)
        for k, dst_t in dst_c.items():
            src_t = src_c.get(k)
            if src_t is not None and src_t.shape == dst_t.shape:
                if not torch.isfinite(src_t).all():
                    raise ValueError(f"warm-start critic tensor {k} contains non-finite values")
                merged_c[k] = src_t.to(dtype=dst_t.dtype)
                transferred_critics.append(k)
            else:
                skipped_critics.append(k)
        critics.load_state_dict(merged_c)

    for name, param in list(system.named_parameters()) + list(critics.named_parameters()):
        if not torch.isfinite(param).all():
            raise RuntimeError(f"parameter {name} is non-finite after warm-start")

    return {
        "source": str(src_path),
        "source_layout": (state.get("input") or {}).get("layout"),
        "source_step": state.get("step"),
        "system_transferred": len(transferred_sys),
        "system_skipped": sorted(skipped_sys),
        "critics_transferred": len(transferred_critics),
        "critics_skipped": sorted(skipped_critics),
    }


def apply_compile(system: TrainingSystem) -> None:
    """Compile transformer stacks & predictors with dynamic shapes while keeping STFT/SourceFilter eager FP32."""
    system.model.encoder = torch.compile(system.model.encoder, dynamic=True)
    system.model.duration = torch.compile(system.model.duration, dynamic=True)
    system.model.prosody_stack = torch.compile(system.model.prosody_stack, dynamic=True)
    system.model.acoustic_stack = torch.compile(system.model.acoustic_stack, dynamic=True)
    system.mel_head = torch.compile(system.mel_head, dynamic=True)


def balanced_indices(dataset, limit):
    groups = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        groups[row["speaker"]].append(i)
    limit = min(max(limit, len(groups)), len(dataset.rows))
    selected = []
    for offset in range(limit):
        for voice in sorted(groups):
            if offset < len(groups[voice]):
                selected.append(groups[voice][offset])
                if len(selected) == limit:
                    return selected
    return selected


def check_leakage(train, validation):
    ids = {r["id"] for r in train.rows}
    texts = defaultdict(list)
    for row in train.rows:
        texts[row["text_hash"]].append(row["id"])
    collisions = []
    for row in validation.rows:
        if row["id"] in ids or row["text_hash"] in texts:
            collisions.append({"validation_id": row["id"], "train_ids": texts.get(row["text_hash"], [])[:3], "text": row.get("text", "")[:160]})
            if len(collisions) == 5:
                break
    if collisions:
        raise ValueError("train/validation leakage detected: " + json.dumps(collisions, ensure_ascii=False))


@torch.no_grad()
def validate(system, dataset, indices, device, weights, batch_size=8, amp=None):
    system.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals, weight = defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start : start + batch_size]], device)
        size = len(batch["frame_lengths"])
        for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, metrics, _ = system.objective(batch, probability, weights, random_phase=False, vocoder_crop_frames=0, amp=amp)
            totals[f"validation_{name}_mel"] += float(metrics["mel"]) * size
            totals[f"validation_{name}_stft"] += float(metrics["stft"]) * size
            if name == "teacher_forced" and float(weights.get("unvoiced_harmonic", 0.0)) > 0.0:
                if "unvoiced_harmonic" in metrics:
                    totals["validation_teacher_forced_unvoiced_harmonic"] += float(metrics["unvoiced_harmonic"]) * size
                if "unvoiced_harmonic_share" in metrics:
                    totals["validation_teacher_forced_unvoiced_harmonic_share"] += float(metrics["unvoiced_harmonic_share"]) * size
        for key in (
            "duration",
            "pause_accuracy",
            "pause_length_ratio",
            "pitch_error_semitones",
            "pitch_spread_ratio",
            "voicing_accuracy",
            "duration_length_ratio",
            "duration_length_error",
        ):
            totals["validation_" + key] += float(metrics[key]) * size
        weight += size
    system.train()
    return {key: value / weight for key, value in totals.items()}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def recommended_gpu_defaults(device: str) -> dict:
    """Return hardware-calibrated training defaults based on detected CUDA VRAM tier.

    Tiers:
      - >= 38 GiB (A100-40/80GB, H100): fixed_batch=64, crops=1, cudagraph_critics=True, async_prefetch=True,
        vocoder_crop_frames=64, amp='bf16', gan_scale_every=16, reuse_d_real=True, num_workers=4, cache_max_items=8500.
      - >= 20 GiB (L4, RTX 3090/4090): fixed_batch=32, crops=1, cudagraph_critics=True, async_prefetch=True,
        vocoder_crop_frames=64, amp='bf16', gan_scale_every=16, reuse_d_real=True, num_workers=4, cache_max_items=4096.
      - < 20 GiB (RTX 3060 12GB, T4 16GB): batch_frames=9000, max_batch=24, crops=2, cudagraph_critics=False,
        async_prefetch=True, vocoder_crop_frames=64, amp='bf16', gan_scale_every=8, reuse_d_real=True, num_workers=2.
    """
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    idx = torch.device(device).index
    props = torch.cuda.get_device_properties(0 if idx is None else idx)
    vram_gib = props.total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    amp = "bf16" if bf16_ok else None
    if vram_gib >= 38.0:
        return {
            "tier": "datacenter_40g_plus",
            "gpu_name": props.name,
            "vram_gib": round(vram_gib, 1),
            "fixed_batch": 64,
            "crops": 1,
            "d_every": 1,
            "gan_scale_every": 16,
            "reuse_d_real": True,
            "cudagraph_critics": True,
            "async_prefetch": True,
            "vocoder_crop_frames": 64,
            "amp": amp,
            "num_workers": 4,
            "cache_max_items": 8500,
        }
    if vram_gib >= 20.0:
        return {
            "tier": "mid_24g",
            "gpu_name": props.name,
            "vram_gib": round(vram_gib, 1),
            "fixed_batch": 32,
            "crops": 1,
            "d_every": 1,
            "gan_scale_every": 16,
            "reuse_d_real": True,
            "cudagraph_critics": True,
            "async_prefetch": True,
            "vocoder_crop_frames": 64,
            "amp": amp,
            "num_workers": 4,
            "cache_max_items": 4096,
        }
    return {
        "tier": "compact_12_16g",
        "gpu_name": props.name,
        "vram_gib": round(vram_gib, 1),
        "batch_frames": 9000,
        "max_batch": 24,
        "crops": 2,
        "d_every": 1,
        "gan_scale_every": 8,
        "reuse_d_real": True,
        "cudagraph_critics": False,
        "async_prefetch": True,
        "vocoder_crop_frames": 64,
        "amp": amp,
        "num_workers": 2,
        "cache_max_items": 2048,
    }


def checkpoint_main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh checkpoint")
    parser.add_argument("state", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--compat-zh-layout",
        action="store_true",
        help="export en-l1-1 checkpoint with compat layout='zh-l1-1' + explicit not_phones/vowels for unmodified chibi-runtime",
    )
    args = parser.parse_args(argv)
    state = read_state(args.state)
    save_checkpoint(
        args.folder,
        model_from_state(args.state),
        state["identity"],
        state["step"],
        compat_zh_layout=args.compat_zh_layout,
    )
    print(f"wrote {args.folder}: step {state['step']}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh train")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", help="comma-separated voice names for a new model")
    parser.add_argument("--voices-file", type=Path, help="file with one voice name per line (for 200+ speaker runs)")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--channels", type=int, default=None, help="override model channels on fresh training (e.g. 256 for wide256)")
    parser.add_argument("--feedforward", type=int, default=None, help="override FFN width on fresh training (e.g. 896 for wide256)")
    parser.add_argument("--predictor-channels", type=int, default=None, help="override duration predictor width on fresh training (e.g. 160 for wide256)")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--init-from", type=Path, help="branch from a matching-layout last.pt (optionally appending voices)")
    parser.add_argument("--init-same-voices", action="store_true", help="require --init-from to match the exact voice table (e.g. Stage A -> Stage B)")
    parser.add_argument("--warm-start-from", type=Path, help="cross-lingual warm-start from e.g. ja-l1-1 base/last.pt")
    parser.add_argument("--no-warm-start-critics", action="store_true", help="skip transferring critic weights on warm-start")
    parser.add_argument("--anchor-voices", help="base voices to average for added voices ('a1,a2' or 'v1=a1,a2;v2=b1,b2')")
    parser.add_argument("--save-milestones", action="store_true", help="also export step_XXXXXX safetensors folder on every --save-every")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--batch-frames", type=int, default=None, help="override recipe batch_frames")
    parser.add_argument("--max-batch", type=int, default=None, help="override recipe max_batch")
    parser.add_argument("--fixed-batch", type=int, default=None, help="use FixedBatchBucketSampler with exact batch size B (enables static CUDAGraph critics)")
    parser.add_argument("--cudagraph-critics", action=argparse.BooleanOptionalAction, default=None, help="capture MPD+MRD critic D/G steps into static-shape torch.cuda.CUDAGraphs (requires --fixed-batch)")
    parser.add_argument("--async-prefetch", action=argparse.BooleanOptionalAction, default=None, help="overlap pinned H2D copies & int16 wave unpack on a dedicated CUDA stream")
    parser.add_argument("--gpu-preset", choices=("off", "auto"), default="off", help="apply VRAM-calibrated GPU defaults (A100/H100 vs L4/4090 vs 3060) for unset flags")
    parser.add_argument("--amp", choices=("none", "bf16"), default=None)
    parser.add_argument("--compile", action="store_true", help="torch.compile transformer stacks (dynamic=True)")
    parser.add_argument("--vocoder-crop-frames", type=int, default=None, help="0=full utterance, e.g. 64 or 96 for fast pretrain")
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=None, help="freeze/unfreeze tokens, stress, voices, and text encoder weights")
    parser.add_argument("--dropout", type=float, default=None, help="override model dropout probability on all Dropout and Attention modules")
    parser.add_argument("--duration-weight", type=float, default=None, help="override WEIGHTS['duration']")
    parser.add_argument("--pause-weight", type=float, default=None, help="override WEIGHTS['pause']")
    parser.add_argument("--stft-weight", type=float, default=None, help="override WEIGHTS['stft']")
    parser.add_argument("--mel-weight", type=float, default=None, help="override WEIGHTS['mel']")
    parser.add_argument("--unvoiced-harmonic-weight", type=float, default=None, help="override WEIGHTS['unvoiced_harmonic']")
    parser.add_argument("--pitch-spread-weight", type=float, default=None, help="override WEIGHTS['pitch_spread']")
    parser.add_argument("--backbone-lr-mult", type=float, default=1.0, help="LR multiplier for encoder/prosody/acoustic backbone vs voice embeddings")
    parser.add_argument("--freeze-vocoder-steps", type=int, default=0, help="optional initial steps to freeze vocoder weights during post-training")
    parser.add_argument("--hf-backup-repo", type=str, default=None, help="private HF dataset repo to auto-backup full-state checkpoints")
    parser.add_argument("--hf-backup-prefix", type=str, default=None, help="path prefix inside HF dataset repo for checkpoint backups")
    parser.add_argument("--hf-backup-every", type=int, default=15000, help="step interval for automatic full-state HF backup")
    parser.add_argument("--gan-ratio", type=float, default=None, help="override recipe gan_ratio (0.0 disables critic/GAN loss completely)")
    parser.add_argument("--no-gan", action="store_true", help="disable critic/GAN loss completely (equivalent to --gan-ratio 0.0)")
    parser.add_argument("--gan-start", type=int, default=None, help="step at which adversarial phase begins")
    parser.add_argument("--gan-scale-every", type=int, default=None, help="recompute/EMA gan_scale every N steps (default 1)")
    parser.add_argument("--crops", type=int, default=None, help="number of random critic waveform crops per utterance (default 2; 1 for L4 2x+ mode)")
    parser.add_argument("--d-every", type=int, default=None, help="update discriminator weights every N steps (default 1)")
    parser.add_argument("--reuse-d-real", action=argparse.BooleanOptionalAction, default=None, help="reuse detached D real features for G feature matching (default True on CUDA fast_critics)")
    parser.add_argument("--no-fast-critics", action="store_true", help="disable channels_last + Triton FP32 FM + single-backward gan_scale fast path")
    parser.add_argument("--learning-rate", type=float, default=None, help="override base learning rate")
    parser.add_argument("--min-learning-rate", type=float, default=None, help="override minimum learning rate (sets min_lr_ratio and cosine schedule if unset)")
    parser.add_argument("--warmup", type=int, default=None, help="override LR warmup steps")
    parser.add_argument("--teacher-final", type=float, default=None, help="override final teacher-forcing probability")
    parser.add_argument("--lr-schedule", choices=("exp", "cosine"), default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--val-batch-size", type=int, default=4, help="validation batch size (default 4 to cap 12 GiB VRAM)")
    parser.add_argument("--num-workers", type=int, default=0, help="async DataLoader workers (e.g. 4 on GPU)")
    parser.add_argument("--cache-max-items", type=int, default=2048, help="bounded int16-waveform LRU cache size per worker")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--max-seconds", type=float, default=math.inf)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.max_seconds <= 0 or args.save_every < 1:
        parser.error("steps, max-seconds, and save-every must be positive")
    arch_flags = (args.channels, args.feedforward, args.predictor_channels)
    if any(v is not None and v <= 0 for v in arch_flags):
        parser.error("--channels, --feedforward, and --predictor-channels must be positive")
    if any(v is not None for v in arch_flags) and (args.resume or args.config or args.init_from):
        parser.error("--channels, --feedforward, and --predictor-channels cannot be combined with --resume, --config, or --init-from")
    if args.resume and (args.init_from or args.warm_start_from or args.identity or args.config or args.voices or args.voices_file or args.recipe):
        parser.error("--resume cannot be combined with --init-from, --warm-start-from, --identity, --config, --voices, or --recipe")
    if args.init_from and args.warm_start_from:
        parser.error("use either --init-from or --warm-start-from, not both")
    if args.init_from and (args.voices or args.voices_file):
        parser.error("use --config to append new voices when branching with --init-from")
    voice_specs = sum(bool(x) for x in (args.config, args.voices, args.voices_file))
    if not args.resume and not args.init_from and not (args.identity and voice_specs == 1):
        parser.error("a new model requires --identity and exactly one of --config, --voices, or --voices-file")
    if args.init_same_voices and not args.init_from:
        parser.error("--init-same-voices requires --init-from")
    if args.init_same_voices and args.anchor_voices:
        parser.error("--init-same-voices cannot be combined with --anchor-voices")
    if args.min_learning_rate is not None and args.min_lr_ratio is not None:
        parser.error("use either --min-learning-rate or --min-lr-ratio, not both")
    if args.min_learning_rate is not None and args.min_learning_rate < 0:
        parser.error("--min-learning-rate must be non-negative")
    if args.duration_weight is not None and args.duration_weight < 0:
        parser.error("--duration-weight must be non-negative")
    if args.pause_weight is not None and args.pause_weight < 0:
        parser.error("--pause-weight must be non-negative")
    if args.stft_weight is not None and args.stft_weight < 0:
        parser.error("--stft-weight must be non-negative")
    if args.mel_weight is not None and args.mel_weight < 0:
        parser.error("--mel-weight must be non-negative")
    if args.unvoiced_harmonic_weight is not None and not (args.unvoiced_harmonic_weight >= 0.0):
        parser.error("--unvoiced-harmonic-weight must be non-negative")
    if args.dropout is not None and not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must be in [0.0, 1.0)")
    if args.gan_ratio is not None and args.gan_ratio < 0:
        parser.error("--gan-ratio must be non-negative")
    if args.no_gan and args.gan_ratio is not None and args.gan_ratio > 0:
        parser.error("--no-gan cannot be combined with positive --gan-ratio")
    return args


def should_use_cudagraph_critics(recipe, *, cuda: bool) -> bool:
    return (
        bool(recipe.get("cudagraph_critics"))
        and bool(cuda)
        and recipe.get("fixed_batch") is not None
        and int(recipe.get("vocoder_crop_frames", 0) or 0) > 0
        and float(recipe.get("gan_ratio", 0.7)) > 0.0
    )


def main(argv=None):
    train(parse_args(argv))


def train(args):
    if args.resume:
        state = read_state(args.resume, args.device)
    elif args.init_from:
        state = read_state(args.init_from, args.device)
    else:
        state = None

    arch_kwargs = {}
    for flag in ("channels", "feedforward", "predictor_channels"):
        val = getattr(args, flag, None)
        if val is not None:
            arch_kwargs[flag] = int(val)

    if args.config:
        c = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    elif args.voices_file:
        voices = tuple(v.strip() for v in args.voices_file.read_text(encoding="utf-8").splitlines() if v.strip())
        c = Config(voices=voices, **arch_kwargs)
    elif args.voices:
        c = Config(voices=tuple(v.strip() for v in args.voices.split(",") if v.strip()), **arch_kwargs)
    else:
        c = Config.from_dict(state["config"])
    if getattr(args, "dropout", None) is not None:
        c = dataclasses.replace(c, dropout=float(args.dropout))

    recipe = dict(state["recipe"]) if args.resume else {**RECIPE, **(read_json(args.recipe, RECIPE) if args.recipe else {})}
    recipe["weights"] = dict(recipe["weights"])
    gpu_preset_info = None
    if not args.resume and getattr(args, "gpu_preset", "off") == "auto":
        gpu_preset_info = recommended_gpu_defaults(args.device)
        for key in (
            "batch_frames",
            "max_batch",
            "fixed_batch",
            "crops",
            "d_every",
            "gan_scale_every",
            "reuse_d_real",
            "cudagraph_critics",
            "async_prefetch",
            "vocoder_crop_frames",
            "amp",
        ):
            if key in gpu_preset_info:
                recipe[key] = gpu_preset_info[key]
        if args.num_workers == 0 and "num_workers" in gpu_preset_info:
            args.num_workers = int(gpu_preset_info["num_workers"])
        if args.cache_max_items == 2048 and "cache_max_items" in gpu_preset_info:
            args.cache_max_items = int(gpu_preset_info["cache_max_items"])
    if not args.resume:
        recipe["total_steps"] = int(args.steps)
        if getattr(args, "batch_frames", None) is not None:
            recipe["batch_frames"] = int(args.batch_frames)
            recipe["fixed_batch"] = None
        if getattr(args, "max_batch", None) is not None:
            recipe["max_batch"] = int(args.max_batch)
        if getattr(args, "fixed_batch", None) is not None:
            recipe["fixed_batch"] = int(args.fixed_batch)
        if args.amp is not None:
            recipe["amp"] = None if args.amp == "none" else args.amp
        if args.compile:
            recipe["compile"] = True
        if args.vocoder_crop_frames is not None:
            recipe["vocoder_crop_frames"] = int(args.vocoder_crop_frames)
        if getattr(args, "freeze_encoder", None) is not None:
            recipe["freeze_encoder"] = bool(args.freeze_encoder)
        if getattr(args, "duration_weight", None) is not None:
            recipe["weights"]["duration"] = float(args.duration_weight)
        if getattr(args, "pause_weight", None) is not None:
            recipe["weights"]["pause"] = float(args.pause_weight)
        if getattr(args, "stft_weight", None) is not None:
            recipe["weights"]["stft"] = float(args.stft_weight)
        if getattr(args, "mel_weight", None) is not None:
            recipe["weights"]["mel"] = float(args.mel_weight)
        if getattr(args, "unvoiced_harmonic_weight", None) is not None:
            recipe["weights"]["unvoiced_harmonic"] = float(args.unvoiced_harmonic_weight)
        if getattr(args, "pitch_spread_weight", None) is not None:
            recipe["weights"]["pitch_spread"] = float(args.pitch_spread_weight)
        if getattr(args, "no_gan", False):
            recipe["gan_ratio"] = 0.0
        elif getattr(args, "gan_ratio", None) is not None:
            recipe["gan_ratio"] = float(args.gan_ratio)
        if args.gan_start is not None:
            recipe["gan_start"] = int(args.gan_start)
        if args.gan_scale_every is not None:
            recipe["gan_scale_every"] = max(1, int(args.gan_scale_every))
        if args.learning_rate is not None:
            recipe["learning_rate"] = float(args.learning_rate)
        if getattr(args, "warmup", None) is not None:
            recipe["warmup"] = max(0, int(args.warmup))
        if getattr(args, "teacher_final", None) is not None:
            recipe["teacher_final"] = float(args.teacher_final)
        if args.lr_schedule is not None:
            recipe["lr_schedule"] = args.lr_schedule
        if args.min_lr_ratio is not None:
            recipe["min_lr_ratio"] = float(args.min_lr_ratio)
        if getattr(args, "min_learning_rate", None) is not None:
            recipe["min_lr_ratio"] = float(args.min_learning_rate) / max(float(recipe["learning_rate"]), 1e-12)
            if args.lr_schedule is None:
                recipe["lr_schedule"] = "cosine"
    recipe.setdefault("freeze_encoder", False)
    # Safe runtime speed overrides allowed on both fresh runs and --resume
    if args.crops is not None:
        recipe["crops"] = max(1, int(args.crops))
    if args.d_every is not None:
        recipe["d_every"] = max(1, int(args.d_every))
    if args.reuse_d_real is not None:
        recipe["reuse_d_real"] = bool(args.reuse_d_real)
    if getattr(args, "cudagraph_critics", None) is not None:
        recipe["cudagraph_critics"] = bool(args.cudagraph_critics)
    if getattr(args, "async_prefetch", None) is not None:
        recipe["async_prefetch"] = bool(args.async_prefetch)
    if args.no_fast_critics:
        recipe["fast_critics"] = False
    else:
        recipe.setdefault("fast_critics", True)
    recipe.setdefault("d_every", 1)
    recipe.setdefault("reuse_d_real", True)
    recipe.setdefault("fixed_batch", None)
    recipe.setdefault("cudagraph_critics", False)
    recipe.setdefault("async_prefetch", False)

    torch.manual_seed(recipe["seed"])
    cuda = str(args.device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    use_cg_critics = should_use_cudagraph_critics(recipe, cuda=cuda)
    use_async_prefetch = bool(recipe.get("async_prefetch")) and cuda

    training = AnnotatedDataset(args.train, c, cache_max_items=args.cache_max_items, compact_wave=use_async_prefetch)
    validation = AnnotatedDataset(args.validation, c, cache_max_items=min(args.cache_max_items, 256))
    check_leakage(training, validation)
    if training.annotation != validation.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if training.input_spec.identity != validation.input_spec.identity:
        raise ValueError("train and validation manifests have different input layouts")
    if state is not None and resolve_input_spec(state["input"]).identity != training.input_spec.identity:
        raise ValueError("state input layout differs from dataset input layout")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"{args.output} is not empty; use --resume or a new directory")

    validation_indices = balanced_indices(validation, recipe["validation_size"])
    system, critics = TrainingSystem(c, input_spec=training.input_spec).to(args.device), Discriminators().to(args.device)
    if getattr(args, "dropout", None) is not None:
        set_model_dropout(system.model, float(args.dropout))
    if cuda and recipe.get("fast_critics", True):
        critics = critics.to(memory_format=torch.channels_last)
    frozen_params = freeze_encoder_modules(system) if recipe.get("freeze_encoder", False) else 0
    lr_mult = float(getattr(args, "backbone_lr_mult", 1.0) or 1.0)
    if lr_mult != 1.0:
        voice_params, other_params = [], []
        for pname, p in system.named_parameters():
            if not p.requires_grad:
                continue
            if "voices" in pname or "frame_voices" in pname:
                voice_params.append(p)
            else:
                other_params.append(p)
        param_groups = [
            {"params": other_params, "lr": recipe["learning_rate"] * lr_mult, "lr_mult": lr_mult},
            {"params": voice_params, "lr": recipe["learning_rate"], "lr_mult": 1.0},
        ]
    else:
        param_groups = [p for p in system.parameters() if p.requires_grad]
    adam_extra = {"fused": True} if cuda else {}
    optimizer = torch.optim.AdamW(param_groups, lr=recipe["learning_rate"], betas=(0.8, 0.99), weight_decay=0.01, **adam_extra)
    critic_lr = torch.tensor(recipe["learning_rate"], device=args.device, dtype=torch.float32) if use_cg_critics else recipe["learning_rate"]
    critic_adam_extra = {**adam_extra, **({"capturable": True} if use_cg_critics else {})}
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=critic_lr, betas=(0.8, 0.99), weight_decay=0.0, **critic_adam_extra)
    if recipe.get("fixed_batch") is not None:
        sampler = FixedBatchBucketSampler(training.lengths, int(recipe["fixed_batch"]), recipe["seed"])
    else:
        sampler = BucketSampler(training.lengths, recipe["batch_frames"], recipe["max_batch"], recipe["seed"])
    fingerprints = [training.fingerprint, validation.fingerprint]
    step = 0
    gan_state: dict = {"scale": None, "last_step": None}
    warm_info = None

    if args.resume:
        if state["annotation"] != training.annotation or state["datasets"] != fingerprints:
            raise ValueError("the data differ from the run's (use --init-from to branch)")
        system.load_state_dict(state["system"])
        critics.load_state_dict(state["critics"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        if use_cg_critics:
            for group in critic_optimizer.param_groups:
                if not torch.is_tensor(group["lr"]):
                    group["lr"] = torch.tensor(float(group["lr"]), device=args.device, dtype=torch.float32)
        sampler.load_state(state["sampler"])
        if isinstance(state.get("gan_state"), dict):
            gan_state.update(state["gan_state"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        identity, step = state["identity"], state["step"]
    elif args.init_from:
        old = Config.from_dict(state["config"])
        new_voices = added_voices(old, c)
        if new_voices is None:
            raise ValueError("new config must keep existing config and only append voices")
        if getattr(args, "init_same_voices", False) and new_voices:
            raise ValueError(f"--init-same-voices requires identical voices, but found added voices: {new_voices}")
        anchor_indices = None
        if args.anchor_voices:
            anchor_indices = parse_anchor_voices(args.anchor_voices, old.voices, new_voices)
        load_with_new_voices(system, state["system"], len(old.voices), anchor_indices=anchor_indices)
        if state["step"] >= state["recipe"]["gan_start"] and isinstance(state.get("critics"), dict):
            critics.load_state_dict(state["critics"])
            if isinstance(state.get("critic_optimizer"), dict):
                critic_optimizer.load_state_dict(state["critic_optimizer"])
                if use_cg_critics:
                    for group in critic_optimizer.param_groups:
                        if not torch.is_tensor(group["lr"]):
                            group["lr"] = torch.tensor(float(group["lr"]), device=args.device, dtype=torch.float32)
        identity = read_identity(args.identity) if args.identity else state["identity"]
        step = state["step"]
        recipe["branched_from"] = {
            "step": step,
            "recipe": state["recipe"],
            "datasets": state["datasets"],
            "annotation": state["annotation"],
            "new_voices": new_voices,
            "anchor_voices": args.anchor_voices,
        }
    else:
        identity = read_identity(args.identity)
        recipe["branched_from"] = None
        if args.warm_start_from:
            warm_info = warm_start_from_state(system, critics, args.warm_start_from, load_critics=not args.no_warm_start_critics)
            recipe["warm_started_from"] = warm_info

    if step >= args.steps:
        raise ValueError(f"the state is already at step {step}")

    if recipe.get("compile"):
        apply_compile(system)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n", encoding="utf-8")
    (args.output / "recipe.json").write_text(
        json.dumps({**recipe, "annotation": training.annotation, "train_utterances": len(training), "datasets": fingerprints}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "parameters": sum(p.numel() for p in system.model.parameters()),
                "trainable_parameters": sum(p.numel() for p in system.parameters() if p.requires_grad),
                "frozen_parameters": frozen_params,
                "freeze_encoder": bool(recipe.get("freeze_encoder", False)),
                "dropout": float(c.dropout),
                "gan_ratio": float(recipe.get("gan_ratio", 0.7)),
                "weights": recipe["weights"],
                "train_utterances": len(training),
                "start_step": step,
                "device": str(args.device),
                "amp": recipe.get("amp"),
                "compile": bool(recipe.get("compile")),
                "vocoder_crop_frames": recipe.get("vocoder_crop_frames", 0),
                "gan_start": recipe.get("gan_start"),
                "gan_scale_every": recipe.get("gan_scale_every", 1),
                "crops": recipe.get("crops", 2),
                "d_every": recipe.get("d_every", 1),
                "reuse_d_real": bool(recipe.get("reuse_d_real", True)),
                "fast_critics": bool(recipe.get("fast_critics", True)),
                "fixed_batch": recipe.get("fixed_batch"),
                "cudagraph_critics": use_cg_critics,
                "async_prefetch": use_async_prefetch,
                "gpu_preset": gpu_preset_info,
                "lr_schedule": recipe.get("lr_schedule", "exp"),
                "num_workers": args.num_workers,
                "cache_max_items": args.cache_max_items,
                "warm_start": warm_info,
                "from": str(args.init_from or args.resume or args.warm_start_from or ""),
            }
        ),
        flush=True,
    )

    def save(record):
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None
        record.update(
            validate(
                system,
                validation,
                validation_indices,
                args.device,
                recipe["weights"],
                batch_size=args.val_batch_size,
                amp=recipe.get("amp"),
            )
        )
        torch.set_rng_state(rng)
        if cuda:
            torch.cuda.set_rng_state_all(cuda_rng)
        saved_gan_state = {
            "scale": float(gan_state["scale"].item()) if torch.is_tensor(gan_state.get("scale")) else gan_state.get("scale"),
            "last_step": gan_state.get("last_step"),
        }
        atomic_save(
            {
                "format": TRAINING_FORMAT,
                "config": c.to_dict(),
                "input": training.input_spec.identity,
                "identity": identity,
                "annotation": training.annotation,
                "step": step,
                "datasets": fingerprints,
                "recipe": recipe,
                "gan_state": saved_gan_state,
                "system": _raw_state_dict(system),
                "critics": _raw_state_dict(critics),
                "optimizer": optimizer.state_dict(),
                "critic_optimizer": critic_optimizer.state_dict(),
                "sampler": sampler.state(),
                "torch_rng": rng,
                "cuda_rng": cuda_rng,
            },
            args.output / "last.pt",
        )
        if getattr(args, "save_milestones", False) and (step % args.save_every == 0 or step == args.steps):
            save_checkpoint(args.output / f"step_{step:06d}", system.model, identity, step)
        hf_repo = getattr(args, "hf_backup_repo", None)
        hf_prefix = getattr(args, "hf_backup_prefix", None)
        hf_every = int(getattr(args, "hf_backup_every", 15000) or 15000)
        if hf_repo and hf_prefix and (step % hf_every == 0 or step == args.steps):
            try:
                import tarfile
                from huggingface_hub import HfApi
                api = HfApi()
                info = api.dataset_info(hf_repo)
                if not info.private:
                    raise RuntimeError(f"Refusing backup to non-private HF repo {hf_repo}")
                tar_p = args.output / f"ckpt_step_{step:06d}.tar"
                tmp_p = tar_p.with_suffix(".tar.tmp")
                with tarfile.open(tmp_p, "w") as tf:
                    tf.add(args.output / "last.pt", arcname=f"step_{step:06d}/last.pt")
                    tf.add(args.output / "config.json", arcname=f"step_{step:06d}/config.json")
                    tf.add(args.output / "recipe.json", arcname=f"step_{step:06d}/recipe.json")
                    if (args.output / "metrics.jsonl").is_file():
                        tf.add(args.output / "metrics.jsonl", arcname=f"step_{step:06d}/metrics.jsonl")
                    ms_dir = args.output / f"step_{step:06d}"
                    if ms_dir.is_dir():
                        tf.add(ms_dir, arcname=f"step_{step:06d}/safetensors")
                os.replace(tmp_p, tar_p)
                api.upload_file(
                    path_or_fileobj=str(tar_p),
                    path_in_repo=f"{hf_prefix.rstrip('/')}/{tar_p.name}",
                    repo_id=hf_repo,
                    repo_type="dataset",
                    commit_message=f"Auto-backup full-state checkpoint step {step}",
                )
                tar_p.unlink(missing_ok=True)
                print(json.dumps({"hf_backup_step": step, "repo": hf_repo, "prefix": hf_prefix}), flush=True)
            except Exception as exc:
                print(json.dumps({"hf_backup_error_step": step, "error": str(exc)[:300]}), flush=True)

    start = time.monotonic()
    system.train()
    window, window_counts, window_steps, window_start = {}, defaultdict(int), 0, time.monotonic()
    interrupted = []

    def interrupt(signum, frame):
        interrupted.append(True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    handled = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, interrupt) if handled else None

    use_async_loader = args.num_workers > 0 and recipe.get("micro_batch_frames") is None
    loader_iter = None
    prefetcher = None
    if use_async_loader:
        loader = make_batch_loader(
            training,
            sampler,
            num_steps=args.steps - step,
            num_workers=args.num_workers,
            pin_memory=cuda,
        )
        loader_iter = iter(loader)
        if use_async_prefetch:
            prefetcher = CudaPrefetcher(loader_iter, args.device)

    cg_critics: CudaGraphCritics | None = None

    try:
        while step < args.steps:
            if use_cg_critics and cg_critics is None and step >= recipe["gan_start"]:
                cg_critics = CudaGraphCritics(
                    critics,
                    critic_optimizer,
                    n_crops=int(recipe["fixed_batch"]) * int(recipe["crops"]),
                    crop_samples=int(recipe["crop_samples"]),
                    feature_matching=float(recipe["feature_matching"]),
                    amp=recipe.get("amp"),
                    grad_clip=10.0,
                    support_d_every=(int(recipe.get("d_every", 1)) > 1),
                )
            next_step = step + 1
            is_log_step = (next_step % LOG_EVERY == 0) or (next_step % args.save_every == 0) or (next_step == args.steps)
            if loader_iter is not None:
                batch = next(prefetcher) if prefetcher is not None else to_device(next(loader_iter), args.device, non_blocking=cuda)
                metrics = optimize_step(
                    system,
                    critics,
                    optimizer,
                    critic_optimizer,
                    batch,
                    step,
                    recipe,
                    gan_state=gan_state,
                    compute_extra_metrics=is_log_step,
                    defer_metric_sync=cuda,
                    check_finite=(is_log_step or not cuda),
                    cudagraph_critics=cg_critics,
                )
            else:
                parts = split_batch(sampler.next(), training.lengths, recipe.get("micro_batch_frames"))
                if len(parts) == 1:
                    batch = collate([training[i] for i in parts[0]], args.device)
                    metrics = optimize_step(
                        system,
                        critics,
                        optimizer,
                        critic_optimizer,
                        batch,
                        step,
                        recipe,
                        gan_state=gan_state,
                        compute_extra_metrics=is_log_step,
                        defer_metric_sync=cuda,
                        check_finite=(is_log_step or not cuda),
                        cudagraph_critics=cg_critics,
                    )
                else:
                    batches = [collate([training[i] for i in part], args.device) for part in parts]
                    metrics = accumulate_step(system, critics, optimizer, critic_optimizer, batches, step, recipe, gan_state=gan_state)
            step = next_step
            for key, value in metrics.items():
                if key in window:
                    window[key] = window[key] + value
                else:
                    window[key] = value
                window_counts[key] += 1
            window_steps += 1
            elapsed = time.monotonic() - start
            stop = bool(interrupted) or elapsed >= args.max_seconds or step == args.steps
            keep = stop or step % args.save_every == 0
            if step % LOG_EVERY == 0 or keep:
                if cuda:
                    torch.cuda.synchronize()
                seconds = max(time.monotonic() - window_start, 1e-9)
                record = {}
                for key, value in window.items():
                    v = float(value.item()) if torch.is_tensor(value) else float(value)
                    record[key] = v if key in ("frames", "utterances") else v / max(window_counts[key], 1)
                record.update(
                    step=step,
                    elapsed_seconds=elapsed,
                    steps_per_second=window_steps / seconds,
                    audio_seconds_per_second=record["frames"] * c.hop / c.sample_rate / seconds,
                    learning_rate=optimizer.param_groups[0]["lr"],
                )
                if keep:
                    save(record)
                with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                window, window_counts, window_steps, window_start = {}, defaultdict(int), 0, time.monotonic()
            if stop:
                break
    finally:
        if handled:
            signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    main()
