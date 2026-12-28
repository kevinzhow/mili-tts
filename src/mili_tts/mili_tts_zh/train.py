"""Mandarin zh-l1-1 training, resume, cross-lingual warm-start, add-voice branching, and checkpoint export."""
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
from .data import AnnotatedDataset, BucketSampler, collate, make_batch_loader, split_batch, to_device
from .losses import WEIGHTS, Discriminators, TrainingSystem, accumulate_step, optimize_step
from .model import MiliTTS
from .text import annotation_identity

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
    "reuse_d_real": False,
    "fast_critics": True,
    "vocoder_crop_frames": 0,
    "amp": None,
    "compile": False,
    "teacher_hold": 3000,
    "teacher_ramp": 7000,
    "teacher_final": 0.0,
    "validation_size": 32,
    "seed": 20261113,
    "weights": WEIGHTS,
    "micro_batch_frames": None,
}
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
    if state.get("input") != annotation_identity():
        raise ValueError(f"{path} was trained on tokens of another layout: {state.get('input')}")
    return state


def model_from_state(path, device="cpu"):
    state = read_state(path)
    model = MiliTTS(Config.from_dict(state["config"]))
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


def save_checkpoint(folder, model, identity, step):
    src = identity.get("source")
    if not (isinstance(src, dict) and src.get("repository") and src.get("commit")):
        src = source()
    checkpoint.save(folder, model, {**identity, "source": src}, step)


def added_voices(old, new):
    known = len(old.voices)
    if new.voices[:known] != old.voices or dataclasses.replace(old, voices=new.voices, phase_noise=new.phase_noise) != new:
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

    Re-initializes language/speaker embeddings (`tokens`, `stress`, `voices`, `frame_voices`) for zh-l1-1.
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


def checkpoint_main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh checkpoint")
    parser.add_argument("state", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    state = read_state(args.state)
    save_checkpoint(args.folder, model_from_state(args.state), state["identity"], state["step"])
    print(f"wrote {args.folder}: step {state['step']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh train")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", help="comma-separated voice names for a new model")
    parser.add_argument("--voices-file", type=Path, help="file with one voice name per line (for 200+ speaker runs)")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--init-from", type=Path, help="branch from a zh-l1-1 last.pt (optionally appending voices)")
    parser.add_argument("--warm-start-from", type=Path, help="cross-lingual warm-start from e.g. ja-l1-1 base/last.pt")
    parser.add_argument("--no-warm-start-critics", action="store_true", help="skip transferring critic weights on warm-start")
    parser.add_argument("--anchor-voices", help="base voices to average for added voices ('a1,a2' or 'v1=a1,a2;v2=b1,b2')")
    parser.add_argument("--save-milestones", action="store_true", help="also export step_XXXXXX safetensors folder on every --save-every")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--amp", choices=("none", "bf16"), default=None)
    parser.add_argument("--compile", action="store_true", help="torch.compile transformer stacks (dynamic=True)")
    parser.add_argument("--vocoder-crop-frames", type=int, default=None, help="0=full utterance, e.g. 64 or 96 for fast pretrain")
    parser.add_argument("--gan-start", type=int, default=None, help="step at which adversarial phase begins")
    parser.add_argument("--gan-scale-every", type=int, default=None, help="recompute/EMA gan_scale every N steps (default 1)")
    parser.add_argument("--crops", type=int, default=None, help="number of random critic waveform crops per utterance (default 2; 1 for L4 2x+ mode)")
    parser.add_argument("--d-every", type=int, default=None, help="update discriminator weights every N steps (default 1)")
    parser.add_argument("--reuse-d-real", action="store_true", help="reuse detached D real features for G feature matching")
    parser.add_argument("--no-fast-critics", action="store_true", help="disable channels_last + Triton FP32 FM + single-backward gan_scale fast path")
    parser.add_argument("--learning-rate", type=float, default=None, help="override base learning rate")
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
    if args.resume and (args.init_from or args.warm_start_from or args.identity or args.config or args.voices or args.voices_file or args.recipe):
        parser.error("--resume cannot be combined with --init-from, --warm-start-from, --identity, --config, --voices, or --recipe")
    if args.init_from and args.warm_start_from:
        parser.error("use either --init-from or --warm-start-from, not both")
    if args.init_from and (args.voices or args.voices_file):
        parser.error("use --config to append new voices when branching with --init-from")
    voice_specs = sum(bool(x) for x in (args.config, args.voices, args.voices_file))
    if not args.resume and not args.init_from and not (args.identity and voice_specs == 1):
        parser.error("a new model requires --identity and exactly one of --config, --voices, or --voices-file")
    train(args)


def train(args):
    if args.resume:
        state = read_state(args.resume, args.device)
    elif args.init_from:
        state = read_state(args.init_from, args.device)
    else:
        state = None

    if args.config:
        c = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    elif args.voices_file:
        voices = tuple(v.strip() for v in args.voices_file.read_text(encoding="utf-8").splitlines() if v.strip())
        c = Config(voices=voices)
    elif args.voices:
        c = Config(voices=tuple(v.strip() for v in args.voices.split(",") if v.strip()))
    else:
        c = Config.from_dict(state["config"])

    recipe = dict(state["recipe"]) if args.resume else {**RECIPE, **(read_json(args.recipe, RECIPE) if args.recipe else {})}
    if not args.resume:
        recipe["total_steps"] = int(args.steps)
        if args.amp is not None:
            recipe["amp"] = None if args.amp == "none" else args.amp
        if args.compile:
            recipe["compile"] = True
        if args.vocoder_crop_frames is not None:
            recipe["vocoder_crop_frames"] = int(args.vocoder_crop_frames)
        if args.gan_start is not None:
            recipe["gan_start"] = int(args.gan_start)
        if args.gan_scale_every is not None:
            recipe["gan_scale_every"] = max(1, int(args.gan_scale_every))
        if args.learning_rate is not None:
            recipe["learning_rate"] = float(args.learning_rate)
        if args.lr_schedule is not None:
            recipe["lr_schedule"] = args.lr_schedule
        if args.min_lr_ratio is not None:
            recipe["min_lr_ratio"] = float(args.min_lr_ratio)
    # Safe runtime speed overrides allowed on both fresh runs and --resume
    if args.crops is not None:
        recipe["crops"] = max(1, int(args.crops))
    if args.d_every is not None:
        recipe["d_every"] = max(1, int(args.d_every))
    if args.reuse_d_real:
        recipe["reuse_d_real"] = True
    if args.no_fast_critics:
        recipe["fast_critics"] = False
    else:
        recipe.setdefault("fast_critics", True)
    recipe.setdefault("d_every", 1)
    recipe.setdefault("reuse_d_real", False)

    torch.manual_seed(recipe["seed"])
    cuda = str(args.device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    training = AnnotatedDataset(args.train, c, cache_max_items=args.cache_max_items)
    validation = AnnotatedDataset(args.validation, c, cache_max_items=min(args.cache_max_items, 256))
    check_leakage(training, validation)
    if training.annotation != validation.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"{args.output} is not empty; use --resume or a new directory")

    validation_indices = balanced_indices(validation, recipe["validation_size"])
    system, critics = TrainingSystem(c).to(args.device), Discriminators().to(args.device)
    if cuda and recipe.get("fast_critics", True):
        critics = critics.to(memory_format=torch.channels_last)
    adam_extra = {"fused": True} if cuda else {}
    optimizer = torch.optim.AdamW(system.parameters(), lr=recipe["learning_rate"], betas=(0.8, 0.99), weight_decay=0.01, **adam_extra)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=recipe["learning_rate"], betas=(0.8, 0.99), weight_decay=0.0, **adam_extra)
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
        anchor_indices = None
        if args.anchor_voices:
            anchor_indices = parse_anchor_voices(args.anchor_voices, old.voices, new_voices)
        load_with_new_voices(system, state["system"], len(old.voices), anchor_indices=anchor_indices)
        if state["step"] > state["recipe"]["gan_start"]:
            critics.load_state_dict(state["critics"])
            critic_optimizer.load_state_dict(state["critic_optimizer"])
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
                "reuse_d_real": bool(recipe.get("reuse_d_real", False)),
                "fast_critics": bool(recipe.get("fast_critics", True)),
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
        atomic_save(
            {
                "format": TRAINING_FORMAT,
                "config": c.to_dict(),
                "input": annotation_identity(),
                "identity": identity,
                "annotation": training.annotation,
                "step": step,
                "datasets": fingerprints,
                "recipe": recipe,
                "gan_state": gan_state,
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
    if use_async_loader:
        loader = make_batch_loader(
            training,
            sampler,
            num_steps=args.steps - step,
            num_workers=args.num_workers,
            pin_memory=cuda,
        )
        loader_iter = iter(loader)

    try:
        while step < args.steps:
            next_step = step + 1
            is_log_step = (next_step % LOG_EVERY == 0) or (next_step % args.save_every == 0) or (next_step == args.steps)
            if loader_iter is not None:
                batch_cpu = next(loader_iter)
                batch = to_device(batch_cpu, args.device, non_blocking=cuda)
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
