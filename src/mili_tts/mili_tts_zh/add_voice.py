"""Two-track one-command `mili-tts-zh add-voice` CLI and pipeline orchestration.

Supports:
  - Track A (`--ref-audio <10-30s.wav>`): Balanced 700-sentence tone-bigram prompt set +
    Apache-2.0 Qwen3-TTS-12Hz-1.7B-Base teacher synthesis (`x_vector_only_mode=True`) +
    3-stage QC (audio hygiene, FunASR paraformer-zh CER + ECAPA cosine, MFA mandarin_mfa v3.0 +
    torchfcpe tone_gate.py) -> F0-nearest anchor init -> replay FT -> phase-noise sweep ->
    standalone Q8_0 GGUF export.
  - Track B (`--studio-manifest <jsonl>`): Direct studio WAV ingestion (24 kHz soxr HQ resample +
    peak normalize + torchfcpe + MFA + tone_gate.py) -> F0-nearest anchor init -> replay FT ->
    phase-noise sweep -> standalone Q8_0 GGUF export.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

from . import config as checkpoint
from . import export_gguf
from .audio import extract as extract_audio_features
from .audio import trim_edges_with_offset
from .config import Config
from .tone_gate import ToneGateConfig, check_utterance_tones, f0_from_prosody
from .voice import DEPTHS, set_phase_noise, slice_single_voice

# Strict commercial license allowlist enforced at every data/teacher boundary.
ALLOWED_COMMERCIAL_LICENSES = frozenset({"Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0", "CC0"})
_LICENSE_CANONICAL = {lic.lower(): lic for lic in ALLOWED_COMMERCIAL_LICENSES}
_FORBIDDEN_LICENSE_TOKENS = ("nc", "non-commercial", "noncommercial", "gpl", "agpl", "lgpl", "research-only", "cc-by-nc")

DEFAULT_TEACHER_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_TEACHER_LICENSE = "Apache-2.0"
DEFAULT_PROMPT_COUNT = 700

# Seed carrier phrases covering all 16 Mandarin tone bigrams (T1..T4 x T1..T4) + neutral T5 + sandhi.
_TONE_BIGRAM_SEEDS: tuple[tuple[str, str], ...] = (
    ("1-1", "今天天空非常清新，大家一起出发。"),
    ("1-2", "春风吹来，山坡上的茶园格外明亮。"),
    ("1-3", "清晨起早，轻轻打开窗户呼吸空气。"),
    ("1-4", "高楼外面，阳光照亮宽阔的大道。"),
    ("2-1", "河流奔腾，长桥横跨平静的水面。"),
    ("2-2", "明年春天，田园里的茶树全部发芽。"),
    ("2-3", "人民广场，银杏树影在微风里摇摆。"),
    ("2-4", "城市里面，来往车辆秩序井然有序。"),
    ("3-1", "早起听歌，小鸟在枝头轻轻地鸣叫。"),
    ("3-2", "雨水滋润，草坪和花坛都变得鲜活。"),
    ("3-3", "古老水井，小小广场上有很多旅人。"),
    ("3-4", "晚上散步，海面上的灯火格外灿烂。"),
    ("4-1", "夏夜微凉，月光洒在安静的书桌上。"),
    ("4-2", "道路宽敞，树林旁的果园满是清香。"),
    ("4-3", "四季变换，夜晚的风声让人很安心。"),
    ("4-4", "大雨过后，世界立刻显得干净透亮。"),
)

_TONE_BIGRAM_PREFIXES: tuple[str, ...] = (
    "听说",
    "每天",
    "现在",
    "其实",
    "另外",
    "通常",
    "最近",
    "周末",
    "早晨",
    "傍晚",
    "去年",
    "今年",
)

_TONE_BIGRAM_SUFFIXES: tuple[str, ...] = (
    "一切都很顺利。",
    "大家觉得很满意。",
    "记录下来留作参考。",
    "不妨再仔细看看。",
)


def validate_commercial_license(license_id: str, *, context: str = "dataset") -> str:
    """Validate that a license identifier is on the strict commercial allowlist."""
    if not isinstance(license_id, str) or not license_id.strip():
        raise ValueError(f"{context} license is required; allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}")
    raw = license_id.strip()
    lowered = raw.lower()
    if any(tok in re.split(r"[^a-z0-9]+", lowered) or tok in lowered for tok in _FORBIDDEN_LICENSE_TOKENS):
        raise ValueError(
            f"{context} license {raw!r} is rejected (non-commercial/copyleft forbidden); "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )
    canonical = _LICENSE_CANONICAL.get(lowered)
    if canonical is None:
        raise ValueError(
            f"{context} license {raw!r} is not on the commercial allowlist; "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )
    return canonical


def build_balanced_prompt_set(count: int = DEFAULT_PROMPT_COUNT) -> list[dict]:
    """Generate a deterministic tone-bigram-balanced Mandarin prompt set of `count` sentences."""
    if count < 1:
        raise ValueError("prompt count must be >= 1")
    prompts: list[dict] = []
    n_seeds = len(_TONE_BIGRAM_SEEDS)
    n_pre = len(_TONE_BIGRAM_PREFIXES)
    n_suf = len(_TONE_BIGRAM_SUFFIXES)
    for i in range(count):
        bigram, base = _TONE_BIGRAM_SEEDS[i % n_seeds]
        cycle = i // n_seeds
        if cycle == 0:
            text = base
        else:
            pre = _TONE_BIGRAM_PREFIXES[cycle % n_pre]
            suf = _TONE_BIGRAM_SUFFIXES[(cycle // n_pre) % n_suf]
            text = f"{pre}，{base}{suf}"
        prompts.append({"id": f"p_{i + 1:04d}", "tone_bigram": bigram, "text": text})
    return prompts


def load_or_build_prompt_set(prompts_path: Path | None, count: int = DEFAULT_PROMPT_COUNT) -> list[dict]:
    """Load prompts from JSONL/TXT or build a balanced tone-bigram prompt set."""
    if prompts_path is None:
        return build_balanced_prompt_set(count)
    path = Path(prompts_path)
    if not path.exists():
        raise FileNotFoundError(f"prompts file not found: {path}")
    rows: list[dict] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            obj = json.loads(s)
            rows.append({"id": str(obj.get("id", f"p_{idx:04d}")), "text": str(obj["text"])})
        else:
            rows.append({"id": f"p_{idx:04d}", "text": s})
    if not rows:
        raise ValueError(f"prompts file {path} is empty")
    return rows


def select_f0_nearest_anchors(
    base_speaker_f0_hz: dict[str, float],
    target_f0_hz: float,
    top_k: int = 5,
) -> list[str]:
    """Return top_k base speaker names nearest to target_f0_hz in log-F0 (semitone) space."""
    if target_f0_hz <= 0.0 or not math.isfinite(target_f0_hz):
        raise ValueError(f"target_f0_hz must be finite and > 0, got {target_f0_hz}")
    if not base_speaker_f0_hz:
        raise ValueError("base_speaker_f0_hz must not be empty")
    target_log = math.log2(float(target_f0_hz))
    scored: list[tuple[float, str]] = []
    for name, hz in base_speaker_f0_hz.items():
        if hz <= 0.0 or not math.isfinite(hz):
            continue
        dist_st = abs(12.0 * (math.log2(float(hz)) - target_log))
        scored.append((dist_st, name))
    if not scored:
        raise ValueError("no valid positive F0 entries in base_speaker_f0_hz")
    scored.sort(key=lambda item: (item[0], item[1]))
    return [name for _, name in scored[: max(1, top_k)]]


def resample_and_normalize(
    wave: np.ndarray,
    orig_sr: int,
    target_sr: int = 24000,
    target_peak: float = 0.95,
) -> np.ndarray:
    """Resample mono audio to 24 kHz with soxr HQ and peak-normalize cleanly."""
    import soxr

    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("expected non-empty finite audio")
    if orig_sr != target_sr:
        arr = soxr.resample(arr, orig_sr, target_sr, quality="HQ").astype(np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        raise ValueError("audio clip is effectively silent")
    if peak > 0.0:
        arr = (arr * (target_peak / peak)).astype(np.float32)
    return arr


@dataclass(frozen=True)
class AddVoicePlan:
    track: str
    voice: str
    license: str
    out_dir: str
    base_checkpoint: str | None
    weights: str
    dry_run: bool
    n_prompts_or_clips: int
    teacher_model: str | None
    teacher_x_vector_only: bool
    critic_warmup_steps: int
    anchor_speakers: tuple[str, ...]
    stages: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def validate_studio_manifest(manifest_path: Path, default_license: str) -> list[dict]:
    """Read and validate a Track B JSONL manifest, enforcing commercial license allowlist on every row."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"studio manifest not found: {manifest_path}")
    rows: list[dict] = []
    for idx, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        for req in ("id", "wav", "text"):
            if not obj.get(req):
                raise ValueError(f"manifest line {idx} missing required field {req!r}")
        row_lic = obj.get("license", default_license)
        obj["license"] = validate_commercial_license(row_lic, context=f"manifest row {obj['id']}")
        rows.append(obj)
    if not rows:
        raise ValueError(f"studio manifest {manifest_path} contains no rows")
    return rows


def ingest_studio_manifest(
    manifest_rows: list[dict],
    out_dir: Path,
    voice: str,
    config: Config | None = None,
    tone_gate_config: ToneGateConfig = ToneGateConfig(),
    device: str = "cpu",
    use_fcpe: bool = True,
) -> dict:
    """Track B ingestion: 24 kHz soxr HQ resample, peak normalize, optional torchfcpe + tone_gate QC."""
    cfg = config or Config(voices=(voice,))
    wav_out_dir = out_dir / "wav_24k"
    wav_out_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict] = []
    rejected: list[dict] = []
    clip_medians_hz: list[float] = []

    for row in manifest_rows:
        wav_path = Path(row["wav"])
        if not wav_path.exists():
            rejected.append({"id": row["id"], "reasons": [f"missing_wav:{wav_path}"]})
            continue
        raw_wave, sr = sf.read(str(wav_path), dtype="float32")
        try:
            wave_24k = resample_and_normalize(raw_wave, int(sr), target_sr=cfg.sample_rate)
            trimmed, trim_start = trim_edges_with_offset(wave_24k, cfg)
        except ValueError as err:
            rejected.append({"id": row["id"], "reasons": [str(err)]})
            continue

        norm_path = wav_out_dir / f"{row['id']}.wav"
        sf.write(str(norm_path), trimmed, cfg.sample_rate, subtype="PCM_16")

        f0_hz: np.ndarray | None = None
        if use_fcpe:
            feats = extract_audio_features(trimmed, cfg, device=device)
            f0_hz = f0_from_prosody(feats["prosody"].numpy(), cfg.pitch_reference_hz)
        elif "f0_hz" in row:
            f0_hz = np.asarray(row["f0_hz"], dtype=np.float32)

        if f0_hz is not None:
            voiced = f0_hz[f0_hz > 0.0]
            if voiced.size > 0:
                clip_medians_hz.append(float(np.median(voiced)))

        tone_report = None
        if f0_hz is not None and all(k in row for k in ("symbols", "tones", "durations")):
            syms = row["symbols"].split() if isinstance(row["symbols"], str) else list(row["symbols"])
            tg = check_utterance_tones(syms, row["tones"], row["durations"], f0_hz, config=tone_gate_config)
            tone_report = tg.to_dict()
            if not tg.passed:
                rejected.append({"id": row["id"], "reasons": list(tg.reasons), "tone_gate": tone_report})
                continue

        accepted.append(
            {
                "id": row["id"],
                "speaker": voice,
                "text": row["text"],
                "wav_24k": str(norm_path),
                "trim_offset_sec": round(trim_start / cfg.sample_rate, 6),
                "duration_sec": round(len(trimmed) / cfg.sample_rate, 4),
                "license": row["license"],
                "tone_gate": tone_report,
            }
        )

    summary = {
        "voice": voice,
        "total": len(manifest_rows),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "median_f0_hz": round(float(np.median(clip_medians_hz)), 2) if clip_medians_hz else None,
        "accepted_rows": accepted,
        "rejected_rows": rejected,
    }
    (out_dir / "ingest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def export_standalone_voice_gguf(
    checkpoint_dir: Path,
    out_gguf: Path,
    voice: str,
    weights: str = "q8",
    phase_noise: float | None = None,
) -> dict:
    """Optionally set voice phase_noise, slice standalone voice, and export layout-2 GGUF."""
    from .infer import load as load_model

    model = load_model(checkpoint_dir, device="cpu")
    if voice not in model.config.voices:
        raise ValueError(f"voice {voice!r} not in checkpoint voices {model.config.voices}")
    if phase_noise is not None:
        depths = {v: model.config.phase_noise[i] for i, v in enumerate(model.config.voices)}
        depths[voice] = float(phase_noise)
        set_phase_noise(model, depths)
    sliced = slice_single_voice(model, voice)
    tmp_ckpt = out_gguf.parent / f".{voice}_standalone_ckpt"
    card = dict(model.card)
    card["name"] = f"{card['name']}-{voice}"
    checkpoint.save(tmp_ckpt, sliced, card, card["step"])
    return export_gguf.convert_checkpoint(tmp_ckpt, out_gguf, weights=weights, voice=voice)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mili-tts-zh add-voice",
        description="Two-track Mandarin voice enrollment CLI (Track A reference-audio synthesis or Track B studio manifest) with strict commercial license enforcement, torchfcpe tone_gate QC, F0-nearest anchor init, and standalone Q8_0 GGUF export.",
    )
    track = parser.add_mutually_exclusive_group(required=True)
    track.add_argument("--ref-audio", type=Path, help="Track A: 10-30s clean reference WAV for Qwen3-TTS-12Hz-1.7B-Base synthesis")
    track.add_argument("--studio-manifest", type=Path, help="Track B: JSONL manifest of real studio WAVs ({id, wav, text[, license]})")

    parser.add_argument("--voice", required=True, help="Target voice identifier (e.g. my_voice_zh)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for artifacts, QC reports, and GGUF")
    parser.add_argument("--base-checkpoint", type=Path, default=None, help="Base multi-speaker or single-voice checkpoint directory")
    parser.add_argument("--base-f0-json", type=Path, default=None, help="Optional JSON map {speaker: median_f0_hz} for F0-nearest anchor selection")
    parser.add_argument("--target-f0-hz", type=float, default=None, help="Optional target median F0 (Hz) override for anchor selection")
    parser.add_argument("--anchor-top-k", type=int, default=5, help="Number of F0-nearest base speakers for embedding init (default: 5)")
    parser.add_argument("--license", default="Apache-2.0", help="Commercial dataset/voice license (allowlist: Apache-2.0, MIT, CC-BY-4.0, CC0-1.0, CC0)")
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL, help="Track A teacher model repo/path")
    parser.add_argument("--teacher-license", default=DEFAULT_TEACHER_LICENSE, help="Track A teacher license (enforced against allowlist)")
    parser.add_argument("--prompts", type=Path, default=None, help="Track A prompt set path (default: built-in balanced 700-sentence tone-bigram set)")
    parser.add_argument("--prompt-count", type=int, default=DEFAULT_PROMPT_COUNT, help="Track A prompt count when generating balanced set (default: 700)")
    parser.add_argument("--critic-warmup-steps", type=int, default=500, help="Frozen-generator critic warmup steps when branching from a single-voice model")
    parser.add_argument("--weights", choices=("f32", "f16", "q8", "q4"), default="q8", help="Standalone GGUF quantization (default: q8)")
    parser.add_argument("--phase-noise", type=float, default=None, help="Optional fixed phase-noise depth (skips sweep when set)")
    parser.add_argument("--device", default="cpu", help="Device for feature extraction / training (default: cpu)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs, license allowlist, anchors, and write plan.json without running training")
    parser.add_argument("--skip-train", action="store_true", help="Run Track B ingestion + tone_gate + anchor selection + standalone GGUF export without GPU fine-tuning")
    return parser


def run_add_voice(args: argparse.Namespace) -> dict:
    """Validate boundaries, construct plan, and execute Track A or Track B add-voice workflow."""
    voice_license = validate_commercial_license(args.license, context="voice/dataset")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_track_a = args.ref_audio is not None
    track = "track_a_ref_audio" if is_track_a else "track_b_studio_manifest"
    teacher_model = None
    manifest_rows: list[dict] = []
    prompts: list[dict] = []

    if is_track_a:
        validate_commercial_license(args.teacher_license, context="teacher model")
        ref_path = Path(args.ref_audio)
        if not ref_path.exists():
            raise FileNotFoundError(f"reference audio not found: {ref_path}")
        info = sf.info(str(ref_path))
        if info.duration < 3.0 or info.duration > 60.0:
            raise ValueError(f"reference audio duration {info.duration:.2f}s outside [3.0, 60.0]s")
        prompts = load_or_build_prompt_set(args.prompts, count=args.prompt_count)
        teacher_model = args.teacher_model
        n_items = len(prompts)
        stages = (
            "load_balanced_tone_bigram_prompts",
            "synthesize_teacher_qwen3_x_vector_only",
            "qc_audio_hygiene_funasr_cer_ecapa",
            "align_mfa_mandarin_v3_and_tone_gate",
            "select_f0_nearest_anchors",
            "replay_finetune_zh_l1_1",
            "phase_noise_calibration_sweep",
            f"export_standalone_{args.weights}_gguf",
        )
    else:
        manifest_rows = validate_studio_manifest(Path(args.studio_manifest), default_license=voice_license)
        n_items = len(manifest_rows)
        stages = (
            "ingest_studio_wav_24k_soxr_hq_normalize",
            "extract_torchfcpe_mfa_and_tone_gate",
            "select_f0_nearest_anchors",
            "replay_finetune_zh_l1_1",
            "phase_noise_calibration_sweep",
            f"export_standalone_{args.weights}_gguf",
        )

    # Determine F0-nearest anchors if base F0 metadata is supplied
    anchors: list[str] = []
    if args.base_f0_json is not None and args.target_f0_hz is not None:
        base_f0 = json.loads(Path(args.base_f0_json).read_text(encoding="utf-8"))
        anchors = select_f0_nearest_anchors(base_f0, args.target_f0_hz, top_k=args.anchor_top_k)

    # Detect single-voice base checkpoint -> enable frozen-generator critic warmup
    critic_warmup = 0
    if args.base_checkpoint is not None:
        cfg, _ = checkpoint.read(args.base_checkpoint)
        if len(cfg.voices) == 1:
            critic_warmup = int(args.critic_warmup_steps)

    plan = AddVoicePlan(
        track=track,
        voice=args.voice,
        license=voice_license,
        out_dir=str(out_dir),
        base_checkpoint=str(args.base_checkpoint) if args.base_checkpoint else None,
        weights=args.weights,
        dry_run=bool(args.dry_run),
        n_prompts_or_clips=n_items,
        teacher_model=teacher_model,
        teacher_x_vector_only=is_track_a,
        critic_warmup_steps=critic_warmup,
        anchor_speakers=tuple(anchors),
        stages=stages,
    )
    (out_dir / "plan.json").write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result: dict = {"plan": plan.to_dict()}
    if is_track_a:
        prompts_out = out_dir / "prompts.jsonl"
        prompts_out.write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts),
            encoding="utf-8",
        )
        result["prompts_path"] = str(prompts_out)

    if args.dry_run:
        return result

    if not is_track_a:
        ingest = ingest_studio_manifest(
            manifest_rows=manifest_rows,
            out_dir=out_dir,
            voice=args.voice,
            device=args.device,
            use_fcpe=not args.skip_train,
        )
        result["ingest"] = {k: v for k, v in ingest.items() if k not in ("accepted_rows", "rejected_rows")}
        if args.base_f0_json is not None and not anchors:
            target_hz = args.target_f0_hz or ingest.get("median_f0_hz")
            if target_hz:
                base_f0 = json.loads(Path(args.base_f0_json).read_text(encoding="utf-8"))
                anchors = select_f0_nearest_anchors(base_f0, float(target_hz), top_k=args.anchor_top_k)
                result["anchor_speakers"] = anchors

        if args.skip_train and args.base_checkpoint is not None:
            cfg, _ = checkpoint.read(args.base_checkpoint)
            export_voice = args.voice if args.voice in cfg.voices else cfg.voices[0]
            gguf_path = out_dir / f"{args.voice}_{args.weights}.gguf"
            result["gguf"] = export_standalone_voice_gguf(
                checkpoint_dir=args.base_checkpoint,
                out_gguf=gguf_path,
                voice=export_voice,
                weights=args.weights,
                phase_noise=args.phase_noise,
            )
            return result

    raise RuntimeError(
        "add-voice handles planning, ingestion, tone-gate QC, and standalone export rather than launching training directly. "
        "Pass --dry-run to emit the validated plan or --skip-train (Track B) for ingestion and GGUF export. "
        "To train a 126 KiB bilingual FiLM adapter on the frozen zh-en-l1-1 trunk, run `mili-tts-zh train-film`; "
        "to run full model fine-tuning or replay branching, run `mili-tts-zh train`."
    )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = run_add_voice(args)
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"mili-tts-zh add-voice: error: {err}", file=sys.stderr)
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
