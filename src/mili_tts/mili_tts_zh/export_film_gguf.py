"""Self-contained `.film.gguf` v1 exporter & verified reader (`mili_tts_film_v1`).

Wire contract matches `FILM_GGUF_SPEC.md` shared with `chibi_tts_flutter` (`chibi-tts::film`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file

from .export_gguf import ALIGNMENT, BLOCK, FILE_TYPES, Writer, q8_0, read_gguf
from .film_adapter import FiLMV1Config, FiLMVoiceAdapterV1

FILM_ARCH = "mili_tts_film_v1"
FILM_TYPE = "adapter"
FILM_VERSION = 1
QUANT_MODES = ("q8_0", "f16", "f32")
FILM_1D_DTYPES = ("f32", "f16")
QUANT_TO_FILE_TYPE = {
    "q8_0": FILE_TYPES["q8"],
    "f16": FILE_TYPES["f16"],
    "f32": FILE_TYPES["f32"],
}


class _FilmWriter(Writer):
    def tensor(self, name: str, array, kind: str = "f32"):
        if name in self.tensors:
            raise ValueError(f"tensor {name} given twice")
        arr = np.ascontiguousarray(np.asarray(array, np.float32))
        if not np.isfinite(arr).all():
            raise ValueError(f"tensor {name} contains non-finite values")
        if kind == "f32":
            raw = arr.astype("<f4").tobytes()
        elif kind == "f16":
            raw = arr.astype("<f2").tobytes()
        elif kind == "q8":
            if arr.size % BLOCK:
                raise ValueError(f"{name}: numel {arr.size} not divisible by {BLOCK}")
            raw = q8_0(arr).tobytes()
        else:
            raise ValueError(f"unsupported tensor kind {kind!r} for {name}")
        self.tensors[name] = (list(arr.shape), kind, raw)


def expected_tensor_specs(config: FiLMV1Config) -> list[tuple[str, tuple[int, ...], bool]]:
    """Return canonical `(name, shape, is_2d)` manifest matching `FiLMVoiceAdapterV1.state_dict()`."""
    c = config
    specs: list[tuple[str, tuple[int, ...], bool]] = [
        ("token_voice_delta", (c.channels,), False),
        ("frame_voice_delta", (c.channels,), False),
    ]
    for k in range(c.encoder_layers):
        specs.append((f"encoder_films.{k}.gamma", (c.channels,), False))
        specs.append((f"encoder_films.{k}.beta", (c.channels,), False))
    if c.encoder_rank > 0:
        for k in range(c.encoder_layers):
            specs.append((f"encoder_lr.{k}.down.weight", (c.encoder_rank, c.channels), True))
            specs.append((f"encoder_lr.{k}.up.weight", (c.channels, c.encoder_rank), True))

    specs.extend([
        ("duration_film.gamma", (c.predictor_channels,), False),
        ("duration_film.beta", (c.predictor_channels,), False),
        ("duration_bias", (2,), False),
    ])

    for k in range(c.prosody_layers):
        specs.append((f"prosody_films.{k}.gamma", (c.channels,), False))
        specs.append((f"prosody_films.{k}.beta", (c.channels,), False))
    if c.prosody_rank > 0:
        for k in range(c.prosody_layers):
            specs.append((f"prosody_lr.{k}.down.weight", (c.prosody_rank, c.channels), True))
            specs.append((f"prosody_lr.{k}.up.weight", (c.channels, c.prosody_rank), True))

    specs.extend([
        ("prosody_out_film.gamma", (c.channels,), False),
        ("prosody_out_film.beta", (c.channels,), False),
        ("prosody_head_bias", (3,), False),
        ("prosody_proj_film.gamma", (c.channels,), False),
        ("prosody_proj_film.beta", (c.channels,), False),
    ])

    for k in range(c.acoustic_layers):
        specs.append((f"acoustic_films.{k}.gamma", (c.channels,), False))
        specs.append((f"acoustic_films.{k}.beta", (c.channels,), False))
    if c.acoustic_rank > 0:
        for k in range(c.acoustic_layers):
            specs.append((f"acoustic_lr.{k}.down.weight", (c.acoustic_rank, c.channels), True))
            specs.append((f"acoustic_lr.{k}.up.weight", (c.channels, c.acoustic_rank), True))

    specs.extend([
        ("acoustic_out_film.gamma", (c.channels,), False),
        ("acoustic_out_film.beta", (c.channels,), False),
        ("vocoder_in_film.gamma", (c.channels,), False),
        ("vocoder_in_film.beta", (c.channels,), False),
    ])

    if c.vocoder_rank > 0:
        specs.extend([
            ("harmonic_lr.down.weight", (c.vocoder_rank, c.channels), True),
            ("harmonic_lr.up.weight", (c.harmonic_out_dim, c.vocoder_rank), True),
        ])
    specs.append(("harmonic_bias", (c.harmonic_out_dim,), False))
    if c.vocoder_rank > 0:
        specs.extend([
            ("noise_lr.down.weight", (c.vocoder_rank, c.channels), True),
            ("noise_lr.up.weight", (c.noise_out_dim, c.vocoder_rank), True),
        ])
    specs.append(("noise_bias", (c.noise_out_dim,), False))
    return specs


def _is_film_affine_1d(name: str) -> bool:
    return name.endswith(".gamma") or name.endswith(".beta")


def _select_tensor_kind(name: str, shape: tuple[int, ...], is_2d: bool, quant: str, film_1d_dtype: str) -> str:
    if is_2d:
        if quant == "q8_0":
            numel = int(math.prod(shape))
            return "q8" if numel % BLOCK == 0 else "f16"
        if quant == "f16":
            return "f16"
        if quant == "f32":
            return "f32"
        raise ValueError(f"unsupported quant mode {quant!r}")
    if film_1d_dtype == "f16" and _is_film_affine_1d(name):
        return "f16"
    return "f32"


def _require_non_empty_str(field: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value.strip()


def _validate_base_voice_index(value: int | None) -> int:
    if value is None:
        return -1
    if isinstance(value, bool) or not isinstance(value, int) or value < -1:
        raise ValueError(f"base_voice_index must be -1 (mean) or a non-negative integer, got {value!r}")
    return int(value)


def _validate_optional_phase_noise(
    phase_noise: float | None,
    phase_noise_start_hz: float | None,
    phase_noise_full_hz: float | None,
    phase_noise_smooth: int | None,
    trunk_keys: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    if phase_noise is not None:
        if isinstance(phase_noise, bool):
            raise ValueError(f"film.phase_noise must be a float, got {phase_noise!r}")
        val = float(phase_noise)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"film.phase_noise must be finite and >= 0.0, got {phase_noise!r}")
        out["film.phase_noise"] = val

    if phase_noise_start_hz is not None:
        if isinstance(phase_noise_start_hz, bool):
            raise ValueError(f"film.phase_noise_start_hz must be a float, got {phase_noise_start_hz!r}")
        start = float(phase_noise_start_hz)
        if not math.isfinite(start) or start < 0.0:
            raise ValueError(f"film.phase_noise_start_hz must be finite and >= 0.0, got {phase_noise_start_hz!r}")
        out["film.phase_noise_start_hz"] = start

    if phase_noise_full_hz is not None:
        if isinstance(phase_noise_full_hz, bool):
            raise ValueError(f"film.phase_noise_full_hz must be a float, got {phase_noise_full_hz!r}")
        full = float(phase_noise_full_hz)
        if not math.isfinite(full) or full <= 0.0:
            raise ValueError(f"film.phase_noise_full_hz must be finite and > 0.0, got {phase_noise_full_hz!r}")
        out["film.phase_noise_full_hz"] = full

    eff_start = out.get("film.phase_noise_start_hz")
    eff_full = out.get("film.phase_noise_full_hz")
    if eff_start is None and trunk_keys is not None and "chibi-tts.phase_noise_start" in trunk_keys:
        eff_start = float(trunk_keys["chibi-tts.phase_noise_start"])
    if eff_full is None and trunk_keys is not None and "chibi-tts.phase_noise_full" in trunk_keys:
        eff_full = float(trunk_keys["chibi-tts.phase_noise_full"])
    if eff_start is not None and eff_full is not None and eff_full <= eff_start:
        raise ValueError(
            f"film.phase_noise_full_hz ({eff_full}) must be strictly greater than start_hz ({eff_start})"
        )

    if phase_noise_smooth is not None:
        if isinstance(phase_noise_smooth, bool) or not isinstance(phase_noise_smooth, int) or phase_noise_smooth < 0:
            raise ValueError(f"film.phase_noise_smooth must be a non-negative integer, got {phase_noise_smooth!r}")
        out["film.phase_noise_smooth"] = int(phase_noise_smooth)

    return out


def _read_trunk_gguf_info(trunk_gguf: Path | str) -> dict[str, Any]:
    keys, _tensors = read_gguf(trunk_gguf)
    if keys.get("general.architecture") != "chibi-tts":
        raise ValueError(f"{trunk_gguf} is not a chibi-tts trunk GGUF (architecture={keys.get('general.architecture')!r})")
    hop = int(keys["chibi-tts.hop"])
    synth_hop = int(keys["chibi-tts.synth_hop"])
    noise_hop = int(keys["chibi-tts.noise_hop"])
    harmonic_out_dim = int(keys["chibi-tts.cep_causal"]) + int(keys["chibi-tts.cep_anti"]) + hop // synth_hop
    noise_out_dim = int(keys["chibi-tts.noise_cep"]) + hop // noise_hop
    return {
        "keys": keys,
        "channels": int(keys["chibi-tts.channels"]),
        "predictor_channels": int(keys["chibi-tts.predictor_channels"]),
        "encoder_layers": int(keys["chibi-tts.encoder_layers"]),
        "prosody_layers": int(keys["chibi-tts.prosody_layers"]),
        "acoustic_layers": int(keys["chibi-tts.acoustic_layers"]),
        "harmonic_out_dim": harmonic_out_dim,
        "noise_out_dim": noise_out_dim,
        "voices": list(keys["chibi-tts.voices"]),
        "checkpoint_sha256": keys.get("chibi.checkpoint.sha256"),
    }


def _discover_meta_path(safetensors_path: Path) -> Path | None:
    name = safetensors_path.name
    candidates: list[Path] = []
    if name.endswith("_film_fp16.safetensors"):
        candidates.append(safetensors_path.with_name(name[: -len("_film_fp16.safetensors")] + "_film_meta.json"))
    if name.endswith(".safetensors"):
        candidates.append(safetensors_path.with_name(name[: -len(".safetensors")] + "_meta.json"))
        candidates.append(safetensors_path.with_suffix(".json"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def dequantize_tensor(shape: list[int] | tuple[int, ...], kind: str, raw: bytes) -> np.ndarray:
    """Decode a GGUF tensor payload (`f32`, `f16`, or `q8`) back into a float32 ndarray."""
    shape_tuple = tuple(int(d) for d in shape)
    n = int(math.prod(shape_tuple))
    if kind == "f32":
        return np.frombuffer(raw, dtype="<f4", count=n).reshape(shape_tuple).copy()
    if kind == "f16":
        return np.frombuffer(raw, dtype="<f2", count=n).astype(np.float32).reshape(shape_tuple)
    if kind == "q8":
        if n % BLOCK != 0:
            raise ValueError(f"q8 tensor numel {n} not divisible by {BLOCK}")
        block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", BLOCK)])
        blocks = np.frombuffer(raw, dtype=block_dtype, count=n // BLOCK)
        values = blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)
        return values.reshape(shape_tuple)
    raise ValueError(f"unsupported film tensor kind {kind!r}")


def read_film_gguf(path: Path | str) -> dict[str, Any]:
    """Read and strictly validate a `.film.gguf` v1 file against `FILM_GGUF_SPEC.md`."""
    keys, tensors = read_gguf(path)

    arch = keys.get("general.architecture")
    if arch != FILM_ARCH:
        raise ValueError(f"{path}: expected general.architecture={FILM_ARCH!r}, got {arch!r}")
    if keys.get("general.type") != FILM_TYPE:
        raise ValueError(f"{path}: expected general.type={FILM_TYPE!r}, got {keys.get('general.type')!r}")
    name = _require_non_empty_str("general.name", keys.get("general.name"))
    if keys.get("general.version") != str(FILM_VERSION):
        raise ValueError(f"{path}: expected general.version={str(FILM_VERSION)!r}, got {keys.get('general.version')!r}")
    license_str = _require_non_empty_str("general.license", keys.get("general.license"))

    film_ver = keys.get("film.version")
    if isinstance(film_ver, bool) or film_ver != FILM_VERSION:
        raise ValueError(f"{path}: expected film.version={FILM_VERSION}, got {film_ver!r}")
    weights = keys.get("film.weights")
    if weights not in QUANT_MODES:
        raise ValueError(f"{path}: invalid film.weights {weights!r}; expected one of {QUANT_MODES}")
    expected_ft = QUANT_TO_FILE_TYPE[weights]
    got_ft = keys.get("general.file_type")
    if isinstance(got_ft, bool) or got_ft != expected_ft:
        raise ValueError(f"{path}: general.file_type={got_ft!r} does not match {weights} ({expected_ft})")
    voice_name = _require_non_empty_str("film.voice_name", keys.get("film.voice_name"))

    config = FiLMV1Config(
        channels=keys.get("film.channels"),
        predictor_channels=keys.get("film.predictor_channels"),
        encoder_layers=keys.get("film.encoder_layers"),
        prosody_layers=keys.get("film.prosody_layers"),
        acoustic_layers=keys.get("film.acoustic_layers"),
        harmonic_out_dim=keys.get("film.harmonic_out_dim"),
        noise_out_dim=keys.get("film.noise_out_dim"),
        encoder_rank=keys.get("film.encoder_rank"),
        prosody_rank=keys.get("film.prosody_rank"),
        acoustic_rank=keys.get("film.acoustic_rank"),
        vocoder_rank=keys.get("film.vocoder_rank"),
    )
    if "film.base_voice_index" not in keys:
        raise ValueError(f"{path}: missing required key film.base_voice_index")
    base_voice_index = _validate_base_voice_index(keys["film.base_voice_index"])

    optional: dict[str, Any] = {}
    for str_key in ("film.base_trunk_sha256", "film.pytorch_trunk_sha256"):
        if str_key in keys:
            optional[str_key] = _require_non_empty_str(str_key, keys[str_key])
    pn_validated = _validate_optional_phase_noise(
        keys.get("film.phase_noise"),
        keys.get("film.phase_noise_start_hz"),
        keys.get("film.phase_noise_full_hz"),
        keys.get("film.phase_noise_smooth"),
    )
    optional.update(pn_validated)

    specs = expected_tensor_specs(config)
    expected_names = {n for n, _, _ in specs}
    actual_names = set(tensors.keys())
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    if missing or extra:
        raise ValueError(f"{path}: tensor manifest mismatch; missing={missing}, extra={extra}")

    for tname, tshape, is_2d in specs:
        got_shape, got_kind, _raw = tensors[tname]
        if list(tshape) != list(got_shape):
            raise ValueError(f"{path}: tensor {tname} expected shape {list(tshape)}, got {got_shape}")
        if is_2d:
            if got_kind not in ("q8", "f16", "f32"):
                raise ValueError(f"{path}: 2D tensor {tname} has invalid dtype {got_kind!r}")
            if got_kind == "q8" and int(math.prod(tshape)) % BLOCK != 0:
                raise ValueError(f"{path}: 2D tensor {tname} is q8 but numel {math.prod(tshape)} % {BLOCK} != 0")
        else:
            if got_kind not in ("f32", "f16"):
                raise ValueError(f"{path}: 1D tensor {tname} has invalid dtype {got_kind!r} (expected f32 or f16)")

    return {
        "keys": keys,
        "tensors": tensors,
        "config": config,
        "name": name,
        "license": license_str,
        "voice_name": voice_name,
        "weights": weights,
        "base_voice_index": base_voice_index,
        "optional": optional,
    }


def _write_and_verify_film_gguf(
    *,
    state: dict[str, np.ndarray],
    config: FiLMV1Config,
    out_path: Path | str,
    voice_name: str,
    license_str: str,
    name: str | None = None,
    base_voice_index: int | None = -1,
    quant: str = "q8_0",
    film_1d_dtype: str = "f32",
    trunk_gguf: Path | str | None = None,
    base_trunk_sha256: str | None = None,
    pytorch_trunk_sha256: str | None = None,
    phase_noise: float | None = None,
    phase_noise_start_hz: float | None = None,
    phase_noise_full_hz: float | None = None,
    phase_noise_smooth: int | None = None,
) -> dict[str, Any]:
    if quant not in QUANT_MODES:
        raise ValueError(f"quant must be one of {QUANT_MODES}, got {quant!r}")
    if film_1d_dtype not in FILM_1D_DTYPES:
        raise ValueError(f"film_1d_dtype must be one of {FILM_1D_DTYPES}, got {film_1d_dtype!r}")

    voice_name = _require_non_empty_str("voice_name", voice_name)
    license_str = _require_non_empty_str("license", license_str)
    adapter_name = _require_non_empty_str("name", name if name is not None else f"mili-tts-film-v1-{voice_name}")
    bvi = _validate_base_voice_index(base_voice_index)

    trunk_info = _read_trunk_gguf_info(trunk_gguf) if trunk_gguf is not None else None
    if trunk_info is not None:
        mismatches = []
        for field in (
            "channels",
            "predictor_channels",
            "encoder_layers",
            "prosody_layers",
            "acoustic_layers",
            "harmonic_out_dim",
            "noise_out_dim",
        ):
            if getattr(config, field) != trunk_info[field]:
                mismatches.append(f"{field}: adapter={getattr(config, field)} vs trunk={trunk_info[field]}")
        if mismatches:
            raise ValueError(f"adapter config does not match trunk {trunk_gguf}: {'; '.join(mismatches)}")
        if bvi >= len(trunk_info["voices"]):
            raise ValueError(
                f"base_voice_index={bvi} out of range for trunk {trunk_gguf} ({len(trunk_info['voices'])} voices)"
            )
        trunk_sha = trunk_info["checkpoint_sha256"]
        if base_trunk_sha256 is not None and trunk_sha and base_trunk_sha256.strip() != trunk_sha:
            raise ValueError(
                f"base_trunk_sha256 ({base_trunk_sha256!r}) does not match trunk GGUF chibi.checkpoint.sha256 ({trunk_sha!r})"
            )
        if base_trunk_sha256 is None and trunk_sha:
            base_trunk_sha256 = trunk_sha

    optional_pn = _validate_optional_phase_noise(
        phase_noise,
        phase_noise_start_hz,
        phase_noise_full_hz,
        phase_noise_smooth,
        trunk_keys=trunk_info["keys"] if trunk_info is not None else None,
    )

    specs = expected_tensor_specs(config)
    expected_names = {n for n, _, _ in specs}
    actual_names = set(state.keys())
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    if missing or extra:
        raise ValueError(f"state dict keys do not match FiLMV1Config; missing={missing}, extra={extra}")

    w = _FilmWriter()
    w.key("general.architecture", "str", FILM_ARCH)
    w.key("general.type", "str", FILM_TYPE)
    w.key("general.name", "str", adapter_name)
    w.key("general.version", "str", str(FILM_VERSION))
    w.key("general.license", "str", license_str)
    w.key("general.file_type", "u32", QUANT_TO_FILE_TYPE[quant])
    w.key("film.version", "u32", FILM_VERSION)
    w.key("film.weights", "str", quant)
    w.key("film.voice_name", "str", voice_name)
    w.key("film.channels", "u32", config.channels)
    w.key("film.predictor_channels", "u32", config.predictor_channels)
    w.key("film.encoder_layers", "u32", config.encoder_layers)
    w.key("film.prosody_layers", "u32", config.prosody_layers)
    w.key("film.acoustic_layers", "u32", config.acoustic_layers)
    w.key("film.harmonic_out_dim", "u32", config.harmonic_out_dim)
    w.key("film.noise_out_dim", "u32", config.noise_out_dim)
    w.key("film.encoder_rank", "u32", config.encoder_rank)
    w.key("film.prosody_rank", "u32", config.prosody_rank)
    w.key("film.acoustic_rank", "u32", config.acoustic_rank)
    w.key("film.vocoder_rank", "u32", config.vocoder_rank)
    w.key("film.base_voice_index", "i32", bvi)

    if base_trunk_sha256 is not None and str(base_trunk_sha256).strip():
        w.key("film.base_trunk_sha256", "str", str(base_trunk_sha256).strip())
    if pytorch_trunk_sha256 is not None and str(pytorch_trunk_sha256).strip():
        w.key("film.pytorch_trunk_sha256", "str", str(pytorch_trunk_sha256).strip())
    if "film.phase_noise" in optional_pn:
        w.key("film.phase_noise", "f32", float(optional_pn["film.phase_noise"]))
    if "film.phase_noise_start_hz" in optional_pn:
        w.key("film.phase_noise_start_hz", "f32", float(optional_pn["film.phase_noise_start_hz"]))
    if "film.phase_noise_full_hz" in optional_pn:
        w.key("film.phase_noise_full_hz", "f32", float(optional_pn["film.phase_noise_full_hz"]))
    if "film.phase_noise_smooth" in optional_pn:
        w.key("film.phase_noise_smooth", "u32", int(optional_pn["film.phase_noise_smooth"]))

    planned_kinds: dict[str, str] = {}
    dtype_counts = {"q8": 0, "f16": 0, "f32": 0}
    fallback_f16: list[str] = []

    for tname, tshape, is_2d in specs:
        arr = np.asarray(state[tname], dtype=np.float32)
        if tuple(arr.shape) != tshape:
            raise ValueError(f"tensor {tname}: expected shape {tshape}, got {tuple(arr.shape)}")
        kind = _select_tensor_kind(tname, tshape, is_2d, quant, film_1d_dtype)
        if is_2d and quant == "q8_0" and kind == "f16":
            fallback_f16.append(tname)
        w.tensor(tname, arr, kind)
        planned_kinds[tname] = kind
        dtype_counts[kind] += 1

    out = Path(out_path)
    w.write(out)

    verified = read_film_gguf(out)
    rkeys = verified["keys"]
    rtensors = verified["tensors"]
    assert rkeys["general.alignment"] == ALIGNMENT
    assert rkeys["general.architecture"] == FILM_ARCH
    assert rkeys["general.type"] == FILM_TYPE
    assert rkeys["general.name"] == adapter_name
    assert rkeys["general.version"] == str(FILM_VERSION)
    assert rkeys["general.license"] == license_str
    assert rkeys["general.file_type"] == QUANT_TO_FILE_TYPE[quant]
    assert rkeys["film.version"] == FILM_VERSION
    assert rkeys["film.weights"] == quant
    assert rkeys["film.voice_name"] == voice_name
    assert verified["config"] == config
    assert verified["base_voice_index"] == bvi
    if base_trunk_sha256 is not None and str(base_trunk_sha256).strip():
        assert rkeys["film.base_trunk_sha256"] == str(base_trunk_sha256).strip()
    if pytorch_trunk_sha256 is not None and str(pytorch_trunk_sha256).strip():
        assert rkeys["film.pytorch_trunk_sha256"] == str(pytorch_trunk_sha256).strip()
    for opt_k, opt_v in optional_pn.items():
        if isinstance(opt_v, float):
            assert np.isclose(rkeys[opt_k], opt_v, atol=1e-6)
        else:
            assert rkeys[opt_k] == opt_v

    assert len(rtensors) == len(specs)
    for tname, tshape, _is_2d in specs:
        got_shape, got_kind, _raw = rtensors[tname]
        assert got_shape == list(tshape)
        assert got_kind == planned_kinds[tname]

    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "tensors": len(rtensors),
        "q8_tensors": dtype_counts["q8"],
        "f16_tensors": dtype_counts["f16"],
        "f32_tensors": dtype_counts["f32"],
        "q8_fallback_f16": fallback_f16,
        "weights": quant,
        "film_1d_dtype": film_1d_dtype,
        "name": adapter_name,
        "voice_name": voice_name,
        "license": license_str,
        "base_voice_index": bvi,
        "base_trunk_sha256": rkeys.get("film.base_trunk_sha256"),
        "pytorch_trunk_sha256": rkeys.get("film.pytorch_trunk_sha256"),
        "config": config.to_dict(),
    }


def load_film_adapter_from_gguf(
    path: Path | str,
    device: str = "cpu",
) -> tuple[FiLMVoiceAdapterV1, int | None, dict[str, Any]]:
    """Load a verified `.film.gguf` v1 file into a `FiLMVoiceAdapterV1` ready for PyTorch inference."""
    import torch

    parsed = read_film_gguf(path)
    adapter = FiLMVoiceAdapterV1(parsed["config"])
    state = {
        name: torch.from_numpy(dequantize_tensor(shape, kind, raw).copy())
        for name, (shape, kind, raw) in parsed["tensors"].items()
    }
    adapter.load_state_dict(state, strict=True)
    bvi = parsed["base_voice_index"]
    return adapter.to(device).eval(), (None if bvi < 0 else int(bvi)), parsed


def _load_pt_film_checkpoint(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("adapter"), dict):
        raise ValueError(f"{path} is not a FiLM adapter .pt checkpoint (missing 'adapter' state dict)")
    state = {k: v.detach().float().cpu().numpy() for k, v in ckpt["adapter"].items()}
    meta = {
        k: ckpt[k]
        for k in ("adapter_config", "voice", "base_voice_index", "frozen_trunk_sha256", "pytorch_trunk_sha256")
        if k in ckpt
    }
    return state, meta


def export_film_gguf(
    safetensors_path: Path | str,
    out_path: Path | str,
    *,
    license_str: str,
    meta_path: Path | str | None = None,
    config: FiLMV1Config | None = None,
    voice_name: str | None = None,
    name: str | None = None,
    base_voice_index: int | None = None,
    quant: str = "q8_0",
    film_1d_dtype: str = "f32",
    trunk_gguf: Path | str | None = None,
    base_trunk_sha256: str | None = None,
    pytorch_trunk_sha256: str | None = None,
    phase_noise: float | None = None,
    phase_noise_start_hz: float | None = None,
    phase_noise_full_hz: float | None = None,
    phase_noise_smooth: int | None = None,
) -> dict[str, Any]:
    """Export a trained `*_film_fp16.safetensors` (or `best_film.pt` / `last_film.pt`) to `.film.gguf`."""
    st_path = Path(safetensors_path)
    if not st_path.is_file():
        raise FileNotFoundError(f"adapter checkpoint file not found: {st_path}")

    meta: dict[str, Any] = {}
    resolved_meta: Path | None = None
    if st_path.suffix == ".pt":
        state, meta = _load_pt_film_checkpoint(st_path)
        if meta_path is not None:
            resolved_meta = Path(meta_path)
            if not resolved_meta.is_file():
                raise FileNotFoundError(f"meta json not found: {resolved_meta}")
            meta = {**meta, **json.loads(resolved_meta.read_text(encoding="utf-8"))}
    else:
        if meta_path is not None:
            resolved_meta = Path(meta_path)
            if not resolved_meta.is_file():
                raise FileNotFoundError(f"meta json not found: {resolved_meta}")
        else:
            resolved_meta = _discover_meta_path(st_path)
        if resolved_meta is not None:
            meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
        state = load_file(str(st_path))

    if config is None:
        if "adapter_config" in meta:
            config = FiLMV1Config.from_dict(meta["adapter_config"])
        else:
            raise ValueError(
                f"no adapter_config found (meta={resolved_meta}); pass --meta or an explicit FiLMV1Config"
            )

    if voice_name is None:
        voice_name = meta.get("voice")
    if voice_name is None:
        raise ValueError("voice_name is required when not present in meta json")

    if base_voice_index is None:
        meta_bvi = meta.get("base_voice_index")
        base_voice_index = -1 if meta_bvi is None else meta_bvi

    if pytorch_trunk_sha256 is None:
        pytorch_trunk_sha256 = meta.get("frozen_trunk_sha256") or meta.get("pytorch_trunk_sha256")

    return _write_and_verify_film_gguf(
        state=state,
        config=config,
        out_path=out_path,
        voice_name=voice_name,
        license_str=license_str,
        name=name,
        base_voice_index=base_voice_index,
        quant=quant,
        film_1d_dtype=film_1d_dtype,
        trunk_gguf=trunk_gguf,
        base_trunk_sha256=base_trunk_sha256,
        pytorch_trunk_sha256=pytorch_trunk_sha256,
        phase_noise=phase_noise,
        phase_noise_start_hz=phase_noise_start_hz,
        phase_noise_full_hz=phase_noise_full_hz,
        phase_noise_smooth=phase_noise_smooth,
    )


def export_zero_init_film_gguf(
    out_path: Path | str,
    *,
    license_str: str,
    voice_name: str = "identity",
    name: str | None = None,
    config: FiLMV1Config | None = None,
    trunk_gguf: Path | str | None = None,
    base_voice_index: int | None = 0,
    quant: str = "q8_0",
    film_1d_dtype: str = "f32",
    encoder_rank: int = 16,
    prosody_rank: int = 24,
    acoustic_rank: int = 24,
    vocoder_rank: int = 24,
    base_trunk_sha256: str | None = None,
    pytorch_trunk_sha256: str | None = None,
    phase_noise: float | None = None,
    phase_noise_start_hz: float | None = None,
    phase_noise_full_hz: float | None = None,
    phase_noise_smooth: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Export a deterministic zero-init (exact identity) `FiLMVoiceAdapterV1` directly to `.film.gguf`."""
    import torch

    if config is None:
        if trunk_gguf is not None:
            tinfo = _read_trunk_gguf_info(trunk_gguf)
            config = FiLMV1Config(
                channels=tinfo["channels"],
                predictor_channels=tinfo["predictor_channels"],
                encoder_layers=tinfo["encoder_layers"],
                prosody_layers=tinfo["prosody_layers"],
                acoustic_layers=tinfo["acoustic_layers"],
                harmonic_out_dim=tinfo["harmonic_out_dim"],
                noise_out_dim=tinfo["noise_out_dim"],
                encoder_rank=encoder_rank,
                prosody_rank=prosody_rank,
                acoustic_rank=acoustic_rank,
                vocoder_rank=vocoder_rank,
            )
        else:
            config = FiLMV1Config(
                encoder_rank=encoder_rank,
                prosody_rank=prosody_rank,
                acoustic_rank=acoustic_rank,
                vocoder_rank=vocoder_rank,
            )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = FiLMVoiceAdapterV1(config)
    state = {k: v.detach().float().cpu().numpy() for k, v in adapter.state_dict().items()}
    return _write_and_verify_film_gguf(
        state=state,
        config=config,
        out_path=out_path,
        voice_name=voice_name,
        license_str=license_str,
        name=name,
        base_voice_index=base_voice_index,
        quant=quant,
        film_1d_dtype=film_1d_dtype,
        trunk_gguf=trunk_gguf,
        base_trunk_sha256=base_trunk_sha256,
        pytorch_trunk_sha256=pytorch_trunk_sha256,
        phase_noise=phase_noise,
        phase_noise_start_hz=phase_noise_start_hz,
        phase_noise_full_hz=phase_noise_full_hz,
        phase_noise_smooth=phase_noise_smooth,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh export-film-gguf")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--safetensors", type=Path, help="trained *_film_fp16.safetensors path")
    src.add_argument("--checkpoint", type=Path, help="trained best_film.pt or last_film.pt checkpoint path")
    src.add_argument("--zero-init", action="store_true", help="export a zero-initialized identity adapter")
    parser.add_argument("--out", type=Path, required=True, help="output .film.gguf path")
    parser.add_argument("--meta", type=Path, default=None, help="optional *_film_meta.json path (auto-discovered if omitted)")
    parser.add_argument("--trunk-gguf", type=Path, default=None, help="optional base trunk .gguf for shape check and sha256")
    parser.add_argument("--trunk-sha256", default=None, help="optional explicit film.base_trunk_sha256")
    parser.add_argument("--pytorch-trunk-sha256", default=None, help="optional informational film.pytorch_trunk_sha256")
    parser.add_argument("--license", required=True, help="required non-empty SPDX/corpus license string")
    parser.add_argument("--voice-name", default=None, help="adapter voice name (defaults to meta['voice'] or 'identity')")
    parser.add_argument("--name", default=None, help="optional general.name override")
    parser.add_argument(
        "--base-voice-index",
        type=int,
        default=None,
        help="base trunk voice index (-1 for mean over all trunk voices; defaults to meta or 0 for --zero-init)",
    )
    parser.add_argument("--quant", choices=QUANT_MODES, default="q8_0")
    parser.add_argument("--film-1d-dtype", choices=FILM_1D_DTYPES, default="f32")
    parser.add_argument("--phase-noise", type=float, default=None)
    parser.add_argument("--phase-noise-start-hz", type=float, default=None)
    parser.add_argument("--phase-noise-full-hz", type=float, default=None)
    parser.add_argument("--phase-noise-smooth", type=int, default=None)

    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--predictor-channels", type=int, default=None)
    parser.add_argument("--encoder-layers", type=int, default=None)
    parser.add_argument("--prosody-layers", type=int, default=None)
    parser.add_argument("--acoustic-layers", type=int, default=None)
    parser.add_argument("--harmonic-out-dim", type=int, default=None)
    parser.add_argument("--noise-out-dim", type=int, default=None)
    parser.add_argument("--encoder-rank", type=int, default=16)
    parser.add_argument("--prosody-rank", type=int, default=24)
    parser.add_argument("--acoustic-rank", type=int, default=24)
    parser.add_argument("--vocoder-rank", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    explicit_dim_flags = {
        "channels": args.channels,
        "predictor_channels": args.predictor_channels,
        "encoder_layers": args.encoder_layers,
        "prosody_layers": args.prosody_layers,
        "acoustic_layers": args.acoustic_layers,
        "harmonic_out_dim": args.harmonic_out_dim,
        "noise_out_dim": args.noise_out_dim,
    }
    explicit_config: FiLMV1Config | None = None
    if any(v is not None for v in explicit_dim_flags.values()):
        base_dims = FiLMV1Config().to_dict()
        if args.trunk_gguf is not None:
            tinfo = _read_trunk_gguf_info(args.trunk_gguf)
            for k in explicit_dim_flags:
                base_dims[k] = tinfo[k]
        for k, v in explicit_dim_flags.items():
            if v is not None:
                base_dims[k] = v
        base_dims["encoder_rank"] = args.encoder_rank
        base_dims["prosody_rank"] = args.prosody_rank
        base_dims["acoustic_rank"] = args.acoustic_rank
        base_dims["vocoder_rank"] = args.vocoder_rank
        explicit_config = FiLMV1Config(**base_dims)

    if args.zero_init:
        info = export_zero_init_film_gguf(
            args.out,
            license_str=args.license,
            voice_name=args.voice_name or "identity",
            name=args.name,
            config=explicit_config,
            trunk_gguf=args.trunk_gguf,
            base_voice_index=0 if args.base_voice_index is None else args.base_voice_index,
            quant=args.quant,
            film_1d_dtype=args.film_1d_dtype,
            encoder_rank=args.encoder_rank,
            prosody_rank=args.prosody_rank,
            acoustic_rank=args.acoustic_rank,
            vocoder_rank=args.vocoder_rank,
            base_trunk_sha256=args.trunk_sha256,
            pytorch_trunk_sha256=args.pytorch_trunk_sha256,
            phase_noise=args.phase_noise,
            phase_noise_start_hz=args.phase_noise_start_hz,
            phase_noise_full_hz=args.phase_noise_full_hz,
            phase_noise_smooth=args.phase_noise_smooth,
            seed=args.seed,
        )
    else:
        info = export_film_gguf(
            args.safetensors or args.checkpoint,
            args.out,
            license_str=args.license,
            meta_path=args.meta,
            config=explicit_config,
            voice_name=args.voice_name,
            name=args.name,
            base_voice_index=args.base_voice_index,
            quant=args.quant,
            film_1d_dtype=args.film_1d_dtype,
            trunk_gguf=args.trunk_gguf,
            base_trunk_sha256=args.trunk_sha256,
            pytorch_trunk_sha256=args.pytorch_trunk_sha256,
            phase_noise=args.phase_noise,
            phase_noise_start_hz=args.phase_noise_start_hz,
            phase_noise_full_hz=args.phase_noise_full_hz,
            phase_noise_smooth=args.phase_noise_smooth,
        )
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
