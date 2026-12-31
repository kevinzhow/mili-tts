"""Self-contained layout-2 GGUF exporter & reader (f32, f16, q8, q4) with single or multi-voice slicing."""
import argparse
from collections.abc import Sequence
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from safetensors.numpy import load_file

from . import config as checkpoint

ARCH = "chibi-tts"
ALIGNMENT = 32
LAYOUT = 2
BLOCK = 32

KINDS = {"f32": 0, "f16": 1, "q4": 3, "q8": 8}
NAMES = {v: k for k, v in KINDS.items()}
SCALARS = {
    "u8": (0, "<B"),
    "i8": (1, "<b"),
    "u16": (2, "<H"),
    "i16": (3, "<h"),
    "u32": (4, "<I"),
    "i32": (5, "<i"),
    "f32": (6, "<f"),
    "bool": (7, "<?"),
    "u64": (10, "<Q"),
    "i64": (11, "<q"),
    "f64": (12, "<d"),
}
STRING, ARRAY = 8, 9
FILE_TYPES = {"f32": 0, "f16": 1, "q4": 3, "q8": 7}

Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", BLOCK)])
Q4_1_BLOCK = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", BLOCK // 2)])

KEYS = {
    "sample_rate": "u32",
    "hop": "u32",
    "f0_min": "f32",
    "f0_max": "f32",
    "pitch_reference_hz": "f32",
    "channels": "u32",
    "heads": "u32",
    "feedforward": "u32",
    "kernel": "u32",
    "encoder_layers": "u32",
    "prosody_layers": "u32",
    "acoustic_layers": "u32",
    "predictor_channels": "u32",
    "synth_fft": "u32",
    "synth_hop": "u32",
    "noise_fft": "u32",
    "noise_hop": "u32",
    "cep_causal": "u32",
    "cep_anti": "u32",
    "noise_cep": "u32",
    "harmonic_limit": "f32",
    "voices": "[str]",
    "phase_noise": "[f32]",
    "phase_noise_start": "f32",
    "phase_noise_full": "f32",
    "phase_noise_smooth": "u32",
    "max_tokens": "u32",
    "max_frames": "u32",
}
OPTIONAL_KEYS = {
    "phase_noise_profile_hz": "[f32]",
    "phase_noise_profile_val": "[f32]",
    "ola_gain_profile_hz": "[f32]",
    "ola_gain_profile_db": "[f32]",
}
INPUT_KEYS = {"layout": "str", "devoice": "str", "symbols": "[str]", "pitch_values": "u32"}
OPTIONAL_INPUT_KEYS = {"not_phones": "[str]", "vowels": "[str]"}
IGNORED_INPUT_META_KEYS = {"lang_spans", "pitch_spans", "unvoiced_obstruent_ids"}
SUPPORTED_INPUT_LAYOUTS = ("zh-l1-1", "en-l1-1", "zh-en-l1-1", "zh-en-ja-l1-1")
TRAINING_ONLY = {
    "n_fft",
    "n_mels",
    "edge_lead",
    "edge_trail",
    "edge_threshold_db",
    "dropout",
    "mel_mean",
    "mel_scale",
    "energy_mean",
    "energy_scale",
}
MATRICES = (".attention.qkv.weight", ".attention.out.weight", ".expand.weight", ".project.weight")
CONVOLUTIONS = ("duration.conv1.weight", "duration.conv2.weight")


def q8_0(array):
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    out = np.zeros(len(blocks), Q8_0_BLOCK)
    out["d"] = np.abs(blocks).max(1) / 127
    step = out["d"].astype(np.float32)[:, None]
    out["qs"] = np.where(step > 0, np.round(blocks / np.where(step > 0, step, 1)), 0).clip(-127, 127)
    return out


def q4_1(array):
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    low, high = blocks.min(1), blocks.max(1)
    middle, half = (high + low) / 2, (high - low) / 2
    best_error, best = None, None
    for keep in np.linspace(1.0, 0.5, 11):
        minimum = (middle - half * keep).astype(np.float16)
        step = (2 * half * keep / 15).astype(np.float16)
        wide_min, wide_step = minimum.astype(np.float32)[:, None], step.astype(np.float32)[:, None]
        values = np.clip(np.round((blocks - wide_min) / np.where(wide_step > 0, wide_step, 1)), 0, 15).astype(np.uint8)
        error = ((wide_min + values * wide_step - blocks) ** 2).sum(1)
        if best is None:
            best_error, best = error, (minimum, step, values)
            continue
        better = error < best_error
        best_error = np.where(better, error, best_error)
        best = (
            np.where(better, minimum, best[0]),
            np.where(better, step, best[1]),
            np.where(better[:, None], values, best[2]),
        )
    minimum, step, values = best
    out = np.zeros(len(blocks), Q4_1_BLOCK)
    out["d"], out["m"] = step, minimum
    out["qs"] = values[:, :16] | (values[:, 16:] << 4)
    return out


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(kind: str, value) -> bytes:
    if kind == "str":
        return struct.pack("<I", STRING) + _string(value)
    if kind.startswith("["):
        inner = kind[1:-1]
        if inner == "str":
            body = b"".join(_string(v) for v in value)
            code = STRING
        else:
            code, fmt = SCALARS[inner]
            body = b"".join(struct.pack(fmt, v) for v in value)
        return struct.pack("<I", ARRAY) + struct.pack("<IQ", code, len(value)) + body
    code, fmt = SCALARS[kind]
    return struct.pack("<I", code) + struct.pack(fmt, value)


class Writer:
    def __init__(self):
        self.keys, self.tensors = {}, {}

    def key(self, name: str, kind: str, value):
        if name in self.keys:
            raise ValueError(f"key {name} given twice")
        if kind.startswith("[") and not len(value):
            raise ValueError(f"key {name} is an empty array")
        self.keys[name] = (kind, value)

    def tensor(self, name: str, array, kind: str = "f32"):
        if name in self.tensors:
            raise ValueError(f"tensor {name} given twice")
        array = np.ascontiguousarray(np.asarray(array, np.float32))
        if kind == "f32":
            raw = array.astype("<f4").tobytes()
        elif kind == "f16":
            raw = array.astype("<f2").tobytes()
        else:
            if array.shape[-1] % BLOCK:
                raise ValueError(f"{name}: last dim {array.shape[-1]} not divisible by {BLOCK}")
            raw = (q8_0 if kind == "q8" else q4_1)(array).tobytes()
        self.tensors[name] = (list(array.shape), kind, raw)

    def write(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.keys) + 1)
        head += _string("general.alignment") + _value("u32", ALIGNMENT)
        for name, (kind, value) in self.keys.items():
            head += _string(name) + _value(kind, value)
        offset, infos, blobs = 0, b"", []
        for name, (shape, kind, raw) in self.tensors.items():
            infos += _string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
            infos += struct.pack("<IQ", KINDS[kind], offset)
            pad = (-len(raw)) % ALIGNMENT
            blobs.append(raw + b"\0" * pad)
            offset += len(raw) + pad
        head += infos
        head += b"\0" * ((-len(head)) % ALIGNMENT)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(head + b"".join(blobs))
        tmp.replace(path)


def read_gguf(path: Path | str):
    data = Path(path).read_bytes()
    at = 0

    def take(fmt):
        nonlocal at
        (v,) = struct.unpack_from(fmt, data, at)
        at += struct.calcsize(fmt)
        return v

    def string():
        nonlocal at
        n = take("<Q")
        s = data[at : at + n].decode("utf-8")
        at += n
        return s

    formats = {code: fmt for code, fmt in SCALARS.values()}

    def value(code):
        if code == STRING:
            return string()
        if code == ARRAY:
            inner, n = take("<I"), take("<Q")
            return [value(inner) for _ in range(n)]
        return take(formats[code])

    if data[:4] != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    at = 4
    _version, count, nkeys = take("<I"), take("<Q"), take("<Q")
    keys = {}
    for _ in range(nkeys):
        name = string()
        keys[name] = value(take("<I"))
    infos = []
    for _ in range(count):
        name = string()
        shape = [take("<Q") for _ in range(take("<I"))][::-1]
        infos.append((name, shape, NAMES[take("<I")], take("<Q")))
    start = at + (-at) % keys.get("general.alignment", ALIGNMENT)
    tensors = {}
    for name, shape, kind, offset in infos:
        n = int(np.prod(shape))
        size = {"f32": 4 * n, "f16": 2 * n, "q8": 34 * n // 32, "q4": 20 * n // 32}[kind]
        tensors[name] = (shape, kind, data[start + offset : start + offset + size])
    return keys, tensors


def quantized(name: str) -> bool:
    return name == "tokens.weight" or name in CONVOLUTIONS or name.endswith(MATRICES)


def stored(name: str, array: np.ndarray) -> np.ndarray:
    if name in CONVOLUTIONS:
        return array.transpose(0, 2, 1).reshape(array.shape[0], -1)
    if name.endswith("depthwise.weight"):
        return array[:, 0, :]
    return array


def _validate_string_list(name: str, value) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"input.{name} must be a non-empty list of non-empty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"input.{name} must contain unique strings")
    return value


def _read_checkpoint_for_export(folder: Path):
    path = folder / "config.json"
    full_card = json.loads(path.read_text(encoding="utf-8"))
    if full_card.get("format") != checkpoint.FORMAT or full_card.get("model") != checkpoint.MODEL:
        raise ValueError(f"{path} is not a {checkpoint.MODEL} checkpoint of format {checkpoint.FORMAT}")

    inp = full_card.get("input")
    if not isinstance(inp, dict):
        raise ValueError(f"{path} has invalid input section")
    has_optional = any(k in inp for k in OPTIONAL_INPUT_KEYS)
    if inp.get("layout") == "zh-l1-1" and not has_optional:
        cfg, card = checkpoint.read(folder)
        return cfg, card, full_card

    missing_input = set(INPUT_KEYS) - set(inp)
    unknown_input = set(inp) - set(INPUT_KEYS) - set(OPTIONAL_INPUT_KEYS) - IGNORED_INPUT_META_KEYS
    if missing_input or unknown_input:
        raise ValueError(
            f"{path} input keys missing {sorted(missing_input)}, unknown {sorted(unknown_input)}"
        )
    layout = inp["layout"]
    if layout not in SUPPORTED_INPUT_LAYOUTS:
        raise ValueError(f"{path} has unsupported input.layout {layout!r}; expected one of {SUPPORTED_INPUT_LAYOUTS}")
    if inp["devoice"] != "none":
        raise ValueError(f"{path} has unsupported input.devoice {inp['devoice']!r}; expected 'none'")
    if layout == "zh-l1-1" and not all(k in inp for k in OPTIONAL_INPUT_KEYS):
        raise ValueError(f"{path} compat-mode zh-l1-1 requires both input.not_phones and input.vowels")

    symbols = _validate_string_list("symbols", inp["symbols"])
    symbol_set = set(symbols)
    for required in ("<pad>", "<bos>", "<eos>"):
        if required not in symbol_set:
            raise ValueError(f"{path} input.symbols lacks required token {required!r}")
    pitch_values = inp["pitch_values"]
    if isinstance(pitch_values, bool) or not isinstance(pitch_values, int) or pitch_values < 1:
        raise ValueError(f"{path} input.pitch_values must be a positive integer, got {pitch_values!r}")

    not_phones: list[str] | None = None
    if "not_phones" in inp:
        not_phones = _validate_string_list("not_phones", inp["not_phones"])
        unknown_np = sorted(set(not_phones) - symbol_set)
        if unknown_np:
            raise ValueError(f"{path} input.not_phones contains unknown symbols: {unknown_np}")
        if "<unk>" in not_phones:
            raise ValueError(f"{path} input.not_phones must not include '<unk>'")
    if "vowels" in inp:
        vowels = _validate_string_list("vowels", inp["vowels"])
        unknown_v = sorted(set(vowels) - symbol_set)
        if unknown_v:
            raise ValueError(f"{path} input.vowels contains unknown symbols: {unknown_v}")
        if not_phones is not None:
            overlap = sorted(set(vowels) & set(not_phones))
            if overlap:
                raise ValueError(f"{path} input.vowels overlaps input.not_phones: {overlap}")

    checkpoint.check_identity(full_card)
    names = {f.name for f in fields(checkpoint.Config)}
    unknown = set(full_card) - names - {"format", "model", "step", "input", *checkpoint.IDENTITY}
    if unknown:
        raise ValueError(f"{path} has keys this version does not know: {sorted(unknown)}")
    cfg = checkpoint.Config.from_dict({key: value for key, value in full_card.items() if key in names})
    card = {key: value for key, value in full_card.items() if key not in names}
    return cfg, card, full_card


def convert_checkpoint(
    checkpoint_dir: Path | str,
    out_path: Path | str,
    weights: str = "q8",
    voice: str | None = None,
    voices: Sequence[str] | None = None,
    compat_zh_layout: bool = False,
) -> dict:
    """Convert a mili-tts checkpoint folder (zh-l1-1, en-l1-1, zh-en-l1-1, or zh-en-ja-l1-1) into a layout-2 GGUF file."""
    if voice is not None and voices is not None:
        raise ValueError("pass either voice or voices, not both")
    selected: list[str] | None
    if voice is not None:
        selected = [voice]
    elif voices is not None:
        selected = list(voices)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError(f"voices must be a non-empty list of unique names, got {selected!r}")
    else:
        selected = None

    folder = Path(checkpoint_dir)
    out = Path(out_path)
    cfg, _card, full_card = _read_checkpoint_for_export(folder)
    unsorted = set(cfg.to_dict()) - set(KEYS) - set(OPTIONAL_KEYS) - TRAINING_ONLY
    if unsorted:
        raise ValueError(f"config.json has unhandled keys: {sorted(unsorted)}")

    tensors = load_file(str(folder / "model.safetensors"))
    expected_tokens = (len(full_card["input"]["symbols"]), cfg.channels)
    expected_stress = (full_card["input"]["pitch_values"], cfg.channels)
    if tuple(tensors["tokens.weight"].shape) != expected_tokens:
        raise ValueError(
            f"tokens.weight shape {tuple(tensors['tokens.weight'].shape)} does not match {expected_tokens}"
        )
    if tuple(tensors["stress.weight"].shape) != expected_stress:
        raise ValueError(
            f"stress.weight shape {tuple(tensors['stress.weight'].shape)} does not match {expected_stress}"
        )
    sha = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()

    if compat_zh_layout and full_card["input"]["layout"] != "zh-l1-1":
        if not all(k in full_card["input"] for k in OPTIONAL_INPUT_KEYS):
            raise ValueError(
                "compat_zh_layout=True requires explicit input.not_phones and input.vowels in config.json"
            )
        full_card = dict(full_card)
        full_card["input"] = {**full_card["input"], "layout": "zh-l1-1"}

    if selected is not None:
        missing = [v for v in selected if v not in full_card["voices"]]
        if missing:
            raise ValueError(f"voices {missing!r} not in checkpoint voices {full_card['voices']}")
        indices = [full_card["voices"].index(v) for v in selected]
        full_card = dict(full_card)
        if len(selected) == 1:
            full_card["name"] = f"{full_card['name']}-{selected[0]}"
        elif len(selected) == 2:
            full_card["name"] = f"{full_card['name']}-duo"
        else:
            full_card["name"] = f"{full_card['name']}-{len(selected)}v"
        full_card["voices"] = list(selected)
        full_card["phase_noise"] = [full_card["phase_noise"][i] for i in indices]
        tensors = dict(tensors)
        for key in ("voices.weight", "frame_voices.weight"):
            tensors[key] = np.ascontiguousarray(tensors[key][indices])

    w = Writer()
    w.key("general.architecture", "str", ARCH)
    w.key("general.type", "str", "model")
    w.key("general.name", "str", full_card["name"])
    w.key("general.version", "str", full_card["version"])
    w.key("general.license", "str", full_card["license"])
    w.key("general.source.url", "str", full_card["source"]["repository"])
    w.key("general.file_type", "u32", FILE_TYPES[weights])
    w.key("chibi.layout", "u32", LAYOUT)
    w.key("chibi.weights", "str", weights)
    w.key("chibi.source.commit", "str", full_card["source"]["commit"])
    w.key("chibi.checkpoint.sha256", "str", sha)

    for key, kind in INPUT_KEYS.items():
        w.key(f"{ARCH}.input.{key}", kind, full_card["input"][key])
    for key, kind in OPTIONAL_INPUT_KEYS.items():
        if key in full_card["input"]:
            w.key(f"{ARCH}.input.{key}", kind, full_card["input"][key])
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, full_card[key])
    for key, kind in OPTIONAL_KEYS.items():
        vals = full_card.get(key)
        if vals:
            w.key(f"{ARCH}.{key}", kind, vals)

    q_count = 0
    f_count = 0
    for name, arr in tensors.items():
        kind = weights if quantized(name) else "f32"
        if kind == weights and weights != "f32":
            q_count += 1
        else:
            f_count += 1
        w.tensor(name, stored(name, arr), kind)

    w.write(out)

    # Read back immediately to verify GGUF integrity
    read_keys, read_tensors = read_gguf(out)
    expected_input = full_card["input"]
    assert read_keys["chibi.layout"] == LAYOUT
    assert read_keys["chibi-tts.input.layout"] == expected_input["layout"]
    assert read_keys["chibi-tts.input.devoice"] == expected_input["devoice"]
    assert read_keys["chibi-tts.input.pitch_values"] == expected_input["pitch_values"]
    assert read_keys["chibi-tts.input.symbols"] == expected_input["symbols"]
    assert len(read_keys["chibi-tts.input.symbols"]) == len(expected_input["symbols"])
    for key in OPTIONAL_INPUT_KEYS:
        gguf_key = f"{ARCH}.input.{key}"
        if key in expected_input:
            assert read_keys[gguf_key] == expected_input[key]
        else:
            assert gguf_key not in read_keys
    assert read_tensors["tokens.weight"][0] == [len(expected_input["symbols"]), cfg.channels]
    assert read_tensors["stress.weight"][0] == [expected_input["pitch_values"], cfg.channels]
    assert len(read_tensors) == len(tensors)
    assert read_keys["general.license"] == full_card["license"]
    assert read_keys["chibi-tts.voices"] == full_card["voices"]
    assert np.allclose(read_keys["chibi-tts.phase_noise"], full_card["phase_noise"], atol=1e-6)
    expected_v_shape = [len(full_card["voices"]), cfg.channels]
    assert read_tensors["voices.weight"][0] == expected_v_shape
    assert read_tensors["frame_voices.weight"][0] == expected_v_shape
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "tensors": len(read_tensors),
        "quantized_tensors": q_count,
        "f32_tensors": f_count,
        "weights": weights,
        "name": read_keys["general.name"],
        "license": read_keys["general.license"],
        "voices": read_keys["chibi-tts.voices"],
        "phase_noise": [float(x) for x in read_keys["chibi-tts.phase_noise"]],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh export-gguf")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", choices=("f32", "f16", "q8", "q4"), default="q8")
    parser.add_argument("--voice", default=None, help="optional single voice name to slice into standalone GGUF")
    parser.add_argument("--voices", default=None, help="optional comma-separated voice names to slice into bundled GGUF")
    parser.add_argument(
        "--compat-zh-layout",
        action="store_true",
        help="write chibi-tts.input.layout='zh-l1-1' with explicit not_phones and vowels for chibi-runtime compatibility",
    )
    args = parser.parse_args(argv)
    voice_list = [v.strip() for v in args.voices.split(",") if v.strip()] if args.voices else None
    info = convert_checkpoint(
        args.checkpoint,
        args.out,
        weights=args.weights,
        voice=args.voice,
        voices=voice_list,
        compat_zh_layout=args.compat_zh_layout,
    )
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
