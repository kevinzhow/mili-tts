from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch

from .model import MiliYomiZh, MiliYomiZhConfig

ARCH = "mili-yomi-zh"
LAYOUT = 1
ALIGNMENT = 32
BLOCK = 32

KINDS = {"f32": 0, "f16": 1, "q4": 3, "q8": 8}
FILE_TYPES = {"f32": 0, "f16": 1, "q4": 3, "q8": 7}
SCALARS = {
    "u32": (4, "<I"),
    "f32": (6, "<f"),
}
STRING, ARRAY = 8, 9

Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", BLOCK)])
Q4_1_BLOCK = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", BLOCK // 2)])


def q8_0(array: np.ndarray) -> np.ndarray:
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    out = np.zeros(len(blocks), Q8_0_BLOCK)
    out["d"] = np.abs(blocks).max(1) / 127.0
    step = out["d"].astype(np.float32)[:, None]
    out["qs"] = np.where(step > 0, np.round(blocks / np.where(step > 0, step, 1.0)), 0).clip(-127, 127)
    return out


def q4_1(array: np.ndarray) -> np.ndarray:
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    low, high = blocks.min(1), blocks.max(1)
    middle, half = (high + low) / 2.0, (high - low) / 2.0
    best_error, best = None, None
    for keep in np.linspace(1.0, 0.5, 11):
        minimum = (middle - half * keep).astype(np.float16)
        step = (2.0 * half * keep / 15.0).astype(np.float16)
        wide_min, wide_step = minimum.astype(np.float32)[:, None], step.astype(np.float32)[:, None]
        values = np.clip(
            np.round((blocks - wide_min) / np.where(wide_step > 0, wide_step, 1.0)),
            0,
            15,
        ).astype(np.uint8)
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


class GgufWriter:
    def __init__(self) -> None:
        self.keys: dict[str, tuple[str, object]] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, bytes]] = {}

    def key(self, name: str, kind: str, value) -> None:
        self.keys[name] = (kind, value)

    def tensor(self, name: str, array: np.ndarray, kind: str = "f32") -> None:
        arr = np.ascontiguousarray(np.asarray(array, np.float32))
        if kind == "f32":
            raw = arr.astype("<f4").tobytes()
        elif kind == "f16":
            raw = arr.astype("<f2").tobytes()
        elif kind == "q8":
            if arr.size % BLOCK != 0:
                raise ValueError(f"{name} size {arr.size} is not a multiple of {BLOCK}")
            raw = q8_0(arr).tobytes()
        elif kind == "q4":
            if arr.size % BLOCK != 0:
                raise ValueError(f"{name} size {arr.size} is not a multiple of {BLOCK}")
            raw = q4_1(arr).tobytes()
        else:
            raise ValueError(f"Unknown quantization kind: {kind!r}")
        self.tensors[name] = (arr.shape, KINDS[kind], raw)

    def write(self, path: Path | str) -> None:
        out_path = Path(path)
        header = bytearray()
        header += b"GGUF"
        header += struct.pack("<IQQ", 3, len(self.tensors), len(self.keys))
        for name, (kind, value) in self.keys.items():
            header += _string(name) + _value(kind, value)

        offset = 0
        payload = bytearray()
        for name, (shape, kind_code, raw) in self.tensors.items():
            header += _string(name)
            header += struct.pack("<I", len(shape))
            # GGUF stores innermost dimension first (reversed PyTorch shape).
            for dim in reversed(shape):
                header += struct.pack("<Q", dim)
            header += struct.pack("<IQ", kind_code, offset)
            pad = (-len(raw)) % ALIGNMENT
            payload += raw + b"\x00" * pad
            offset += len(raw) + pad

        header_pad = (-len(header)) % ALIGNMENT
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(header) + b"\x00" * header_pad + bytes(payload))


def export_model(
    model: MiliYomiZh,
    vocab: dict,
    out_path: Path | str,
    quant: str = "q8",
    include_poly_candidates: bool = False,
) -> int:
    """Export MiliYomiZh weights and metadata to a layout-1 GGUF v3 file."""
    if quant not in FILE_TYPES:
        raise ValueError(f"Unsupported quant {quant!r}; expected one of {sorted(FILE_TYPES)}")
    target = Path(out_path)
    cfg = model.cfg
    writer = GgufWriter()
    writer.key("general.architecture", "str", ARCH)
    writer.key("general.alignment", "u32", ALIGNMENT)
    writer.key("general.file_type", "u32", FILE_TYPES[quant])
    writer.key("chibi.layout", "u32", LAYOUT)

    prefix = f"{ARCH}."
    writer.key(prefix + "emb", "u32", cfg.emb_dim)
    writer.key(prefix + "d", "u32", cfg.d_model)
    writer.key(prefix + "layers", "u32", cfg.layers)
    writer.key(prefix + "ff", "u32", cfg.ff_dim)
    writer.key(prefix + "heads", "u32", cfg.heads)
    writer.key(prefix + "max_chars", "u32", cfg.max_chars)
    writer.key(prefix + "activation", "str", "gelu")
    writer.key(prefix + "layer_norm_eps", "f32", cfg.layer_norm_eps)
    writer.key(prefix + "chars", "[str]", vocab["chars"])
    writer.key(prefix + "syllables", "[str]", vocab["syllables"])
    writer.key(prefix + "breaks", "[str]", vocab["breaks"])

    if include_poly_candidates:
        poly_cands = vocab.get("poly_candidates") or {}
        syllables = vocab["syllables"]
        encoded = [
            f"{ch}\t{','.join(syllables[int(sid)] for sid in cands)}"
            for ch, cands in sorted(poly_cands.items())
            if cands
        ]
        writer.key(prefix + "poly_candidates", "[str]", encoded)

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for name, arr in sd.items():
        if arr.ndim == 1 or name.startswith("break_head."):
            kind = "f32"
        elif name == "pos.weight":
            kind = "f16" if quant != "f32" else "f32"
        elif name == "pinyin_head.weight":
            kind = "q8" if quant in ("q8", "q4") else quant
        else:
            kind = quant
        writer.tensor(name, arr, kind)

    writer.write(target)
    return target.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export a mili-yomi-zh checkpoint to layout-1 GGUF v3.")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="PyTorch checkpoint (.pt). If omitted, exports a freshly initialized model.",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="q8")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument(
        "--include-poly-candidates",
        action="store_true",
        help="Write optional mili-yomi-zh.poly_candidates metadata array into GGUF.",
    )
    args = ap.parse_args(argv)

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = MiliYomiZhConfig(**ckpt["config"])
        model = MiliYomiZh(cfg)
        model.load_state_dict(ckpt["state_dict"])
    else:
        cfg = MiliYomiZhConfig(
            vocab_size=vocab["vocab_size"],
            syllable_size=vocab["syllable_size"],
            d_model=args.d,
            layers=args.layers,
            ff_dim=args.ff,
            heads=args.heads,
        )
        model = MiliYomiZh(cfg)
    model.eval()
    nbytes = export_model(
        model,
        vocab,
        args.out,
        quant=args.quant,
        include_poly_candidates=args.include_poly_candidates,
    )
    print(
        f"Exported {args.out} ({nbytes:,} bytes = {nbytes / 1048576:.3f} MiB, "
        f"quant={args.quant}, params={model.param_count():,})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
