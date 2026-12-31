"""English en-l1-1 symbol contract, MFA ARPAbet helpers, en-frontend client, and Step 0 GGUF export.

Locked 1:1 with `en_frontend/src/symbols.rs`:
  - 5 specials: <pad>, <bos>, <eos>, <sp>, <unk> (IDs 0..4, stress=0)
  - 8 punctuation/prosodic breaks: #1, #2, ,, ., ?, !, —, … (IDs 5..12, stress=0)
  - 24 ARPAbet consonants (IDs 13..36, stress=0)
  - 15 ARPAbet vowels (IDs 37..51, stress=1 unstressed/CMU 0, 2 primary/CMU 1, 3 secondary/CMU 2)
  Total: 52 unique symbols, pitch_values = 4.
"""
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

LAYOUT = "en-l1-1"
COMPAT_LAYOUT = "zh-l1-1"
DEVOICE = "none"
PITCH_VALUES = 4
US_DELIMITER = "\x1f"

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = ("#1", "#2", ",", ".", "?", "!", "—", "…")
CONSONANTS = (
    "B", "CH", "D", "DH", "F", "G", "HH", "JH",
    "K", "L", "M", "N", "NG", "P", "R", "S",
    "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)
VOWELS = (
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
)
PHONES = CONSONANTS + VOWELS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

# Excludes <unk> so <unk> gets phones[4] = true in chibi-tts config.rs (matching ZH_NOT_PHONES).
NOT_PHONES = (PAD, BOS, EOS, SP) + PUNCTUATION

assert len(SPECIALS) == 5
assert len(PUNCTUATION) == 8
assert len(CONSONANTS) == 24
assert len(VOWELS) == 15
assert len(PHONES) == 39
assert len(SYMBOLS) == 52
assert len(set(SYMBOLS)) == 52
assert len(NOT_PHONES) == 12
assert UNK not in NOT_PHONES

SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
CONSONANT_SET = frozenset(CONSONANTS)
VOWEL_SET = frozenset(VOWELS)
PHONE_SET = frozenset(PHONES)
PUNCTUATION_SET = frozenset(PUNCTUATION)
NOT_PHONE_SET = frozenset(NOT_PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
LAYER1_SYMBOLS = frozenset(SYMBOLS) - {PAD}

DEFAULT_EN_FRONTEND_BIN = (
    Path(__file__).resolve().parents[3] / "en_frontend" / "target" / "release" / "en-frontend"
)


def to_arpa_phone(sym: str, stress: int) -> str:
    """Convert an en-l1-1 (symbol, stress) pair into an MFA english_us_arpa v3.0.0 phone."""
    stress = int(stress)
    if sym in VOWEL_SET:
        if stress not in (1, 2, 3):
            raise ValueError(f"vowel {sym!r} requires stress in (1, 2, 3), got {stress}")
        return f"{sym}{stress - 1}"
    if sym in CONSONANT_SET:
        if stress != 0:
            raise ValueError(f"consonant {sym!r} requires stress 0, got {stress}")
        return sym
    raise ValueError(f"symbol {sym!r} is not an ARPAbet phoneme")


def parse_arpa_phone(arpa: str) -> tuple[str, int]:
    """Parse an MFA english_us_arpa v3.0.0 phone into an en-l1-1 (symbol, stress) pair."""
    if not arpa:
        raise ValueError("empty ARPA phone")
    if arpa[-1] in ("0", "1", "2"):
        base = arpa[:-1]
        if base not in VOWEL_SET:
            raise ValueError(f"unknown stressed ARPA vowel: {arpa!r}")
        return base, int(arpa[-1]) + 1
    if arpa in CONSONANT_SET:
        return arpa, 0
    raise ValueError(f"unknown ARPA phone: {arpa!r}")


def identity(compat_zh_layout: bool = False) -> dict:
    """Checkpoint and annotation input identity for English en-l1-1.

    When compat_zh_layout=True, emits layout='zh-l1-1' with explicit English not_phones and
    vowels arrays so unmodified chibi-tts rev 114bf31 loads the GGUF directly.
    """
    return {
        "layout": COMPAT_LAYOUT if compat_zh_layout else LAYOUT,
        "devoice": DEVOICE,
        "symbols": list(SYMBOLS),
        "pitch_values": PITCH_VALUES,
        "not_phones": list(NOT_PHONES),
        "vowels": list(VOWELS),
    }


def model_input(symbols, stress) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    """Validate en-l1-1 symbols and stress -> (symbols, ids, stress) with zero rewriting."""
    symbols = tuple(symbols)
    stress = tuple(int(s) for s in stress)
    if len(symbols) != len(stress):
        raise ValueError(f"{len(symbols)} symbols and {len(stress)} stress values")
    if len(symbols) < 3 or symbols[0] != BOS or symbols[-1] != EOS:
        raise ValueError("layer 1 must run from <bos> to <eos> with phonemes between")
    strange = sorted(set(symbols) - LAYER1_SYMBOLS)
    if strange:
        raise ValueError(f"not symbols of layer 1 of {LAYOUT}: {strange}")
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise ValueError("layer 1 has no pronounceable phonemes")
    for s, st in zip(symbols, stress):
        if not 0 <= st < PITCH_VALUES:
            raise ValueError(f"stress {st} out of range 0..{PITCH_VALUES - 1} for symbol {s!r}")
        if s in VOWEL_SET:
            if st not in (1, 2, 3):
                raise ValueError(f"vowel {s!r} must have stress 1..3, got {st}")
        else:
            if st != 0:
                raise ValueError(f"non-vowel {s!r} must have stress 0, got {st}")
    ids = tuple(SYMBOL_TO_ID[s] for s in symbols)
    return symbols, ids, stress


def encode_layer1_us(symbols) -> str:
    """Join layer-1 symbols with ASCII Unit Separator (0x1f) for unambiguous FFI transport."""
    for s in symbols:
        if US_DELIMITER in s or "\0" in s:
            raise ValueError(f"symbol contains forbidden control byte: {s!r}")
    return US_DELIMITER.join(symbols)


@dataclass(frozen=True)
class EnFrontendResult:
    id: str
    text: str
    symbols: tuple[str, ...]
    stress: tuple[int, ...]
    arpa: tuple[str, ...]
    oov_words: tuple[str, ...]
    spans: tuple[dict, ...]


def resolve_en_frontend_bin(binary: Path | str | None = None) -> Path:
    """Resolve the en-frontend binary path without checking existence."""
    env_path = os.environ.get("MILI_EN_FRONTEND_BIN")
    if binary is not None:
        return Path(binary)
    if env_path:
        return Path(env_path)
    if DEFAULT_EN_FRONTEND_BIN.is_file():
        return DEFAULT_EN_FRONTEND_BIN
    found = shutil.which("en-frontend")
    return Path(found) if found else DEFAULT_EN_FRONTEND_BIN


class EnFrontendClient:
    """Thin subprocess boundary around M0 pure-Rust `en-frontend --batch-jsonl`."""

    def __init__(self, binary: Path | str | None = None):
        path = resolve_en_frontend_bin(binary)
        if not path.is_file():
            raise FileNotFoundError(
                f"en-frontend binary not found at {path}; build it with `cd en_frontend && cargo build --release` "
                "or set MILI_EN_FRONTEND_BIN"
            )
        self.binary = path

    def phonemize_batch(
        self,
        texts: Sequence[str],
        *,
        ids: Sequence[str] | None = None,
        chunk_size: int = 20000,
    ) -> list[EnFrontendResult]:
        """Run `en-frontend --batch-jsonl` over texts, preserving exact order."""
        texts = list(texts)
        if ids is not None:
            ids = list(ids)
            if len(ids) != len(texts):
                raise ValueError(f"{len(ids)} ids for {len(texts)} texts")
        results: list[EnFrontendResult] = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            chunk_ids = (
                ids[start : start + chunk_size]
                if ids is not None
                else [str(start + i) for i in range(len(chunk))]
            )
            payload = "".join(
                json.dumps({"id": item_id, "text": t}, ensure_ascii=False) + "\n"
                for item_id, t in zip(chunk_ids, chunk)
            )
            proc = subprocess.run(
                [str(self.binary), "--batch-jsonl"],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            lines = [ln for ln in proc.stdout.split("\n") if ln.strip()]
            if len(lines) != len(chunk):
                raise RuntimeError(f"en-frontend returned {len(lines)} lines for {len(chunk)} inputs")
            for item_id, text, ln in zip(chunk_ids, chunk, lines):
                obj = json.loads(ln)
                raw_arpa = obj.get("arpa", ())
                arpa = tuple(raw_arpa.split()) if isinstance(raw_arpa, str) else tuple(raw_arpa)
                results.append(
                    EnFrontendResult(
                        id=str(obj.get("id", item_id)),
                        text=str(obj.get("text", text)),
                        symbols=tuple(obj["symbols"]),
                        stress=tuple(int(s) for s in obj["stress"]),
                        arpa=arpa,
                        oov_words=tuple(obj.get("oov_words", ())),
                        spans=tuple(obj.get("spans", ())),
                    )
                )
        return results

    def read(self, text: str) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
        """Phonemize one English utterance, returning (symbols, stress) or None if unpronounceable."""
        res = self.phonemize_batch([text])[0]
        if not any(s in PHONE_SET or s == UNK for s in res.symbols):
            return None
        return res.symbols, res.stress


def export_random_en_gguf(
    out_path: Path | str,
    *,
    voice: str = "en_step0",
    weights: str = "q8",
    compat_zh_layout: bool = True,
    seed: int = 0,
    config=None,
) -> dict:
    """Build a deterministic random-weight English MiliTTS checkpoint and export to GGUF."""
    import torch
    from torch import nn
    from safetensors.torch import save_file

    from ..mili_tts_zh import config as checkpoint_config
    from ..mili_tts_zh.export_gguf import convert_checkpoint
    from ..mili_tts_zh.model import MiliTTS

    cfg = checkpoint_config.Config(voices=(voice,)) if config is None else config
    slice_voice = voice if (config is not None and len(cfg.voices) > 1 and voice in cfg.voices) else None

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MiliTTS(cfg).eval()
        model.tokens = nn.Embedding(len(SYMBOLS), cfg.channels, padding_idx=0)
        model.stress = nn.Embedding(PITCH_VALUES, cfg.channels)

    state = {name: tensor.detach().float().cpu().contiguous() for name, tensor in model.state_dict().items()}
    card = {
        "format": checkpoint_config.FORMAT,
        "model": checkpoint_config.MODEL,
        "name": f"mili-tts-en-{voice}" if config is None else "mili-tts-en",
        "version": "0.1.0-step0",
        "license": "Apache-2.0",
        "source": checkpoint_config.source(),
        "data": [{"name": "random-init-step0", "license": "Apache-2.0"}],
        "step": 0,
        "input": identity(compat_zh_layout=compat_zh_layout),
        **cfg.to_dict(),
    }

    with tempfile.TemporaryDirectory(prefix="mili_tts_en_step0_") as tmp:
        ckpt_dir = Path(tmp)
        save_file(state, str(ckpt_dir / "model.safetensors"))
        (ckpt_dir / "config.json").write_text(
            json.dumps(card, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        return convert_checkpoint(ckpt_dir, out_path, weights=weights, voice=slice_voice)
