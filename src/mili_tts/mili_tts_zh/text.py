"""Mandarin zh-l1-1 symbol contract and pure-Rust M0 zh-frontend client.

Locked 1:1 with `zh_frontend/src/symbols.rs`:
  - 5 specials: <pad>, <bos>, <eos>, <sp>, <unk> (IDs 0..4)
  - 8 punctuation/prosodic breaks: #1, #2, ,, ., ?, !, —, … (IDs 5..12)
  - 21 initials (IDs 13..33)
  - 38 finals including er, ir, iz (IDs 34..71)
  Total: 72 unique symbols, pitch_values = 6 (0 for non-finals, 1..4 lexical/sandhi tones, 5 neutral/erhua).
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

LAYOUT = "zh-l1-1"
DEVOICE = "none"
PITCH_VALUES = 6
US_DELIMITER = "\x1f"

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = ("#1", "#2", ",", ".", "?", "!", "—", "…")
INITIALS = (
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
)
FINALS = (
    "a", "o", "e", "i", "u", "ü",
    "ai", "ei", "ao", "ou",
    "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui",
    "üe",
    "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong",
    "uan", "un", "uang", "ueng",
    "üan", "ün",
    "er", "ir", "iz",
)
PHONES = INITIALS + FINALS
VOWELS = FINALS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

assert len(SPECIALS) == 5
assert len(PUNCTUATION) == 8
assert len(INITIALS) == 21
assert len(FINALS) == 38
assert len(SYMBOLS) == 72
assert len(set(SYMBOLS)) == 72

SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
INITIAL_SET = frozenset(INITIALS)
FINAL_SET = frozenset(FINALS)
VOWEL_SET = FINAL_SET
PHONE_SET = frozenset(PHONES)
PUNCTUATION_SET = frozenset(PUNCTUATION)
NOT_PHONES = SPECIALS + PUNCTUATION
NOT_PHONE_SET = frozenset(NOT_PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
VOICELESS_FRICATIVE_AFFRICATES = ("f", "h", "x", "s", "sh", "q", "c", "ch")
VOICELESS_FRICATIVE_AFFRICATE_IDS = frozenset(SYMBOL_TO_ID[s] for s in VOICELESS_FRICATIVE_AFFRICATES)
LAYER1_SYMBOLS = frozenset(SYMBOLS) - {PAD}

DEFAULT_ZH_FRONTEND_BIN = (
    Path(__file__).resolve().parents[3] / "zh_frontend" / "target" / "release" / "zh-frontend"
)


def identity():
    """Checkpoint and annotation input identity for Mandarin zh-l1-1."""
    return {
        "layout": LAYOUT,
        "devoice": DEVOICE,
        "symbols": list(SYMBOLS),
        "pitch_values": PITCH_VALUES,
    }


def annotation_identity():
    """Annotation identity matches checkpoint input identity directly."""
    return identity()


def model_input(symbols, tones):
    """Validate zh-l1-1 symbols and tones -> (symbols, ids, stress) with zero rewriting."""
    symbols = tuple(symbols)
    tones = tuple(int(t) for t in tones)
    if len(symbols) != len(tones):
        raise ValueError(f"{len(symbols)} symbols and {len(tones)} tone values")
    if len(symbols) < 3 or symbols[0] != BOS or symbols[-1] != EOS:
        raise ValueError("layer 1 must run from <bos> to <eos> with phonemes between")
    strange = sorted(set(symbols) - LAYER1_SYMBOLS)
    if strange:
        raise ValueError(f"not symbols of layer 1 of {LAYOUT}: {strange}")
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise ValueError("layer 1 has no pronounceable phonemes")
    for s, t in zip(symbols, tones):
        if not 0 <= t < PITCH_VALUES:
            raise ValueError(f"tone {t} out of range 0..{PITCH_VALUES - 1} for symbol {s!r}")
        if s in FINAL_SET:
            if not 1 <= t <= 5:
                raise ValueError(f"final {s!r} must have tone 1..5, got {t}")
        else:
            if t != 0:
                raise ValueError(f"non-final {s!r} must have tone 0, got {t}")
    ids = tuple(SYMBOL_TO_ID[s] for s in symbols)
    return symbols, ids, tones


def encode_layer1_us(symbols) -> str:
    """Join layer-1 symbols with ASCII Unit Separator (0x1f) for unambiguous FFI transport."""
    for s in symbols:
        if US_DELIMITER in s or "\0" in s:
            raise ValueError(f"symbol contains forbidden control byte: {s!r}")
    return US_DELIMITER.join(symbols)


@dataclass(frozen=True)
class FrontendResult:
    symbols: tuple[str, ...]
    tones: tuple[int, ...]
    pinyin: tuple[str, ...]


class ZhFrontendClient:
    """Thin subprocess boundary around M0 pure-Rust `zh-frontend --batch-jsonl`."""

    def __init__(self, binary: Path | str | None = None):
        env_path = os.environ.get("MILI_ZH_FRONTEND_BIN")
        if binary is not None:
            path = Path(binary)
        elif env_path:
            path = Path(env_path)
        elif DEFAULT_ZH_FRONTEND_BIN.is_file():
            path = DEFAULT_ZH_FRONTEND_BIN
        else:
            found = shutil.which("zh-frontend")
            path = Path(found) if found else DEFAULT_ZH_FRONTEND_BIN
        if not path.is_file():
            raise FileNotFoundError(
                f"zh-frontend binary not found at {path}; build it with `cd zh_frontend && cargo build --release` "
                "or set MILI_ZH_FRONTEND_BIN"
            )
        self.binary = path

    def phonemize_batch(self, texts: list[str], chunk_size: int = 20000) -> list[FrontendResult]:
        """Run M0 `zh-frontend --batch-jsonl` over texts, preserving exact order."""
        results: list[FrontendResult] = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            payload = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in chunk)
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
                raise RuntimeError(f"zh-frontend returned {len(lines)} lines for {len(chunk)} inputs")
            for ln in lines:
                obj = json.loads(ln)
                results.append(
                    FrontendResult(
                        symbols=tuple(obj["symbols"]),
                        tones=tuple(int(t) for t in obj["tones"]),
                        pinyin=tuple(obj.get("pinyin", ())),
                    )
                )
        return results

    def read(self, text: str) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
        """Phonemize one Mandarin utterance, returning (symbols, tones) or None if unpronounceable."""
        res = self.phonemize_batch([text])[0]
        if not any(s in PHONE_SET or s == UNK for s in res.symbols):
            return None
        return res.symbols, res.tones


_SPACE = re.compile(r"[\t\n\x0b\x0c\r \xa0\u3000]+")
_ENDS = "。！？!?…"
_OPENING = "「『（(【〈《“‘"
_CLOSING = "」』）)】〉》\"'”’"
_CLAUSE_END = re.compile(r"(?<=[、，,；;：:—])")


def sentences(text: str) -> list[str]:
    """Split Mandarin text into sentences while respecting quotes and decimal points."""
    parts: list[str] = []
    for line in re.split(r"[\r\n]+", text):
        chars = list(_SPACE.sub(" ", line).strip(" "))
        current, depth, ended = "", 0, False
        for i, char in enumerate(chars):
            if ended and (char in _CLOSING or char in _ENDS):
                parts[-1] += char
                continue
            ended = False
            current += char
            if char in _OPENING:
                depth += 1
            elif char in _CLOSING and depth:
                depth -= 1
            elif char in _ENDS and not depth:
                parts.append(current)
                current, ended = "", True
        if current.strip(" "):
            parts.append(current)
    merged: list[str] = []
    for part in parts:
        if merged and not any(ch.isalnum() for ch in part):
            merged[-1] += part
        else:
            merged.append(part)
    return [part.strip(" ") for part in merged if any(ch.isalnum() for ch in part)]


def finished(text: str) -> str:
    body = text.rstrip()
    if not body:
        return text
    marked = body.rstrip(_CLOSING)[-1:] in tuple(_ENDS + "、，,")
    return text if marked else body + "。"


def shorter(text: str) -> list[str]:
    pieces = [p for p in _CLAUSE_END.split(text) if p]
    if len(pieces) > 1:
        return pieces
    if len(text) < 2:
        return []
    half = (len(text) + 1) // 2
    return [text[:half], text[half:]]
