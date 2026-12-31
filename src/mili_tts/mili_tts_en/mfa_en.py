"""Deterministic M0 en-l1-1 <-> MFA english_us_arpa v3.0 dictionary, TextGrid parser, and frame-duration mapper."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from ..mili_tts_zh.mfa_zh import _pause_carrier, parse_textgrid_tiers
from .symbols import PHONE_SET, UNK, VOWEL_SET, to_arpa_phone


@dataclass(frozen=True)
class EnWordSpec:
    token_indices: tuple[int, ...]
    arpa_phones: tuple[str, ...]
    mfa_word: str


def mfa_word_for_arpa(arpa_phones: Sequence[str]) -> str:
    """Return deterministic ASCII MFA word key for an ARPAbet phone sequence."""
    if not arpa_phones:
        raise ValueError("arpa_phones must be non-empty")
    digest = hashlib.sha256(" ".join(arpa_phones).encode("utf-8")).hexdigest()[:10]
    return f"enw_{digest}"


def load_mfa_phone_set(mfa_acoustic_zip: Path | str) -> set[str]:
    """Load the acoustic model phone inventory from an MFA zip (supports nested meta.json)."""
    with zipfile.ZipFile(mfa_acoustic_zip) as zf:
        meta_name = next((n for n in zf.namelist() if n.endswith("meta.json")), None)
        if meta_name is None:
            raise ValueError(f"meta.json not found in {mfa_acoustic_zip}")
        meta = json.loads(zf.read(meta_name))
        return set(meta["phones"])


def _span_key(span) -> tuple | None:
    if span is None:
        return None
    if isinstance(span, dict):
        return (
            span.get("char_start"),
            span.get("char_end"),
            span.get("utf16_start"),
            span.get("utf16_end"),
        )
    if isinstance(span, (list, tuple)):
        return tuple(span)
    return (span,)


def extract_en_words(
    symbols: Sequence[str],
    stress: Sequence[int],
    spans: Sequence | None = None,
) -> list[EnWordSpec]:
    """Group en-l1-1 phone tokens into deterministic ASCII EnWordSpec entries.

    Rejects utterances containing `<unk>`. When `spans` is provided, phone tokens sharing the
    exact same span form one word; when `spans` is None, contiguous phone runs between non-phone
    tokens form one word.
    """
    if len(symbols) != len(stress):
        raise ValueError(f"symbols ({len(symbols)}) and stress ({len(stress)}) length mismatch")
    if spans is not None and len(spans) != len(symbols):
        raise ValueError(f"spans ({len(spans)}) and symbols ({len(symbols)}) length mismatch")

    words: list[EnWordSpec] = []
    cur_indices: list[int] = []
    cur_arpas: list[str] = []
    cur_span_key = None

    def flush() -> None:
        nonlocal cur_indices, cur_arpas, cur_span_key
        if cur_indices:
            arpas_t = tuple(cur_arpas)
            words.append(
                EnWordSpec(
                    token_indices=tuple(cur_indices),
                    arpa_phones=arpas_t,
                    mfa_word=mfa_word_for_arpa(arpas_t),
                )
            )
            cur_indices = []
            cur_arpas = []
            cur_span_key = None

    for idx, (sym, st) in enumerate(zip(symbols, stress)):
        if sym == UNK:
            raise ValueError("cannot align utterance containing <unk>")
        if sym not in PHONE_SET:
            flush()
            continue
        arpa = to_arpa_phone(sym, int(st))
        if spans is not None:
            key = _span_key(spans[idx])
            if cur_indices and key != cur_span_key:
                flush()
            cur_span_key = key
        cur_indices.append(idx)
        cur_arpas.append(arpa)

    flush()
    return words


def build_en_l1_mfa_dict(
    mfa_acoustic_zip: Path | str,
    out_dict_path: Path | str,
    words: Iterable[EnWordSpec],
) -> int:
    """Validate every phone against the MFA acoustic phone set and write a sorted MFA dict atomically."""
    mfa_phones = load_mfa_phone_set(mfa_acoustic_zip)
    entries: dict[str, str] = {}
    for w in words:
        if not w.arpa_phones:
            raise ValueError(f"empty pronunciation for {w.mfa_word!r}")
        invalid = [p for p in w.arpa_phones if p not in mfa_phones]
        if invalid:
            raise ValueError(f"phones {invalid!r} for {w.mfa_word!r} not in MFA acoustic phone set")
        pron = " ".join(w.arpa_phones)
        prev = entries.get(w.mfa_word)
        if prev is not None and prev != pron:
            raise ValueError(f"MFA word collision for {w.mfa_word!r}: {prev!r} vs {pron!r}")
        entries[w.mfa_word] = pron

    lines = [f"{word}\t{entries[word]}\n" for word in sorted(entries)]
    out = Path(out_dict_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, out)
    return len(lines)


def map_mfa_to_durations_en(
    symbols: Sequence[str],
    stress: Sequence[int],
    word_intervals: Sequence[tuple[float, float, str]],
    phone_intervals: Sequence[tuple[float, float, str]],
    total_frames: int,
    hop: int = 256,
    sample_rate: int = 24000,
    trim_offset_sec: float = 0.0,
    min_pause_frames: int = 5,
    spans: Sequence | None = None,
) -> tuple[list[int], dict]:
    """Map MFA phones tier 1:1 onto exact en-l1-1 token frame durations.

    Rejects `<unk>`, OOV `"spn"`, and any phone-sequence mismatch. Enforces the same pause-frame
    invariant as `mfa_zh.py`: leading silence -> `<bos>`, trailing silence -> `<eos>`, interior
    pause >= `min_pause_frames` -> best non-phone carrier, every phone >= 1 frame, monotonic,
    `sum(durations) == total_frames`.
    """
    words = extract_en_words(symbols, stress, spans=spans)
    if not words:
        raise ValueError("no pronounceable words in symbols")

    expected_tokens: list[tuple[int, str]] = [
        (idx, to_arpa_phone(sym, int(st)))
        for idx, (sym, st) in enumerate(zip(symbols, stress))
        if sym in PHONE_SET
    ]

    non_empty_words: list[tuple[float, float, str]] = []
    for a, b, w in word_intervals:
        label = str(w).strip()
        if label in ("spn", "<unk>"):
            raise ValueError(f"MFA word tier contains OOV label {label!r}")
        if label and label not in ("sil", "sp"):
            non_empty_words.append((float(a), float(b), label))

    if spans is not None and non_empty_words and all(w.startswith("enw_") for _, _, w in non_empty_words):
        expected_words = [w.mfa_word for w in words]
        actual_words = [w for _, _, w in non_empty_words]
        if actual_words != expected_words:
            raise ValueError(
                f"MFA word sequence mismatch: got {len(actual_words)} words ({actual_words[:5]}), "
                f"expected {len(expected_words)} ({expected_words[:5]})"
            )

    non_empty_phones: list[tuple[float, float, str]] = []
    for a, b, p in phone_intervals:
        label = str(p).strip()
        if label in ("spn", "<unk>"):
            raise ValueError(f"MFA phone tier contains OOV phone {label!r}")
        if label and label not in ("sil", "sp"):
            non_empty_phones.append((float(a), float(b), label))

    expected_arpa = [arpa for _, arpa in expected_tokens]
    actual_arpa = [p for _, _, p in non_empty_phones]
    if actual_arpa != expected_arpa:
        raise ValueError(
            f"MFA phone sequence mismatch: got {len(actual_arpa)} phones ({actual_arpa[:8]}), "
            f"expected {len(expected_arpa)} ({expected_arpa[:8]})"
        )

    phone_spans: list[tuple[int, float, float]] = [
        (tok_idx, p0 - trim_offset_sec, p1 - trim_offset_sec)
        for (tok_idx, _), (p0, p1, _) in zip(expected_tokens, non_empty_phones)
    ]

    n_phones = len(phone_spans)
    if total_frames < n_phones + 2:
        raise ValueError(f"audio too short ({total_frames} frames) for {n_phones} phone tokens")

    frame_sec = hop / sample_rate
    centers = np.array([0.5 * (a + b) / frame_sec for _, a, b in phone_spans], dtype=np.float64)
    lead_silence_frames = max(0, int(round(phone_spans[0][1] / frame_sec)))
    trail_start_frame = min(total_frames, int(round(phone_spans[-1][2] / frame_sec)))
    trail_silence_frames = max(0, total_frames - trail_start_frame)

    min_first = 1 if lead_silence_frames >= 1 else 0
    max_last = total_frames - 2 if trail_silence_frames >= 1 else total_frames - 1
    if max_last - min_first + 1 < n_phones:
        min_first = 0
        max_last = total_frames - 1

    keep = np.clip(np.round(centers).astype(np.int64), min_first, max_last)
    for k in range(1, n_phones):
        keep[k] = max(keep[k], keep[k - 1] + 1)
    if keep[-1] > max_last:
        keep[-1] = max_last
        for k in range(n_phones - 2, -1, -1):
            keep[k] = min(keep[k], keep[k + 1] - 1)
    if keep[0] < min_first:
        raise ValueError("cannot fit all phones into available frames")

    starts = np.array([int(round(a / frame_sec)) for _, a, _ in phone_spans], dtype=np.int64)
    starts = np.clip(starts, min_first, keep)
    for k in range(1, n_phones):
        starts[k] = max(starts[k], keep[k - 1] + 1)

    token = np.empty(total_frames, dtype=np.int64)
    token[: starts[0]] = 0
    for k in range(n_phones):
        tok_id = phone_spans[k][0]
        end_f = starts[k + 1] if k + 1 < n_phones else min(total_frames, max(keep[k] + 1, trail_start_frame))
        token[starts[k] : end_f] = tok_id

    last_phone_end = min(total_frames, max(keep[-1] + 1, trail_start_frame))
    if last_phone_end < total_frames:
        token[last_phone_end:] = len(symbols) - 1
    else:
        token[keep[-1] + 1 :] = phone_spans[-1][0]

    for k in range(n_phones - 1):
        left_tok = phone_spans[k][0]
        right_tok = phone_spans[k + 1][0]
        if right_tok == left_tok + 1:
            continue
        gap_start = int(round(phone_spans[k][2] / frame_sec))
        gap_end = int(round(phone_spans[k + 1][1] / frame_sec))
        gap_start = max(int(keep[k]) + 1, gap_start)
        gap_end = min(int(keep[k + 1]), gap_end)
        if gap_end - gap_start >= min_pause_frames:
            carrier = _pause_carrier(symbols, list(range(left_tok + 1, right_tok)))
            token[int(keep[k]) + 1 : gap_start] = left_tok
            token[gap_start:gap_end] = carrier
            token[gap_end : int(keep[k + 1])] = right_tok

    if np.any(np.diff(token) < 0):
        raise ValueError("mapped frame tokens are not monotonic")
    durations = np.bincount(token, minlength=len(symbols)).astype(np.int64)
    phone_indices = [idx for idx, _, _ in phone_spans]
    if int(durations.sum()) != total_frames or bool(np.any(durations[phone_indices] < 1)):
        raise ValueError("durations failed integrity invariant")

    phone_frames = durations[phone_indices]
    speech_frames = int(phone_frames.sum())
    speech_sec = max(speech_frames * frame_sec, 1e-6)
    qc = {
        "n_words": len(non_empty_words) if non_empty_words else len(words),
        "n_phones": n_phones,
        "max_phone_frames": int(phone_frames.max()),
        "phones_per_second": round(n_phones / speech_sec, 2),
        "speech_ratio": round(speech_frames / total_frames, 4),
    }
    return durations.tolist(), qc


def vowel_voiced_ratio_en(symbols: Sequence[str], durations: Sequence[int], voiced_mask) -> float | None:
    """Share of interior ARPAbet vowel frames voiced by torchfcpe."""
    ends = np.cumsum(durations)
    starts = ends - np.asarray(durations)
    total = 0
    hits = 0.0
    for sym, a, b in zip(symbols, starts, ends):
        if sym in VOWEL_SET and b - a >= 3:
            total += int(b - a - 2)
            hits += float(np.sum(voiced_mask[a + 1 : b - 1] > 0.5))
    return round(hits / total, 4) if total else None
