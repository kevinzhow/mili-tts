"""Deterministic M0 zh-l1-1 <-> MFA mandarin_mfa v3.0 dictionary, TextGrid parser, and frame-duration mapper."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from .text import FINAL_SET, INITIAL_SET, PHONE_SET, PUNCTUATION_SET, SP, UNK, VOWEL_SET

# MFA mandarin_mfa v3.0 consonant/onset IPA phones (used to separate initial from final inside a syllable)
MFA_INITIAL_PHONES = frozenset({
    "p", "pʰ", "pʲ", "pʷ",
    "m", "mʲ",
    "f",
    "t", "tʰ", "tʲ", "tʷ",
    "n", "ɲ",
    "l", "ʎ",
    "k", "kʰ", "kʷ",
    "x", "xʷ",
    "tɕ", "tɕʰ", "tɕʷ",
    "ɕ", "ɕʷ",
    "ʈʂ", "ʈʂʰ",
    "ʂ", "ʐ",
    "ts", "tsʰ", "s",
})

TONE_MARKS = {
    1: ("˥",),
    2: ("˧˥",),
    3: ("˨˩˦", "˩"),
    4: ("˥˩",),
    5: ("",),
}

INITIAL_BASE_IPA = {
    "b": ["p"],
    "p": ["pʰ"],
    "m": ["m"],
    "f": ["f"],
    "d": ["t"],
    "t": ["tʰ"],
    "n": ["n"],
    "l": ["l"],
    "g": ["k"],
    "k": ["kʰ"],
    "h": ["x"],
    "j": ["tɕ"],
    "q": ["tɕʰ"],
    "x": ["ɕ"],
    "zh": ["ʈʂ"],
    "ch": ["ʈʂʰ"],
    "sh": ["ʂ"],
    "r": ["ʐ"],
    "z": ["ts"],
    "c": ["tsʰ"],
    "s": ["s"],
}


@dataclass(frozen=True)
class SyllableSpec:
    token_indices: tuple[int, ...]
    initial: str
    final: str
    tone: int

    @property
    def mfa_word(self) -> str:
        return f"{self.initial}_{self.final}_{self.tone}"


def extract_syllables(symbols: tuple[str, ...] | list[str], tones: tuple[int, ...] | list[int]) -> list[SyllableSpec]:
    """Group M0 zh-l1-1 symbols into ordered Mandarin syllable specs (1 or 2 phone tokens each)."""
    if len(symbols) != len(tones):
        raise ValueError("symbols and tones length mismatch")
    syllables: list[SyllableSpec] = []
    i = 0
    n = len(symbols)
    while i < n:
        s = symbols[i]
        if s == UNK:
            raise ValueError("cannot align utterance containing <unk>")
        if s in INITIAL_SET:
            if i + 1 >= n or symbols[i + 1] not in FINAL_SET:
                raise ValueError(f"initial {s!r} at index {i} not followed by a final")
            syllables.append(
                SyllableSpec(
                    token_indices=(i, i + 1),
                    initial=s,
                    final=symbols[i + 1],
                    tone=int(tones[i + 1]),
                )
            )
            i += 2
        elif s in FINAL_SET:
            syllables.append(
                SyllableSpec(
                    token_indices=(i,),
                    initial="",
                    final=s,
                    tone=int(tones[i]),
                )
            )
            i += 1
        else:
            i += 1
    return syllables


def load_mfa_phone_set(mfa_acoustic_zip: Path | str) -> set[str]:
    with zipfile.ZipFile(mfa_acoustic_zip) as zf:
        meta_name = next((n for n in zf.namelist() if n.endswith("meta.json")), None)
        if meta_name is None:
            raise ValueError(f"meta.json not found in {mfa_acoustic_zip}")
        meta = json.loads(zf.read(meta_name))
        return set(meta["phones"])


def _final_templates(ini: str, fin: str) -> list[list[str]]:
    """Return candidate MFA IPA templates using `{T}` placeholder on the syllabic nucleus."""
    if fin == "a":
        return [["a{T}"]]
    if fin == "o":
        return [["w", "o{T}"], ["o{T}"]] if ini in ("b", "p", "m", "f") else [["o{T}"]]
    if fin == "e":
        if ini in ("g", "k", "h", ""):
            return [["o{T}"], ["ə{T}"]]
        return [["ə{T}"], ["o{T}"]]
    if fin == "i":
        return [["i{T}"]]
    if fin == "u":
        return [["u{T}"]]
    if fin == "ü":
        return [["y{T}"]]
    if fin == "ai":
        return [["aj{T}"]]
    if fin == "ei":
        return [["ej{T}"]]
    if fin == "ao":
        return [["aw{T}"]]
    if fin == "ou":
        return [["ow{T}"]]
    if fin == "ia":
        return [["j", "a{T}"], ["a{T}"]] if ini in ("j", "q", "x") else [["j", "a{T}"]]
    if fin == "ie":
        return [["j", "e{T}"], ["e{T}"]] if ini in ("j", "q", "x") else [["j", "e{T}"]]
    if fin == "iao":
        return [["j", "aw{T}"], ["aw{T}"]] if ini in ("j", "q", "x") else [["j", "aw{T}"]]
    if fin == "iu":
        return [["j", "ow{T}"], ["ow{T}"]] if ini in ("j", "q", "x") else [["j", "ow{T}"]]
    if fin == "ua":
        return [["w", "a{T}"], ["a{T}"]]
    if fin == "uo":
        return [["w", "o{T}"], ["o{T}"]]
    if fin == "uai":
        return [["w", "aj{T}"]]
    if fin == "ui":
        return [["w", "ej{T}"]]
    if fin == "üe":
        return [["e{T}"], ["ɥ", "e{T}"]] if ini in ("j", "q", "x", "n", "l") else [["ɥ", "e{T}"]]
    if fin == "an":
        return [["a{T}", "n"]]
    if fin == "en":
        return [["ə{T}", "n"]]
    if fin == "ang":
        return [["a{T}", "ŋ"]]
    if fin == "eng":
        return [["ə{T}", "ŋ"], ["o{T}", "ŋ"]]
    if fin == "ong":
        return [["u{T}", "ŋ"], ["w", "u{T}", "ŋ"]]
    if fin == "ian":
        return [["j", "e{T}", "n"], ["e{T}", "n"]] if ini in ("j", "q", "x") else [["j", "e{T}", "n"]]
    if fin == "in":
        return [["i{T}", "n"]]
    if fin == "iang":
        return [["j", "a{T}", "ŋ"], ["a{T}", "ŋ"]] if ini in ("j", "q", "x") else [["j", "a{T}", "ŋ"]]
    if fin == "ing":
        return [["i{T}", "ŋ"]]
    if fin == "iong":
        return [["j", "u{T}", "ŋ"], ["u{T}", "ŋ"]] if ini in ("j", "q", "x") else [["j", "u{T}", "ŋ"]]
    if fin == "uan":
        return [["w", "a{T}", "n"]]
    if fin == "un":
        return [["w", "ə{T}", "n"]]
    if fin == "uang":
        return [["w", "a{T}", "ŋ"]]
    if fin == "ueng":
        return [["w", "ə{T}", "ŋ"]]
    if fin == "üan":
        return [["e{T}", "n"], ["ɥ", "e{T}", "n"]] if ini in ("j", "q", "x") else [["ɥ", "e{T}", "n"]]
    if fin == "ün":
        return [["y{T}", "n"]]
    if fin == "er":
        return [["o{T}", "ɻ"], ["ə{T}", "ɻ"], ["ɻ"]]
    if fin == "ir":
        return [["ʐ̩{T}"]]
    if fin == "iz":
        return [["z̩{T}"]]
    raise ValueError(f"unsupported zh-l1-1 final: {fin!r}")


def _initial_variants(ini: str, fin: str) -> list[str]:
    if not ini:
        return [""]
    variants = list(INITIAL_BASE_IPA[ini])
    if fin.startswith("i") and fin not in ("ir", "iz"):
        pal = {"b": "pʲ", "m": "mʲ", "d": "tʲ", "n": "ɲ", "l": "ʎ"}.get(ini)
        if pal:
            variants.append(pal)
    if fin.startswith(("u", "o")):
        lab = {"b": "pʷ", "d": "tʷ", "g": "kʷ", "h": "xʷ"}.get(ini)
        if lab:
            variants.append(lab)
    if fin.startswith("ü"):
        lab = {"j": "tɕʷ", "x": "ɕʷ", "n": "ɲ", "l": "ʎ"}.get(ini)
        if lab:
            variants.append(lab)
    return variants


def pronunciations_for_syllable(ini: str, fin: str, tone: int, mfa_phones: set[str]) -> list[str]:
    """Generate validated MFA mandarin_mfa v3.0 pronunciation strings for (ini, fin, tone)."""
    if tone not in TONE_MARKS:
        raise ValueError(f"invalid Mandarin tone {tone}")
    inits = _initial_variants(ini, fin)
    fin_tmpls = _final_templates(ini, fin)
    out: list[str] = []
    seen: set[str] = set()
    for tm in TONE_MARKS[tone]:
        for iv in inits:
            for ft in fin_tmpls:
                if fin == "er" and ft == ["ɻ"] and tone != 5:
                    continue
                phones = ([iv] if iv else []) + [p.replace("{T}", tm) for p in ft]
                if all(p in mfa_phones for p in phones):
                    s = " ".join(phones)
                    if s not in seen:
                        seen.add(s)
                        out.append(s)
                if not ini and ft[0].startswith(("a", "o", "ə", "e")) and "ʔ" in mfa_phones:
                    q_phones = ["ʔ"] + [p.replace("{T}", tm) for p in ft]
                    if all(p in mfa_phones for p in q_phones):
                        qs = " ".join(q_phones)
                        if qs not in seen:
                            seen.add(qs)
                            out.append(qs)
    if not out:
        raise ValueError(f"no valid MFA pronunciation for ({ini!r}, {fin!r}, {tone})")
    return out


def build_zh_l1_mfa_dict(mfa_acoustic_zip: Path | str, out_dict_path: Path | str, syllables: set[tuple[str, str, int]] | None = None) -> int:
    """Write a complete zero-OOV MFA pronunciation dictionary for zh-l1-1 syllables."""
    mfa_phones = load_mfa_phone_set(mfa_acoustic_zip)
    if syllables is None:
        all_inits = ("",) + tuple(sorted(INITIAL_SET))
        all_finals = tuple(sorted(FINAL_SET))
        syllables = {(ini, fin, t) for ini in all_inits for fin in all_finals for t in range(1, 6)}
    lines: list[str] = []
    for ini, fin, tone in sorted(syllables):
        word = f"{ini}_{fin}_{tone}"
        for pron in pronunciations_for_syllable(ini, fin, tone, mfa_phones):
            lines.append(f"{word}\t{pron}\n")
    out = Path(out_dict_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(out)
    return len(lines)


_INTERVAL_RE = re.compile(
    r'xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*"([^"]*)"',
    re.MULTILINE,
)


def parse_textgrid_tiers(tg_path: Path | str) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]]]:
    """Return (words_intervals, phones_intervals) from a Praat TextGrid."""
    text = Path(tg_path).read_text(encoding="utf-8")

    def extract_tier(name: str) -> list[tuple[float, float, str]]:
        marker = f'name = "{name}"'
        idx = text.find(marker)
        if idx < 0:
            return []
        sub = text[idx:]
        nxt = sub.find("item [", 10)
        if nxt > 0:
            sub = sub[:nxt]
        return [(float(m.group(1)), float(m.group(2)), m.group(3).strip()) for m in _INTERVAL_RE.finditer(sub)]

    return extract_tier("words"), extract_tier("phones")


def _pause_carrier(symbols, indices):
    """Choose the best pause carrier token between two syllables (punct > #2 > #1 > <sp>)."""
    for group in (
        frozenset({",", ".", "?", "!", "—", "…"}),
        frozenset({"#2"}),
        frozenset({"#1"}),
        frozenset({SP}),
    ):
        for idx in indices:
            if symbols[idx] in group:
                return idx
    return indices[0]


def map_mfa_to_durations(
    symbols: list[str] | tuple[str, ...],
    tones: list[int] | tuple[int, ...],
    word_intervals: list[tuple[float, float, str]],
    phone_intervals: list[tuple[float, float, str]],
    total_frames: int,
    hop: int = 256,
    sample_rate: int = 24000,
    trim_offset_sec: float = 0.0,
    min_pause_frames: int = 5,
) -> tuple[list[int], dict]:
    """Map MFA words+phones intervals directly onto exact M0 zh-l1-1 token frame durations.

    Every phone token gets >= 1 frame, durations are monotonic and sum exactly to `total_frames`.
    """
    syllables = extract_syllables(symbols, tones)
    if not syllables:
        raise ValueError("no pronounceable syllables in symbols")
    non_empty_words = [(a, b, w) for a, b, w in word_intervals if w and w not in ("sil", "sp", "spn")]
    if len(non_empty_words) != len(syllables):
        raise ValueError(f"MFA word count {len(non_empty_words)} != M0 syllable count {len(syllables)}")
    for idx, ((_, _, w), syl) in enumerate(zip(non_empty_words, syllables)):
        if w != syl.mfa_word:
            raise ValueError(f"MFA word[{idx}]={w!r} != M0 syllable {syl.mfa_word!r}")

    # Collect exact (token_idx, start_sec, end_sec) for every phone token in M0 symbols
    phone_spans: list[tuple[int, float, float]] = []
    eps = 1e-4
    for (w0, w1, _), syl in zip(non_empty_words, syllables):
        s0 = w0 - trim_offset_sec
        s1 = w1 - trim_offset_sec
        if len(syl.token_indices) == 1:
            phone_spans.append((syl.token_indices[0], s0, s1))
        else:
            ini_idx, fin_idx = syl.token_indices
            inner = [
                (p0 - trim_offset_sec, p1 - trim_offset_sec, ph)
                for p0, p1, ph in phone_intervals
                if p0 >= w0 - eps and p1 <= w1 + eps and ph not in ("", "sil", "sp", "spn")
            ]
            if len(inner) >= 2:
                split_t = inner[0][1]
            else:
                split_t = s0 + 0.35 * (s1 - s0)
            split_t = max(s0, min(s1, split_t))
            phone_spans.append((ini_idx, s0, split_t))
            phone_spans.append((fin_idx, split_t, s1))

    n_phones = len(phone_spans)
    if total_frames < n_phones + 2:
        raise ValueError(f"audio too short ({total_frames} frames) for {n_phones} phone tokens")

    frame_sec = hop / sample_rate
    # Protected center frame per phone (ensures every phone keeps >= 1 frame, reserving frame 0 for <bos> and last for <eos> when leading/trailing silence exists)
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
    # Assign leading silence to <bos> (0)
    token[: starts[0]] = 0
    # Assign each phone span
    for k in range(n_phones):
        tok_id = phone_spans[k][0]
        end_f = starts[k + 1] if k + 1 < n_phones else min(total_frames, max(keep[k] + 1, trail_start_frame))
        token[starts[k] : end_f] = tok_id
    # Assign trailing silence to <eos> (len(symbols) - 1)
    last_phone_end = min(total_frames, max(keep[-1] + 1, trail_start_frame))
    if last_phone_end < total_frames:
        token[last_phone_end:] = len(symbols) - 1
    else:
        token[keep[-1] + 1 :] = phone_spans[-1][0]

    # Assign interior pauses between consecutive phones when a non-phone token lies between them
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
            carrier = _pause_carrier(symbols, range(left_tok + 1, right_tok))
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
        "n_syllables": len(syllables),
        "n_phones": n_phones,
        "max_phone_frames": int(phone_frames.max()),
        "phones_per_second": round(n_phones / speech_sec, 2),
        "speech_ratio": round(speech_frames / total_frames, 4),
    }
    return durations.tolist(), qc


def vowel_voiced_ratio(symbols, durations, voiced_mask) -> float | None:
    """Share of interior final/vowel frames voiced by torchfcpe."""
    ends = np.cumsum(durations)
    starts = ends - np.asarray(durations)
    total = hits = 0
    for sym, a, b in zip(symbols, starts, ends):
        if sym in VOWEL_SET and b - a >= 3:
            total += int(b - a - 2)
            hits += float(np.sum(voiced_mask[a + 1 : b - 1] > 0.5))
    return round(hits / total, 4) if total else None
