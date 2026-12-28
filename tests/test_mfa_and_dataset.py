"""Unit tests for M0 zh-l1-1 <-> MFA mandarin_mfa v3.0 dictionary and frame-duration mapping."""
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from mili_tts.mili_tts_zh.mfa_zh import (
    build_zh_l1_mfa_dict,
    extract_syllables,
    load_mfa_phone_set,
    map_mfa_to_durations,
    pronunciations_for_syllable,
    vowel_voiced_ratio,
)
from mili_tts.mili_tts_zh.text import FINALS, INITIALS, PHONE_SET, ZhFrontendClient

# Exact phone inventory of Montreal Forced Aligner mandarin_mfa v3.0.
MFA_V3_PHONES = (
    "a", "aj", "aj˥", "aj˥˩", "aj˧", "aj˧˥", "aj˨˩˦", "aj˩",
    "aw", "aw˥", "aw˥˩", "aw˧", "aw˧˥", "aw˨˩˦", "aw˩",
    "a˥", "a˥˩", "a˧", "a˧˥", "a˨˩˦", "a˩",
    "e", "ej", "ej˥", "ej˥˩", "ej˧", "ej˧˥", "ej˨˩˦", "ej˩",
    "e˥", "e˥˩", "e˧", "e˧˥", "e˨˩˦", "e˩",
    "f", "i", "i˥", "i˥˩", "i˧", "i˧˥", "i˨˩˦", "i˩",
    "j", "k", "kʰ", "kʷ", "l", "m", "mʲ",
    "m̩", "m̩˥", "m̩˥˩", "m̩˧", "m̩˧˥", "m̩˨˩˦",
    "n", "n̩˥˩", "n̩˧˥", "n̩˨˩˦",
    "o", "ow", "ow˥", "ow˥˩", "ow˧", "ow˧˥", "ow˨˩˦", "ow˩",
    "o˥", "o˥˩", "o˧", "o˧˥", "o˨˩˦", "o˩",
    "p", "pʰ", "pʲ", "pʷ", "s", "t", "ts", "tsʰ",
    "tɕ", "tɕʰ", "tɕʷ", "tʰ", "tʲ", "tʷ",
    "u", "u˥", "u˥˩", "u˧", "u˧˥", "u˨˩˦", "u˩",
    "w", "x", "xʷ", "y", "y˥", "y˥˩", "y˧", "y˧˥", "y˨˩˦", "y˩",
    "z̩", "z̩˥", "z̩˥˩", "z̩˧", "z̩˧˥", "z̩˨˩˦", "z̩˩",
    "ŋ", "ŋ̍", "ŋ̍˥˩", "ŋ̍˧˥", "ŋ̍˨˩˦",
    "ɕ", "ɕʷ", "ə", "ə˥", "ə˥˩", "ə˧", "ə˧˥", "ə˨˩˦", "ə˩",
    "ɥ", "ɲ", "ɻ", "ʂ", "ʈʂ", "ʈʂʰ", "ʎ", "ʐ",
    "ʐ̩", "ʐ̩˥", "ʐ̩˥˩", "ʐ̩˧", "ʐ̩˧˥", "ʐ̩˨˩˦", "ʐ̩˩", "ʔ",
)


def _make_mfa_zip(tmp_path: Path) -> Path:
    mfa_zip = tmp_path / "mandarin_mfa.zip"
    with zipfile.ZipFile(mfa_zip, "w") as zf:
        zf.writestr("meta.json", json.dumps({"phones": list(MFA_V3_PHONES)}))
    return mfa_zip


def test_mfa_dict_covers_every_initial_final_tone_with_valid_acoustic_phones(tmp_path):
    mfa_zip = _make_mfa_zip(tmp_path)
    mfa_phones = load_mfa_phone_set(mfa_zip)
    dict_path = tmp_path / "zh_l1_mfa.dict"
    n_entries = build_zh_l1_mfa_dict(mfa_zip, dict_path)
    assert n_entries >= len(FINALS) * 5
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == n_entries
    for ln in lines:
        word, pron = ln.split("\t")
        assert all(p in mfa_phones for p in pron.split()), f"invalid phone in {ln}"
    # Verify key Mandarin syllables including apical vowels ir/iz, ü, erhua
    for ini, fin, tone in [
        ("zh", "ir", 1),
        ("r", "ir", 4),
        ("z", "iz", 1),
        ("j", "ü", 4),
        ("n", "i", 3),
        ("d", "e", 5),
        ("", "er", 5),
        ("", "an", 1),
        ("", "ueng", 1),
    ]:
        prons = pronunciations_for_syllable(ini, fin, tone, mfa_phones)
        assert len(prons) >= 1


def test_map_mfa_to_durations_exact_frame_sum_and_pause_assignment():
    fe = ZhFrontendClient()
    res = fe.phonemize_batch(["你好，世界。"])[0]
    syllables = extract_syllables(res.symbols, res.tones)
    assert len(syllables) == 4  # ni2, hao3, shi4, jie4

    # Construct synthetic MFA words + phones intervals with leading silence, comma pause, trailing silence
    words = [
        (0.0, 0.15, ""),
        (0.15, 0.35, syllables[0].mfa_word),
        (0.35, 0.58, syllables[1].mfa_word),
        (0.58, 0.78, ""),  # 200 ms comma pause
        (0.78, 0.98, syllables[2].mfa_word),
        (0.98, 1.25, syllables[3].mfa_word),
        (1.25, 1.45, ""),
    ]
    phones = [
        (0.0, 0.15, ""),
        (0.15, 0.22, "ɲ"),
        (0.22, 0.35, "i˧˥"),
        (0.35, 0.43, "x"),
        (0.43, 0.58, "aw˨˩˦"),
        (0.58, 0.78, ""),
        (0.78, 0.87, "ʂ"),
        (0.87, 0.98, "ʐ̩˥˩"),
        (0.98, 1.07, "tɕ"),
        (1.07, 1.25, "e˥˩"),
        (1.25, 1.45, ""),
    ]
    total_frames = int(round(1.45 * 24000 / 256))
    durations, qc = map_mfa_to_durations(res.symbols, res.tones, words, phones, total_frames=total_frames)
    assert len(durations) == len(res.symbols)
    assert sum(durations) == total_frames
    assert durations[0] > 0  # <bos> gets leading silence
    assert durations[-1] > 0  # <eos> gets trailing silence
    comma_idx = res.symbols.index(",")
    assert durations[comma_idx] >= 5  # ',' gets the 200 ms pause
    for sym, dur in zip(res.symbols, durations):
        if sym in PHONE_SET:
            assert dur >= 1
    assert qc["n_syllables"] == 4

    # Verify trim_offset_sec shifts timestamps cleanly
    trimmed_frames = int(round(1.35 * 24000 / 256))
    d_trim, _ = map_mfa_to_durations(res.symbols, res.tones, words, phones, total_frames=trimmed_frames, trim_offset_sec=0.10)
    assert sum(d_trim) == trimmed_frames
    assert d_trim[0] < durations[0]

    # Verify vowel_voiced_ratio calculation
    voiced = np.ones(total_frames, dtype=np.float32)
    assert vowel_voiced_ratio(res.symbols, durations, voiced) == 1.0


def test_map_mfa_rejects_mismatched_syllable():
    with pytest.raises(ValueError, match="MFA word"):
        map_mfa_to_durations(
            ["<bos>", "n", "i", "<eos>"],
            [0, 0, 3, 0],
            [(0.0, 0.3, "m_a_1")],
            [(0.0, 0.1, "m"), (0.1, 0.3, "a˥")],
            total_frames=40,
        )
