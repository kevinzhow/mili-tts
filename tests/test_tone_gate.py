"""Failing-first unit and mutant-inversion tests for tone_gate.py."""
import numpy as np
import pytest

from mili_tts.mili_tts_zh.tone_gate import (
    ToneGateConfig,
    check_utterance_tones,
    check_utterance_tones_from_mfa,
    f0_from_prosody,
)


def _make_contour_utterance(syllable_specs, base_hz: float = 220.0):
    """Build synthetic (symbols, tones, durations, f0_hz) from [(tone, f0_curve_st), ...]."""
    symbols = ["<bos>"]
    tones = [0]
    durations = [4]
    f0_parts = [np.zeros(4, dtype=np.float32)]

    for tone, st_curve in syllable_specs:
        # Initial consonant (unvoiced, 3 frames) + voiced final
        symbols.extend(["m", "a"])
        tones.extend([0, tone])
        durations.extend([3, len(st_curve)])
        f0_parts.append(np.zeros(3, dtype=np.float32))
        curve = np.asarray(st_curve, dtype=np.float32)
        hz = np.where(np.isfinite(curve), base_hz * (2.0 ** (curve / 12.0)), 0.0).astype(np.float32)
        f0_parts.append(hz)

    symbols.append("<eos>")
    tones.append(0)
    durations.append(4)
    f0_parts.append(np.zeros(4, dtype=np.float32))
    return symbols, tones, durations, np.concatenate(f0_parts)


def test_clean_four_tones_pass():
    specs = [
        (1, np.full(14, 3.0)),                      # T1: high flat
        (2, np.linspace(-2.0, 3.5, 14)),            # T2: rising
        (3, np.array([-2.0, -3.5, -4.5, -5.0, -5.2, -4.8, -4.2, -3.8, -3.2, -2.5, -2.0, -1.5])),  # T3: low/dipping
        (4, np.linspace(4.0, -3.0, 14)),            # T4: falling
        (1, np.full(14, 2.8)),                      # T1: high flat
        (4, np.linspace(3.5, -2.8, 14)),            # T4: falling
    ]
    symbols, tones, durations, f0_hz = _make_contour_utterance(specs)
    res = check_utterance_tones(symbols, tones, durations, f0_hz)
    assert res.passed is True
    assert res.checked_syllables == 6
    assert res.skipped_syllables == 0
    assert res.flagged_syllables == ()
    assert res.inversion_rate == 0.0


def test_neutral_short_and_unvoiced_syllables_are_skipped_cleanly():
    specs = [
        (1, np.full(14, 2.5)),
        (5, np.linspace(4.0, -5.0, 14)),            # T5 neutral: wild contour must be skipped
        (2, np.linspace(4.0, -4.0, 4)),             # Too short (< min_voiced_frames): must be skipped
        (4, np.full(14, np.nan)),                   # Unvoiced: must be skipped
        (4, np.linspace(3.5, -3.0, 14)),
    ]
    symbols, tones, durations, f0_hz = _make_contour_utterance(specs)
    res = check_utterance_tones(symbols, tones, durations, f0_hz)
    assert res.passed is True
    assert res.checked_syllables == 2
    assert res.skipped_syllables == 3
    assert res.flagged_syllables == ()


@pytest.mark.parametrize(
    "label_tone,curve,expected_kind",
    [
        (2, np.linspace(4.0, -3.5, 14), "t2_falling"),
        (4, np.linspace(-2.5, 4.0, 14), "t4_rising"),
        (1, np.linspace(4.0, -4.0, 14), "t1_falling"),
        (1, np.full(14, -4.5), "t1_low"),
        (3, np.full(14, 4.0), "t3_high"),
    ],
)
def test_mutant_tone_inversions_are_flagged(label_tone, curve, expected_kind):
    # Anchor utterance median near 0 st with balanced T1/T2/T3/T4 context plus two inverted syllables
    specs = [
        (1, np.full(14, 2.5)),
        (2, np.linspace(-2.0, 2.0, 14)),
        (3, np.full(14, -3.0)),
        (4, np.linspace(3.0, -2.5, 14)),
        (1, np.full(14, 1.5)),
        (2, np.linspace(-1.5, 1.5, 14)),
        (3, np.full(14, -2.5)),
        (4, np.linspace(2.5, -2.0, 14)),
        (label_tone, curve),
        (label_tone, curve),
    ]
    symbols, tones, durations, f0_hz = _make_contour_utterance(specs)
    res = check_utterance_tones(symbols, tones, durations, f0_hz)
    assert res.passed is False
    flagged_kinds = [f.reason for f in res.flagged_syllables]
    assert expected_kind in flagged_kinds
    assert res.reasons


def test_prosody_tensor_and_mfa_interface():
    specs = [
        (1, np.full(14, 3.0)),
        (2, np.linspace(-2.0, 3.5, 14)),
        (4, np.linspace(4.0, -3.0, 14)),
    ]
    symbols, tones, durations, f0_hz = _make_contour_utterance(specs, base_hz=200.0)
    voiced = (f0_hz > 0).astype(np.float32)
    pitch = np.where(voiced > 0.5, np.log(np.maximum(f0_hz, 1.0) / 200.0), 0.0).astype(np.float32)
    prosody = np.stack([pitch, voiced, np.zeros_like(pitch)], axis=-1)

    recovered = f0_from_prosody(prosody, pitch_reference_hz=200.0)
    assert np.allclose(recovered, f0_hz, atol=1e-3)

    # Also test MFA word-interval wrapper
    hop, sr = 256, 24000
    frame_sec = hop / sr
    word_intervals = []
    phone_intervals = []
    cur = 4
    for idx, (tone, _) in enumerate(specs):
        w0 = cur * frame_sec
        split_t = (cur + 3) * frame_sec
        w1 = (cur + 17) * frame_sec
        word_intervals.append((w0, w1, f"m_a_{tone}"))
        phone_intervals.append((w0, split_t, "m"))
        phone_intervals.append((split_t, w1, "a"))
        cur += 17

    res = check_utterance_tones_from_mfa(
        symbols=symbols,
        tones=tones,
        word_intervals=word_intervals,
        phone_intervals=phone_intervals,
        f0_hz=recovered,
        hop=hop,
        sample_rate=sr,
        config=ToneGateConfig(),
    )
    assert res.passed is True
    assert res.checked_syllables == 3
