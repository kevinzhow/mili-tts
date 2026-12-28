"""Independent torchfcpe F0 Tone Contour QC Gate for Mandarin zh-l1-1 utterances.

Catches "right Hanzi, wrong tone" teacher synthesis errors by comparing extracted torchfcpe F0
contours inside MFA-aligned syllable final boundaries against expected Mandarin lexical tone
shapes (Tone 1 high flat, Tone 2 rising, Tone 3 low/dipping, Tone 4 falling). Short, unvoiced,
and neutral-tone (Tone 5) syllables are skipped cleanly; only confident clear inversions are
flagged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np

from .mfa_zh import extract_syllables, map_mfa_to_durations


@dataclass(frozen=True)
class ToneGateConfig:
    """Thresholds for confident clear Mandarin tone inversion detection (in semitones)."""

    min_voiced_frames: int = 6
    min_voiced_ratio: float = 0.50
    edge_trim_fraction: float = 0.12
    min_utterance_voiced_frames: int = 12

    # Tone 1 (high level 55): flag steep fall (looks like T4), steep rise (T2), or very low (T3)
    t1_max_fall_slope: float = -1.3
    t1_max_fall_delta: float = -1.0
    t1_max_rise_slope: float = 3.8
    t1_max_rise_delta: float = 2.8
    t1_min_mean_st: float = -2.8

    # Tone 2 (low-starting rising 35): flag confident clear fall or high-falling (looks like T4)
    t2_max_fall_slope: float = -1.8
    t2_max_fall_delta: float = -1.4
    t2_high_fall_slope: float = -0.8
    t2_high_fall_mean_st: float = 1.8

    # Tone 3 (low / half-third 21 / dipping 214): flag clearly high (looks like T1/T2)
    t3_max_min_st: float = 0.2
    t3_max_mean_st: float = 1.2

    # Tone 4 (high-starting falling 51): flag confident clear rise or low-rising (looks like T2)
    t4_max_rise_slope: float = 1.4
    t4_max_rise_delta: float = 1.1
    t4_low_rise_slope: float = 0.6
    t4_low_rise_mean_st: float = -1.8

    # Utterance-level rejection policy: reject if >= max_flagged_syllables AND >= max_inversion_rate
    max_flagged_syllables: int = 2
    max_inversion_rate: float = 0.16


@dataclass(frozen=True)
class SyllableToneVerdict:
    syllable_index: int
    mfa_word: str
    tone: int
    start_frame: int
    end_frame: int
    n_voiced: int
    voiced_ratio: float
    slope_st: float
    delta_st: float
    mean_st: float
    min_st: float
    max_st: float
    reason: str | None = None

    @property
    def flagged(self) -> bool:
        return self.reason is not None


@dataclass(frozen=True)
class ToneGateResult:
    passed: bool
    checked_syllables: int
    skipped_syllables: int
    flagged_syllables: tuple[SyllableToneVerdict, ...]
    inversion_rate: float
    reasons: tuple[str, ...]
    utterance_median_hz: float

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checked_syllables": self.checked_syllables,
            "skipped_syllables": self.skipped_syllables,
            "n_flagged": len(self.flagged_syllables),
            "inversion_rate": self.inversion_rate,
            "reasons": list(self.reasons),
            "utterance_median_hz": self.utterance_median_hz,
            "flagged_syllables": [asdict(v) for v in self.flagged_syllables],
        }


def f0_from_prosody(prosody, pitch_reference_hz: float = 200.0) -> np.ndarray:
    """Recover linear F0 in Hz (0.0 where unvoiced) from a (T, 3) prosody tensor/array."""
    arr = np.asarray(prosody, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected (T, >=2) prosody array, got {arr.shape}")
    pitch = arr[:, 0]
    voiced = arr[:, 1] > 0.5
    f0 = np.where(voiced, float(pitch_reference_hz) * np.exp(pitch), 0.0)
    return np.where(np.isfinite(f0) & (f0 > 0.0), f0, 0.0).astype(np.float32)


def extract_f0_hz(wave, config, frames: int | None = None, device: str | None = None) -> np.ndarray:
    """Extract torchfcpe F0 in Hz at acoustic frame rate."""
    from .audio import fcpe_f0

    arr = np.asarray(wave, dtype=np.float32)
    n_frames = frames if frames is not None else math.ceil(len(arr) / config.hop)
    return fcpe_f0(arr, n_frames, config, device=device)


def _contour_stats(voiced_st: np.ndarray, edge_trim_fraction: float) -> tuple[float, float, float, float, float]:
    """Compute (slope_st, delta_st, mean_st, min_st, max_st) on an interior-trimmed voiced contour."""
    n = len(voiced_st)
    trim = int(round(n * edge_trim_fraction))
    if n - 2 * trim >= 4:
        core = voiced_st[trim : n - trim]
    else:
        core = voiced_st

    m = len(core)
    t = np.linspace(0.0, 1.0, m, dtype=np.float64)
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    slope_st = float(np.dot(t_centered, core - core.mean()) / denom) if denom > 1e-12 else 0.0

    third = max(1, m // 3)
    delta_st = float(core[-third:].mean() - core[:third].mean())
    mean_st = float(core.mean())
    min_st = float(core.min())
    max_st = float(core.max())
    return slope_st, delta_st, mean_st, min_st, max_st


def _classify_inversion(
    tone: int,
    slope_st: float,
    delta_st: float,
    mean_st: float,
    min_st: float,
    cfg: ToneGateConfig,
) -> str | None:
    """Return an inversion reason string only for confident clear contour mismatches."""
    if tone == 1:
        if slope_st <= cfg.t1_max_fall_slope and delta_st <= cfg.t1_max_fall_delta:
            return "t1_falling"
        if slope_st >= cfg.t1_max_rise_slope and delta_st >= cfg.t1_max_rise_delta:
            return "t1_rising"
        if mean_st <= cfg.t1_min_mean_st:
            return "t1_low"
        return None
    if tone == 2:
        if slope_st <= cfg.t2_max_fall_slope and delta_st <= cfg.t2_max_fall_delta:
            return "t2_falling"
        if slope_st <= cfg.t2_high_fall_slope and mean_st >= cfg.t2_high_fall_mean_st:
            return "t2_high_falling"
        return None
    if tone == 3:
        if min_st >= cfg.t3_max_min_st and mean_st >= cfg.t3_max_mean_st:
            return "t3_high"
        return None
    if tone == 4:
        if slope_st >= cfg.t4_max_rise_slope and delta_st >= cfg.t4_max_rise_delta:
            return "t4_rising"
        if slope_st >= cfg.t4_low_rise_slope and mean_st <= cfg.t4_low_rise_mean_st:
            return "t4_low_rising"
        return None
    return None


def check_utterance_tones(
    symbols: Sequence[str],
    tones: Sequence[int],
    durations: Sequence[int],
    f0_hz: np.ndarray,
    config: ToneGateConfig = ToneGateConfig(),
) -> ToneGateResult:
    """Evaluate syllable F0 contours against M0 lexical tones using frame durations."""
    if len(symbols) != len(tones) or len(symbols) != len(durations):
        raise ValueError("symbols, tones, and durations must have identical length")
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    total_dur = int(sum(int(d) for d in durations))
    if len(f0) < total_dur:
        raise ValueError(f"f0_hz length {len(f0)} < total durations {total_dur}")

    voiced_all = f0[:total_dur]
    voiced_pos = voiced_all[np.isfinite(voiced_all) & (voiced_all > 0.0)]
    if voiced_pos.size < config.min_utterance_voiced_frames:
        return ToneGateResult(
            passed=True,
            checked_syllables=0,
            skipped_syllables=len(extract_syllables(list(symbols), list(tones))),
            flagged_syllables=(),
            inversion_rate=0.0,
            reasons=(),
            utterance_median_hz=0.0,
        )

    utt_median_hz = float(np.median(voiced_pos))
    ends = np.cumsum(np.asarray(durations, dtype=np.int64))
    starts = ends - np.asarray(durations, dtype=np.int64)

    syllables = extract_syllables(list(symbols), list(tones))
    checked = 0
    skipped = 0
    flagged: list[SyllableToneVerdict] = []

    for syl_idx, syl in enumerate(syllables):
        if syl.tone not in (1, 2, 3, 4):
            skipped += 1
            continue
        # Measure F0 over the syllabic final (nucleus + coda), avoiding consonant onset transitions.
        final_tok = syl.token_indices[-1]
        a = int(starts[final_tok])
        b = int(ends[final_tok])
        span = f0[a:b]
        if span.size == 0:
            skipped += 1
            continue
        valid = span[np.isfinite(span) & (span > 0.0)]
        voiced_ratio = float(valid.size) / float(span.size)
        if valid.size < config.min_voiced_frames or voiced_ratio < config.min_voiced_ratio:
            skipped += 1
            continue

        voiced_st = 12.0 * np.log2(valid / utt_median_hz)
        slope_st, delta_st, mean_st, min_st, max_st = _contour_stats(voiced_st, config.edge_trim_fraction)
        reason = _classify_inversion(syl.tone, slope_st, delta_st, mean_st, min_st, config)
        checked += 1
        if reason is not None:
            flagged.append(
                SyllableToneVerdict(
                    syllable_index=syl_idx,
                    mfa_word=syl.mfa_word,
                    tone=syl.tone,
                    start_frame=a,
                    end_frame=b,
                    n_voiced=int(valid.size),
                    voiced_ratio=round(voiced_ratio, 4),
                    slope_st=round(slope_st, 3),
                    delta_st=round(delta_st, 3),
                    mean_st=round(mean_st, 3),
                    min_st=round(min_st, 3),
                    max_st=round(max_st, 3),
                    reason=reason,
                )
            )

    inversion_rate = round(len(flagged) / checked, 4) if checked > 0 else 0.0
    failed = (
        checked > 0
        and len(flagged) >= config.max_flagged_syllables
        and inversion_rate >= config.max_inversion_rate
    )
    reasons = (f"tone_inversion:{len(flagged)}/{checked}",) if failed else ()
    return ToneGateResult(
        passed=not failed,
        checked_syllables=checked,
        skipped_syllables=skipped,
        flagged_syllables=tuple(flagged),
        inversion_rate=inversion_rate,
        reasons=reasons,
        utterance_median_hz=round(utt_median_hz, 2),
    )


def check_utterance_tones_from_mfa(
    symbols: Sequence[str],
    tones: Sequence[int],
    word_intervals: list[tuple[float, float, str]],
    phone_intervals: list[tuple[float, float, str]],
    f0_hz: np.ndarray,
    hop: int = 256,
    sample_rate: int = 24000,
    trim_offset_sec: float = 0.0,
    config: ToneGateConfig = ToneGateConfig(),
) -> ToneGateResult:
    """Map MFA word+phone intervals to frame durations and run check_utterance_tones."""
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    durations, _ = map_mfa_to_durations(
        symbols=list(symbols),
        tones=list(tones),
        word_intervals=word_intervals,
        phone_intervals=phone_intervals,
        total_frames=len(f0),
        hop=hop,
        sample_rate=sample_rate,
        trim_offset_sec=trim_offset_sec,
    )
    return check_utterance_tones(symbols, tones, durations, f0, config=config)
