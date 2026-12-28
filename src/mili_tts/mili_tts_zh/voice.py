"""Add-voice speaker extensibility: replay selection, nearest/mean init, phase-noise calibration, and single-voice slicing."""
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import config as checkpoint
from .model import MiliTTS

BANDS = ((80, 1000), (1000, 2500), (2500, 5000), (5000, 9000))
COMPARED = (1, 2)
DEPTHS = tuple(round(0.2 * i, 1) for i in range(11))
TOLERANCE = 0.01


def ordered(rows, key):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{key}:{r.get('text_id', r['id'])}".encode()).hexdigest())


def choose_replay(rows, counts):
    """Balanced replay selection across base speakers, deterministic by clip id."""
    chosen = []
    for split, count in counts.items():
        by_voice = {}
        for row in ordered([r for r in rows if r["split"] == split], "mili-tts-zh"):
            by_voice.setdefault(row["speaker"], []).append(row)
        queues = [by_voice[v] for v in sorted(by_voice)]
        taken = 0
        while taken < count and any(queues):
            for queue in queues:
                if queue and taken < count:
                    chosen.append(queue.pop(0))
                    taken += 1
    return chosen


def nearest_speaker_indices(speaker_embeddings: dict[str, np.ndarray], target_embedding: np.ndarray, top_k: int = 5) -> list[str]:
    """Return top_k base speaker names sorted by cosine similarity to target_embedding."""
    t = np.asarray(target_embedding, dtype=np.float64)
    t_norm = float(np.linalg.norm(t))
    if t_norm <= 1e-12:
        raise ValueError("target speaker embedding has zero norm")
    scored = []
    for name, emb in speaker_embeddings.items():
        e = np.asarray(emb, dtype=np.float64)
        denom = float(np.linalg.norm(e)) * t_norm
        sim = float(np.dot(e, t) / denom) if denom > 1e-12 else -1.0
        scored.append((sim, name))
    scored.sort(reverse=True)
    return [name for _, name in scored[: max(1, top_k)]]


def set_phase_noise(model, depths):
    unknown = set(depths) - set(model.config.voices)
    if unknown:
        raise ValueError(f"unknown voices: {sorted(unknown)}")
    model.config = dataclasses.replace(
        model.config,
        phase_noise=tuple(float(depths.get(name, 0.0)) for name in model.config.voices),
    )
    model.vocoder.config = model.config
    return model


def slice_single_voice(model: MiliTTS, voice: str) -> MiliTTS:
    """Return a standalone 1-voice MiliTTS model sliced from a multi-speaker checkpoint."""
    if voice not in model.config.voices:
        raise ValueError(f"voice {voice!r} not in {model.config.voices}")
    idx = model.config.voices.index(voice)
    new_cfg = dataclasses.replace(
        model.config,
        voices=(voice,),
        phase_noise=(model.config.phase_noise[idx],),
    )
    sliced = MiliTTS(new_cfg)
    state = {}
    for k, v in model.state_dict().items():
        if k in ("voices.weight", "frame_voices.weight"):
            state[k] = v[idx : idx + 1].detach().clone()
        else:
            state[k] = v.detach().clone()
    sliced.load_state_dict(state)
    return sliced.eval()


def export_single_voice_checkpoint(src_folder: Path, dst_folder: Path, voice: str) -> None:
    """Slice one voice out of a multi-speaker checkpoint folder into a standalone checkpoint folder."""
    from .infer import load

    model = load(src_folder, device="cpu")
    sliced = slice_single_voice(model, voice)
    card = dict(model.card)
    card["name"] = f"{card['name']}-{voice}"
    checkpoint.save(dst_folder, sliced, card, card["step"])


def period_sameness(wave, pitch, voiced, sample_rate, hop, reference_hz=200.0, every=2):
    import scipy.signal as signal

    wave = np.asarray(wave, dtype=np.float64)
    out = []
    for low, high in BANDS:
        x = signal.sosfiltfilt(signal.butter(4, (low, high), btype="bandpass", fs=sample_rate, output="sos"), wave)
        values = []
        for t in range(0, len(pitch), every):
            if voiced[t] <= 0:
                continue
            period = int(round(sample_rate / (reference_hz * float(np.exp(pitch[t])))))
            start = t * hop
            if period < 10 or start + 3 * period >= len(x):
                continue
            first = x[start : start + period]
            energy = float(first @ first)
            if energy < 1e-10:
                continue
            lags = range(int(0.92 * period), int(1.08 * period) + 1)
            windows = np.stack([x[start + lag : start + lag + period] for lag in lags])
            norms = np.sqrt(energy * np.einsum("ij,ij->i", windows, windows))
            correlations = np.where(norms > 0, windows @ first / np.where(norms > 0, norms, 1), -1.0)
            values.append(float(correlations.max()))
        out.append(values)
    return out


def choose_phase_noise(measured, compared=COMPARED, tolerance=TOLERANCE):
    teacher, student = measured["teacher"], measured["student"]
    depths = sorted(student)
    for depth in depths:
        if all(student[depth][band] <= teacher[band] + tolerance for band in compared):
            return depth
    return depths[-1]
