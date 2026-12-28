"""24 kHz audio feature extraction (waveform, log-mel, torchfcpe F0, voicing, energy)."""
import math

import numpy as np
import torch

_FCPE_MODELS: dict[str, object] = {}


def fcpe_f0(wave, frames, c, device: str | None = None):
    """F0 per acoustic frame from torchfcpe (50..1100 Hz), 0.0 where unvoiced."""
    import soxr
    import torchfcpe

    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = _FCPE_MODELS.get(resolved)
    if model is None:
        model = torchfcpe.spawn_bundled_infer_model(device=resolved)
        _FCPE_MODELS[resolved] = model
    audio = soxr.resample(wave.astype(np.float32), c.sample_rate, 16000, quality="HQ")
    peak = float(np.abs(audio).max())
    if peak > 1.0:
        audio = audio / peak
    with torch.no_grad():
        f0 = model.infer(
            torch.from_numpy(audio)[None, :, None].to(resolved),
            sr=16000,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=c.f0_min,
            f0_max=c.f0_max,
            interp_uv=False,
            output_interp_target_length=frames,
        )
    f0 = f0.reshape(-1).float().cpu().numpy()[:frames]
    return np.where(np.isfinite(f0) & (f0 > 0), f0, 0.0)


def trim_edges_with_offset(wave, config):
    """Trim silence before and after speech to edge_lead/edge_trail; return (trimmed_wave, start_sample)."""
    c = config
    hops = len(wave) // c.hop
    if hops < 1:
        return wave, 0
    rms = np.sqrt(np.mean(np.square(wave[: hops * c.hop].reshape(hops, c.hop), dtype=np.float64), axis=1))
    level = 20 * np.log10(np.maximum(rms, 1e-10))
    loud = np.nonzero(level > level.max() - c.edge_threshold_db)[0]
    if loud.size == 0:
        return wave, 0
    start = max(0, int(loud[0]) * c.hop - round(c.edge_lead * c.sample_rate))
    end = min(len(wave), (int(loud[-1]) + 1) * c.hop + round(c.edge_trail * c.sample_rate))
    return wave[start:end], start


def trim_edges(wave, config):
    trimmed, _ = trim_edges_with_offset(wave, config)
    return trimmed


def extract(wave, config, device: str | None = None):
    import librosa

    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave) / c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames * c.hop - len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum) ** 2, 1e-5)).T
    f0 = fcpe_f0(wave, frames, c, device=device)
    voiced = f0 > 0
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=c.pitch_reference_hz), 1.0) / c.pitch_reference_hz), 0.0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {
        "wave": torch.from_numpy(wave),
        "mel": torch.from_numpy(mel.astype(np.float32)),
        "prosody": torch.from_numpy(prosody.astype(np.float32)),
    }
