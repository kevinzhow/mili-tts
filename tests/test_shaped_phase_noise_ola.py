"""Unit tests for optional frequency-shaped phase-noise and smooth OLA gain GGUF metadata."""
import math

import numpy as np
import pytest
import torch

from mili_tts.mili_tts_zh.config import Config, load as load_ckpt, save as save_ckpt
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint, read_gguf
from mili_tts.mili_tts_zh.infer import (
    eval_ola_gain_curve_lin,
    eval_phase_noise_curve,
    synthesize,
    utterance,
)
from mili_tts.mili_tts_zh.model import MiliTTS
from mili_tts.mili_tts_zh.text import SYMBOL_TO_ID


def _identity(name="mili-tts-zh-shaped-test"):
    return {
        "name": name,
        "version": "1.0.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "apache2-v1"},
        "data": [{"name": "AISHELL-3", "license": "Apache-2.0"}],
    }


def test_legacy_config_omits_optional_profile_keys_in_dict_and_gguf(tmp_path):
    cfg = Config(voices=("spk_a",), phase_noise=(0.6,))
    d = cfg.to_dict()
    for k in ("phase_noise_profile_hz", "phase_noise_profile_val", "ola_gain_profile_hz", "ola_gain_profile_db"):
        assert k not in d

    model = MiliTTS(cfg).eval()
    ckpt_dir = tmp_path / "legacy_ckpt"
    save_ckpt(ckpt_dir, model, _identity(), step=1)
    loaded_cfg, _, _ = load_ckpt(ckpt_dir)
    assert loaded_cfg == cfg

    gguf_path = tmp_path / "legacy.gguf"
    convert_checkpoint(ckpt_dir, gguf_path, weights="q8")
    keys, _ = read_gguf(gguf_path)
    for k in ("phase_noise_profile_hz", "phase_noise_profile_val", "ola_gain_profile_hz", "ola_gain_profile_db"):
        assert f"chibi-tts.{k}" not in keys


def test_shaped_profiles_roundtrip_and_match_reference_bins(tmp_path):
    pn_hz = (0.0, 500.0, 1000.0, 2500.0, 5000.0, 6500.0, 12000.0)
    pn_val = (0.0, 0.0, 1.5, 1.5, 1.1, 0.35, 0.35)
    ola_hz = (700.0, 1100.0, 5000.0, 6500.0)
    ola_db = (0.0, 2.2, 2.2, 0.0)

    cfg = Config(
        voices=("spk_a",),
        phase_noise=(0.6,),
        phase_noise_profile_hz=pn_hz,
        phase_noise_profile_val=pn_val,
        ola_gain_profile_hz=ola_hz,
        ola_gain_profile_db=ola_db,
    )
    bins = cfg.synth_fft // 2 + 1
    freq_hz = np.arange(bins, dtype=np.float64) * (cfg.sample_rate / cfg.synth_fft)
    want_pn = np.interp(freq_hz, pn_hz, pn_val).astype(np.float32)
    got_pn = eval_phase_noise_curve(pn_hz, pn_val, bins, cfg.sample_rate, cfg.synth_fft).numpy()
    assert np.allclose(got_pn, want_pn, atol=1e-6)

    want_db = np.zeros_like(freq_hz)
    for i, f in enumerate(freq_hz):
        if f <= 700.0:
            want_db[i] = 0.0
        elif f < 1100.0:
            want_db[i] = 2.2 * 0.5 * (1.0 - math.cos(math.pi * (f - 700.0) / 400.0))
        elif f <= 5000.0:
            want_db[i] = 2.2
        elif f < 6500.0:
            want_db[i] = 2.2 * 0.5 * (1.0 + math.cos(math.pi * (f - 5000.0) / 1500.0))
        else:
            want_db[i] = 0.0
    want_lin = np.power(10.0, want_db.astype(np.float32) / 20.0)
    got_lin = eval_ola_gain_curve_lin(ola_hz, ola_db, bins, cfg.sample_rate, cfg.synth_fft).numpy()
    assert np.allclose(got_lin, want_lin, atol=1e-6)

    model = MiliTTS(cfg).eval()
    ckpt_dir = tmp_path / "shaped_ckpt"
    save_ckpt(ckpt_dir, model, _identity(), step=1)
    loaded_cfg, _, _ = load_ckpt(ckpt_dir)
    assert loaded_cfg == cfg

    gguf_path = tmp_path / "shaped.gguf"
    convert_checkpoint(ckpt_dir, gguf_path, weights="q8")
    keys, _ = read_gguf(gguf_path)
    assert np.allclose(keys["chibi-tts.phase_noise_profile_hz"], pn_hz, atol=1e-6)
    assert np.allclose(keys["chibi-tts.phase_noise_profile_val"], pn_val, atol=1e-6)
    assert np.allclose(keys["chibi-tts.ola_gain_profile_hz"], ola_hz, atol=1e-6)
    assert np.allclose(keys["chibi-tts.ola_gain_profile_db"], ola_db, atol=1e-6)

    # Verify synthesis runs cleanly with finite non-zero output
    syms = ["<bos>", "n", "i", ",", "h", "ao", "<eos>"]
    ids = [SYMBOL_TO_ID[s] for s in syms]
    stress = [0, 0, 2, 0, 0, 3, 0]
    wave, out = utterance(model, ids, stress, "spk_a", seed=7)
    assert torch.isfinite(wave).all()
    assert float(wave.abs().max()) > 0.0
    assert out["harmonic_gain"] is not None


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"phase_noise_profile_hz": (0.0, 1000.0)}, "provided together"),
        ({"ola_gain_profile_db": (0.0, 1.0)}, "provided together"),
        ({"phase_noise_profile_hz": (0.0,), "phase_noise_profile_val": (0.5,)}, "at least 2"),
        ({"phase_noise_profile_hz": (0.0, 1000.0, 2000.0), "phase_noise_profile_val": (0.0, 1.0)}, "knots"),
        ({"phase_noise_profile_hz": (0.0, 1000.0, 1000.0), "phase_noise_profile_val": (0.0, 1.0, 1.0)}, "strictly increasing"),
        ({"ola_gain_profile_hz": (-1.0, 1000.0), "ola_gain_profile_db": (0.0, 1.0)}, ">= 0"),
        ({"phase_noise_profile_hz": (0.0, 1000.0), "phase_noise_profile_val": (0.0, -0.2)}, ">= 0"),
        ({"ola_gain_profile_hz": (0.0, 1000.0), "ola_gain_profile_db": (0.0, float("nan"))}, "finite"),
        ({"ola_gain_profile_hz": (0.0, 1000.0), "ola_gain_profile_db": (0.0, 80.0)}, "exceeds"),
    ],
)
def test_malformed_profiles_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Config(voices=("spk_a",), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"phase_noise_profile_hz": (0.0, 1000.0), "phase_noise_profile_val": (0.0, 0.5)},
        {"ola_gain_profile_hz": (700.0, 1100.0), "ola_gain_profile_db": (0.0, 2.0)},
    ],
)
def test_multi_voice_rejects_global_profiles(kwargs):
    with pytest.raises(ValueError, match="single-voice"):
        Config(voices=("spk_a", "spk_b"), **kwargs)


def test_synthesize_rejects_phase_noise_override_when_profile_active():
    cfg = Config(
        voices=("spk_a",),
        phase_noise=(0.6,),
        phase_noise_profile_hz=(0.0, 1000.0, 6000.0),
        phase_noise_profile_val=(0.0, 1.0, 0.5),
    )
    model = MiliTTS(cfg).eval()
    syms = ["<bos>", "n", "i", "<eos>"]
    ids = torch.tensor([[SYMBOL_TO_ID[s] for s in syms]])
    stress = torch.tensor([[0, 0, 2, 0]])
    voices = torch.tensor([0])
    lengths = torch.tensor([len(syms)])
    with pytest.raises(ValueError, match="phase_noise_profile_hz"):
        synthesize(model, ids, stress, voices, lengths, phase_noise=(0.2,))
