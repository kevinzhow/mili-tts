"""Unit tests for MiliTTS zh-l1-1 model, add-voice extensibility, and multi/single-voice Q8_0 GGUF export."""
from pathlib import Path

import numpy as np
import torch

from mili_tts.mili_tts_zh.config import Config, load as load_ckpt, save as save_ckpt
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint, read_gguf
from mili_tts.mili_tts_zh.infer import utterance
from mili_tts.mili_tts_zh.losses import TrainingSystem
from mili_tts.mili_tts_zh.model import MiliTTS
from mili_tts.mili_tts_zh.text import SYMBOL_TO_ID
from mili_tts.mili_tts_zh.train import added_voices, load_with_new_voices, parse_anchor_voices
from mili_tts.mili_tts_zh.voice import nearest_speaker_indices, slice_single_voice


def _identity(name="mili-tts-zh-test"):
    return {
        "name": name,
        "version": "1.0.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "apache2-v1"},
        "data": [{"name": "AISHELL-3", "license": "Apache-2.0"}],
    }


def test_checkpoint_and_gguf_multi_and_single_voice_roundtrip(tmp_path):
    cfg = Config(voices=("spk_a", "spk_b"), phase_noise=(0.3, 0.5))
    model = MiliTTS(cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    save_ckpt(ckpt_dir, model, _identity(), step=5)

    loaded_cfg, card, weights = load_ckpt(ckpt_dir)
    assert loaded_cfg == cfg
    assert card["input"]["layout"] == "zh-l1-1"
    assert card["input"]["devoice"] == "none"
    assert card["input"]["pitch_values"] == 6
    assert len(card["input"]["symbols"]) == 72
    assert weights["tokens.weight"].shape == (72, cfg.channels)
    assert weights["stress.weight"].shape == (6, cfg.channels)

    # Multi-voice Q8_0 GGUF
    multi_gguf = tmp_path / "multi_q8.gguf"
    info_multi = convert_checkpoint(ckpt_dir, multi_gguf, weights="q8")
    keys, tensors = read_gguf(multi_gguf)
    assert keys["chibi-tts.voices"] == ["spk_a", "spk_b"]
    assert keys["chibi-tts.harmonic_limit"] == np.float32(0.47)
    assert keys["chibi-tts.synth_fft"] == 512
    assert keys["chibi-tts.noise_fft"] == 256
    assert tensors["voices.weight"][0] == [2, cfg.channels]
    assert info_multi["tensors"] == len(weights)

    # Single-voice standalone Q8_0 GGUF (~4.8 MiB)
    single_gguf = tmp_path / "spk_b_q8.gguf"
    info_single = convert_checkpoint(ckpt_dir, single_gguf, weights="q8", voice="spk_b")
    s_keys, s_tensors = read_gguf(single_gguf)
    assert s_keys["chibi-tts.voices"] == ["spk_b"]
    assert s_keys["chibi-tts.phase_noise"] == [np.float32(0.5)]
    assert s_tensors["voices.weight"][0] == [1, cfg.channels]
    assert s_tensors["frame_voices.weight"][0] == [1, cfg.channels]
    assert 4.0 * 1024 * 1024 < info_single["bytes"] < 5.5 * 1024 * 1024

    # Single-voice PyTorch model slice matches voice index 1
    sliced = slice_single_voice(model, "spk_b")
    assert torch.equal(sliced.voices.weight[0], model.voices.weight[1])
    assert torch.equal(sliced.frame_voices.weight[0], model.frame_voices.weight[1])


def test_gguf_multi_voice_duo_slicing_roundtrip(tmp_path):
    cfg = Config(voices=("SSB0001", "SSB0002", "suqing", "luchuan"), phase_noise=(0.0, 0.0, 0.4, 0.8))
    model = MiliTTS(cfg).eval()
    with torch.no_grad():
        for i in range(4):
            model.voices.weight[i].fill_(float(i + 1))
            model.frame_voices.weight[i].fill_(float(10 + i))
    ckpt_dir = tmp_path / "ckpt_duo"
    save_ckpt(ckpt_dir, model, _identity(name="mili-tts-zh"), step=70000)

    duo_gguf = tmp_path / "mili_tts_zh_duo_q8_0.gguf"
    info = convert_checkpoint(ckpt_dir, duo_gguf, weights="q8", voices=["suqing", "luchuan"])
    keys, tensors = read_gguf(duo_gguf)
    assert keys["general.name"] == "mili-tts-zh-duo"
    assert keys["general.license"] == "Apache-2.0"
    assert keys["chibi-tts.voices"] == ["suqing", "luchuan"]
    assert np.allclose(keys["chibi-tts.phase_noise"], [0.4, 0.8], atol=1e-6)
    assert tensors["voices.weight"][0] == [2, cfg.channels]
    assert tensors["frame_voices.weight"][0] == [2, cfg.channels]
    vw = np.frombuffer(tensors["voices.weight"][2], dtype="<f4").reshape(2, cfg.channels)
    fvw = np.frombuffer(tensors["frame_voices.weight"][2], dtype="<f4").reshape(2, cfg.channels)
    assert np.allclose(vw[0], 3.0) and np.allclose(vw[1], 4.0)
    assert np.allclose(fvw[0], 12.0) and np.allclose(fvw[1], 13.0)
    assert info["name"] == "mili-tts-zh-duo"
    assert info["voices"] == ["suqing", "luchuan"]


def test_add_voice_mean_and_anchor_initialization():
    old_cfg = Config(voices=("v0", "v1", "v2", "v3"))
    new_cfg = Config(voices=("v0", "v1", "v2", "v3", "suqing", "luchuan"))
    assert added_voices(old_cfg, new_cfg) == ["suqing", "luchuan"]

    old_sys = TrainingSystem(old_cfg)
    with torch.no_grad():
        for i, val in enumerate((1.0, 3.0, 5.0, 7.0)):
            old_sys.model.voices.weight[i].fill_(val)
            old_sys.model.frame_voices.weight[i].fill_(val * 10.0)

    # Mean init over all 4 base voices -> 4.0
    sys_mean = TrainingSystem(new_cfg)
    load_with_new_voices(sys_mean, old_sys.state_dict(), len(old_cfg.voices))
    assert torch.allclose(sys_mean.model.voices.weight[4], torch.full((old_cfg.channels,), 4.0))
    assert torch.allclose(sys_mean.model.voices.weight[5], torch.full((old_cfg.channels,), 4.0))

    # Flat anchor init over [v0, v1] -> 2.0 for both appended voices
    sys_flat = TrainingSystem(new_cfg)
    flat_idxs = parse_anchor_voices("v0,v1", old_cfg.voices, ["suqing", "luchuan"])
    load_with_new_voices(sys_flat, old_sys.state_dict(), len(old_cfg.voices), anchor_indices=flat_idxs)
    assert torch.allclose(sys_flat.model.voices.weight[4], torch.full((old_cfg.channels,), 2.0))
    assert torch.allclose(sys_flat.model.voices.weight[5], torch.full((old_cfg.channels,), 2.0))

    # Per-voice anchor init: suqing=[v0,v1]->2.0, luchuan=[v2,v3]->6.0 in BOTH voice tables
    sys_per = TrainingSystem(new_cfg)
    per_idxs = parse_anchor_voices("suqing=v0,v1;luchuan=v2,v3", old_cfg.voices, ["suqing", "luchuan"])
    assert per_idxs == [[0, 1], [2, 3]]
    load_with_new_voices(sys_per, old_sys.state_dict(), len(old_cfg.voices), anchor_indices=per_idxs)
    assert torch.allclose(sys_per.model.voices.weight[4], torch.full((old_cfg.channels,), 2.0))
    assert torch.allclose(sys_per.model.voices.weight[5], torch.full((old_cfg.channels,), 6.0))
    assert torch.allclose(sys_per.model.frame_voices.weight[4], torch.full((old_cfg.channels,), 20.0))
    assert torch.allclose(sys_per.model.frame_voices.weight[5], torch.full((old_cfg.channels,), 60.0))

    # Nearest speaker lookup by cosine similarity
    embs = {"v0": np.array([1.0, 0.0]), "v1": np.array([0.8, 0.6]), "v2": np.array([0.0, 1.0])}
    assert nearest_speaker_indices(embs, np.array([0.9, 0.4]), top_k=2) == ["v1", "v0"]


def test_utterance_synthesis_cpu_finite():
    cfg = Config(voices=("spk1",))
    model = MiliTTS(cfg).eval()
    syms = ["<bos>", "n", "i", ",", "h", "ao", "<eos>"]
    ids = [SYMBOL_TO_ID[s] for s in syms]
    stress = [0, 0, 2, 0, 0, 3, 0]
    wave, out = utterance(model, ids, stress, "spk1", seed=42)
    assert wave.ndim == 1 and wave.numel() >= cfg.hop
    assert torch.isfinite(wave).all()
    assert float(wave.abs().max()) > 0.0
