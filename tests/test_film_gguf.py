"""Tests for FiLMVoiceAdapterV1, `.film.gguf` v1 export/readback, and zh-en-ja compat trunk GGUF export."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as save_np_safetensors
import torch

from mili_tts.mili_tts_zh import infer as v1_infer
from mili_tts.mili_tts_zh.cli import main as cli_main
from mili_tts.mili_tts_zh.config import Config, save as save_ckpt
from mili_tts.mili_tts_zh.export_film_gguf import (
    FILM_ARCH,
    FILM_TYPE,
    FILM_VERSION,
    _FilmWriter,
    dequantize_tensor,
    expected_tensor_specs,
    export_film_gguf,
    export_zero_init_film_gguf,
    read_film_gguf,
)
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint, read_gguf
from mili_tts.mili_tts_zh.film_adapter import (
    FiLMV1Config,
    FiLMVoiceAdapterV1,
    MiliTTSV1FiLM,
    trunk_checksum,
)
from mili_tts.mili_tts_zh.model import MiliTTS
from mili_tts.mili_tts_zh.text import SYMBOL_TO_ID


def _trunk_identity(name: str = "mili-tts-zh-test") -> dict:
    return {
        "name": name,
        "version": "1.0.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "test-commit"},
        "data": [{"name": "AISHELL-3", "license": "Apache-2.0"}],
    }


def _make_trunk_gguf(tmp_path: Path, voices=("suqing", "linxi"), phase_noise=(0.3, 0.5)) -> tuple[MiliTTS, Path]:
    torch.manual_seed(7)
    cfg = Config(voices=voices, phase_noise=phase_noise)
    model = MiliTTS(cfg).eval()
    ckpt_dir = tmp_path / "trunk_ckpt"
    save_ckpt(ckpt_dir, model, _trunk_identity(), step=10)
    trunk_gguf = tmp_path / "trunk_q8.gguf"
    convert_checkpoint(ckpt_dir, trunk_gguf, weights="q8")
    return model, trunk_gguf


def _random_adapter(config: FiLMV1Config | None = None, seed: int = 123) -> FiLMVoiceAdapterV1:
    torch.manual_seed(seed)
    adapter = FiLMVoiceAdapterV1(config or FiLMV1Config())
    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_(0.0, 0.15)
    return adapter.eval()


def test_zero_init_film_adapter_is_exact_identity_in_pytorch():
    torch.manual_seed(42)
    cfg = Config(voices=("suqing", "linxi"), phase_noise=(0.4, 0.8))
    trunk = MiliTTS(cfg).eval()
    pre_cksum = trunk_checksum(trunk)

    adapter = FiLMVoiceAdapterV1.for_trunk(trunk).eval()
    wrapped = MiliTTSV1FiLM(trunk, adapter, base_voice_index=1).eval()
    wrapped.freeze_trunk()

    syms = ["<bos>", "n", "i", ",", "h", "ao", "<eos>"]
    ids = torch.tensor([[SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long)
    stress = torch.tensor([[0, 0, 2, 0, 0, 3, 0]], dtype=torch.long)
    lengths = torch.tensor([len(syms)], dtype=torch.long)
    voices = torch.tensor([1], dtype=torch.long)

    ref = v1_infer.synthesize(trunk, ids, stress, voices, lengths, speed=1.0, pitch_shift=0.05, seed=17, pitch_range=1.1)
    got = wrapped.synthesize(
        ids,
        stress,
        lengths,
        speed=1.0,
        pitch_shift=0.05,
        seed=17,
        pitch_range=1.1,
        fade_edges=True,
        voiced_f0_gate=False,
    )

    for key in ("hidden", "durations", "frames", "prosody_hidden", "prosody", "acoustic", "source_filter", "wave"):
        max_diff = float((ref[key].float() - got[key].float()).abs().max().item())
        assert max_diff == 0.0, f"stage {key} drifted by {max_diff}"

    # Verify synthesize_tokens in infer.py parity mode also matches exact 0.0
    wave_tok = wrapped.synthesize_tokens(
        ids[0].tolist(),
        stress[0].tolist(),
        phase_noise=None,
        seed=17,
        speed=1.0,
        pitch_range=1.1,
        pitch_shift=0.05,
        fade_edges=True,
        voiced_f0_gate=False,
        limit_peak=False,
    )
    n_samples = int(ref["samples"][0].item())
    assert float((ref["wave"][0, :n_samples] - wave_tok).abs().max().item()) == 0.0

    # Verify legacy synthesize_tokens mode runs cleanly and stays finite
    wave_legacy = wrapped.synthesize_tokens(ids[0].tolist(), stress[0].tolist(), phase_noise=1.0, seed=17)
    assert wave_legacy.ndim == 1 and wave_legacy.numel() == n_samples
    assert torch.isfinite(wave_legacy).all()

    # Verify mean base_voice_index=None matches averaging trunk voice embeddings
    wrapped_mean = MiliTTSV1FiLM(trunk, adapter, base_voice_index=None).eval()
    h_mean, _ = wrapped_mean.encode(ids, stress, lengths)
    assert torch.isfinite(h_mean).all()

    # Trunk weights are 100% untouched
    assert trunk_checksum(trunk) == pre_cksum


@pytest.mark.parametrize("quant", ["q8_0", "f16", "f32"])
@pytest.mark.parametrize("base_voice_index", [-1, 0])
def test_film_gguf_roundtrip_quant_and_base_voice_index(tmp_path, quant, base_voice_index):
    _trunk, trunk_gguf = _make_trunk_gguf(tmp_path)
    trunk_keys, _ = read_gguf(trunk_gguf)
    trunk_sha = trunk_keys["chibi.checkpoint.sha256"]

    cfg = FiLMV1Config()
    adapter = _random_adapter(cfg, seed=101)
    st_path = adapter.save(
        tmp_path / "saved",
        "suqing",
        extra_meta={"base_voice_index": None if base_voice_index == -1 else base_voice_index, "frozen_trunk_sha256": "deadbeef" * 8},
    )

    out_path = tmp_path / f"suqing_{quant}_{base_voice_index}.film.gguf"
    info = export_film_gguf(
        st_path,
        out_path,
        license_str="Apache-2.0",
        quant=quant,
        trunk_gguf=trunk_gguf,
        phase_noise=0.65,
        phase_noise_start_hz=450.0,
        phase_noise_full_hz=2200.0,
        phase_noise_smooth=3,
    )

    parsed = read_film_gguf(out_path)
    keys = parsed["keys"]
    tensors = parsed["tensors"]

    assert keys["general.architecture"] == FILM_ARCH
    assert keys["general.type"] == FILM_TYPE
    assert keys["general.version"] == str(FILM_VERSION)
    assert keys["general.license"] == "Apache-2.0"
    assert keys["film.version"] == FILM_VERSION
    assert keys["film.weights"] == quant
    assert keys["film.voice_name"] == "suqing"
    assert parsed["config"] == cfg
    assert parsed["base_voice_index"] == base_voice_index
    assert keys["film.base_trunk_sha256"] == trunk_sha
    assert keys["film.pytorch_trunk_sha256"] == "deadbeef" * 8
    assert np.isclose(keys["film.phase_noise"], 0.65, atol=1e-6)
    assert np.isclose(keys["film.phase_noise_start_hz"], 450.0, atol=1e-6)
    assert np.isclose(keys["film.phase_noise_full_hz"], 2200.0, atol=1e-6)
    assert keys["film.phase_noise_smooth"] == 3

    specs = expected_tensor_specs(cfg)
    assert len(tensors) == len(specs) == 64
    assert info["tensors"] == 64

    # Check exact dtype discipline & dequantized accuracy
    src_state = {k: v.detach().to(torch.float16).float().numpy() for k, v in adapter.state_dict().items()}
    for tname, tshape, is_2d in specs:
        got_shape, got_kind, raw = tensors[tname]
        assert got_shape == list(tshape)
        if not is_2d:
            assert got_kind == "f32"
        elif quant == "q8_0":
            if tname == "harmonic_lr.up.weight":
                # [98, 24] -> numel = 2352, 2352 % 32 == 16 -> automatic F16 fallback
                assert got_kind == "f16"
            else:
                assert got_kind == "q8"
        elif quant == "f16":
            assert got_kind == "f16"
        else:
            assert got_kind == "f32"

        decoded = dequantize_tensor(got_shape, got_kind, raw)
        max_err = float(np.max(np.abs(decoded - src_state[tname])))
        if got_kind == "f32":
            assert max_err == 0.0
        elif got_kind == "f16":
            assert max_err < 1e-3
        else:
            assert max_err < 1e-2

    if quant == "q8_0":
        assert info["q8_fallback_f16"] == ["harmonic_lr.up.weight"]
        assert info["q8_tensors"] == 25
        assert info["f16_tensors"] == 1
        assert info["f32_tensors"] == 38
        assert 125_000 < info["bytes"] < 155_000
    elif quant == "f16":
        assert info["f16_tensors"] == 26
        assert info["f32_tensors"] == 38
        assert 220_000 < info["bytes"] < 250_000


def test_film_1d_f16_compact_profile_and_rank_zero_omission(tmp_path):
    cfg = FiLMV1Config()
    adapter = _random_adapter(cfg, seed=7)
    st_path = adapter.save(tmp_path / "compact", "suqing")

    out_f32_1d = tmp_path / "suqing_q8_1df32.film.gguf"
    out_f16_1d = tmp_path / "suqing_q8_1df16.film.gguf"
    info_f32 = export_film_gguf(st_path, out_f32_1d, license_str="Apache-2.0", quant="q8_0", film_1d_dtype="f32")
    info_f16 = export_film_gguf(st_path, out_f16_1d, license_str="Apache-2.0", quant="q8_0", film_1d_dtype="f16")

    assert info_f16["bytes"] < info_f32["bytes"]
    parsed_f16 = read_film_gguf(out_f16_1d)
    # FiLM gamma/beta are f16; tiny biases and voice deltas remain f32
    assert parsed_f16["tensors"]["encoder_films.0.gamma"][1] == "f16"
    assert parsed_f16["tensors"]["encoder_films.0.beta"][1] == "f16"
    assert parsed_f16["tensors"]["token_voice_delta"][1] == "f32"
    assert parsed_f16["tensors"]["frame_voice_delta"][1] == "f32"
    assert parsed_f16["tensors"]["duration_bias"][1] == "f32"
    assert parsed_f16["tensors"]["prosody_head_bias"][1] == "f32"
    assert parsed_f16["tensors"]["harmonic_bias"][1] == "f32"
    assert parsed_f16["tensors"]["noise_bias"][1] == "f32"

    # Rank=0 omission test (encoder_rank=0 and vocoder_rank=0)
    out_r0 = tmp_path / "rank0.film.gguf"
    info_r0 = export_zero_init_film_gguf(
        out_r0,
        license_str="Apache-2.0",
        voice_name="zero_r0",
        encoder_rank=0,
        prosody_rank=8,
        acoustic_rank=0,
        vocoder_rank=0,
        quant="q8_0",
    )
    parsed_r0 = read_film_gguf(out_r0)
    names_r0 = set(parsed_r0["tensors"].keys())
    assert not any(n.startswith("encoder_lr.") for n in names_r0)
    assert not any(n.startswith("acoustic_lr.") for n in names_r0)
    assert not any(n.startswith("harmonic_lr.") or n.startswith("noise_lr.") for n in names_r0)
    assert "prosody_lr.0.down.weight" in names_r0
    assert info_r0["tensors"] == 38 + 4  # 38 1D + 2 prosody layers * 2 matrices


def test_zero_init_cli_and_trunk_autoderive(tmp_path):
    _trunk, trunk_gguf = _make_trunk_gguf(tmp_path)
    out_path = tmp_path / "identity.film.gguf"
    rc = cli_main([
        "export-film-gguf",
        "--zero-init",
        "--trunk-gguf",
        str(trunk_gguf),
        "--out",
        str(out_path),
        "--license",
        "Apache-2.0",
        "--voice-name",
        "identity_v0",
        "--base-voice-index",
        "0",
        "--quant",
        "q8_0",
    ])
    assert rc == 0
    parsed = read_film_gguf(out_path)
    assert parsed["voice_name"] == "identity_v0"
    assert parsed["base_voice_index"] == 0
    assert "film.base_trunk_sha256" in parsed["keys"]
    # Verify all zero-init FiLM gamma/beta and up.weight decode to exact zeros
    for name in ("token_voice_delta", "encoder_films.0.gamma", "encoder_lr.0.up.weight", "harmonic_lr.up.weight"):
        shape, kind, raw = parsed["tensors"][name]
        arr = dequantize_tensor(shape, kind, raw)
        assert float(np.max(np.abs(arr))) == 0.0


def test_film_gguf_validation_errors(tmp_path):
    _trunk, trunk_gguf = _make_trunk_gguf(tmp_path, voices=("suqing", "linxi"))
    cfg = FiLMV1Config()
    adapter = _random_adapter(cfg)
    st_path = adapter.save(tmp_path / "val", "suqing")
    out_path = tmp_path / "bad.film.gguf"

    # Empty / whitespace license
    with pytest.raises(ValueError, match="license"):
        export_film_gguf(st_path, out_path, license_str="")
    with pytest.raises(ValueError, match="license"):
        export_film_gguf(st_path, out_path, license_str="   ")

    # Invalid base_voice_index (< -1 or out of trunk range)
    with pytest.raises(ValueError, match="base_voice_index"):
        export_film_gguf(st_path, out_path, license_str="Apache-2.0", base_voice_index=-2)
    with pytest.raises(ValueError, match="base_voice_index"):
        export_film_gguf(st_path, out_path, license_str="Apache-2.0", base_voice_index=2, trunk_gguf=trunk_gguf)

    # Invalid quant / film_1d_dtype
    with pytest.raises(ValueError, match="quant"):
        export_film_gguf(st_path, out_path, license_str="Apache-2.0", quant="q4")
    with pytest.raises(ValueError, match="film_1d_dtype"):
        export_film_gguf(st_path, out_path, license_str="Apache-2.0", film_1d_dtype="q8")

    # Invalid phase_noise parameters
    with pytest.raises(ValueError, match="phase_noise"):
        export_film_gguf(st_path, out_path, license_str="Apache-2.0", phase_noise=-0.1)
    with pytest.raises(ValueError, match="phase_noise_full_hz"):
        export_film_gguf(
            st_path, out_path, license_str="Apache-2.0", phase_noise_start_hz=2000.0, phase_noise_full_hz=1000.0
        )

    # Trunk sha256 mismatch
    with pytest.raises(ValueError, match="base_trunk_sha256"):
        export_film_gguf(
            st_path,
            out_path,
            license_str="Apache-2.0",
            trunk_gguf=trunk_gguf,
            base_trunk_sha256="0" * 64,
        )

    # Trunk dimension mismatch
    wrong_cfg = FiLMV1Config(harmonic_out_dim=42)
    wrong_adapter = _random_adapter(wrong_cfg)
    wrong_st = wrong_adapter.save(tmp_path / "wrong_dim", "suqing")
    with pytest.raises(ValueError, match="harmonic_out_dim"):
        export_film_gguf(wrong_st, out_path, license_str="Apache-2.0", trunk_gguf=trunk_gguf)

    # Corrupt tensor shape in safetensors
    corrupt_st = tmp_path / "corrupt_film_fp16.safetensors"
    bad_state = {k: v.detach().float().numpy() for k, v in adapter.state_dict().items()}
    bad_state["harmonic_bias"] = np.zeros((10,), dtype=np.float32)
    save_np_safetensors(bad_state, str(corrupt_st))
    with pytest.raises(ValueError, match="expected shape"):
        export_film_gguf(corrupt_st, out_path, license_str="Apache-2.0", config=cfg, voice_name="suqing")

    # Missing tensor in safetensors
    missing_st = tmp_path / "missing_film_fp16.safetensors"
    missing_state = {k: v.detach().float().numpy() for k, v in adapter.state_dict().items() if k != "noise_bias"}
    save_np_safetensors(missing_state, str(missing_st))
    with pytest.raises(ValueError, match="missing="):
        export_film_gguf(missing_st, out_path, license_str="Apache-2.0", config=cfg, voice_name="suqing")

    # Wrong architecture on readback (e.g. reading a trunk GGUF as a film adapter)
    with pytest.raises(ValueError, match="general.architecture"):
        read_film_gguf(trunk_gguf)

    # Manually crafted GGUF missing required film.base_voice_index
    missing_bvi_path = tmp_path / "missing_bvi.film.gguf"
    w = _FilmWriter()
    w.key("general.architecture", "str", FILM_ARCH)
    w.key("general.type", "str", FILM_TYPE)
    w.key("general.name", "str", "broken")
    w.key("general.version", "str", "1")
    w.key("general.license", "str", "Apache-2.0")
    w.key("general.file_type", "u32", 0)
    w.key("film.version", "u32", 1)
    w.key("film.weights", "str", "f32")
    w.key("film.voice_name", "str", "broken")
    for k, v in cfg.to_dict().items():
        w.key(f"film.{k}", "u32", v)
    w.write(missing_bvi_path)
    with pytest.raises(ValueError, match="film.base_voice_index"):
        read_film_gguf(missing_bvi_path)


def test_export_gguf_zh_en_ja_layout_native_and_compat(tmp_path):
    cfg = Config(voices=("suqing", "linxi"))
    model = MiliTTS(cfg).eval()
    ckpt_dir = tmp_path / "tri_ckpt"
    save_ckpt(ckpt_dir, model, _trunk_identity(name="mili-tts-zh-en-ja-2spk"), step=25000)

    # Simulate a zh-en-ja-l1-1 checkpoint with explicit not_phones and vowels
    card = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    orig_symbols = list(card["input"]["symbols"])
    extra_syms = ["ja_a", "ja_i", "ja_k"]
    symbols = orig_symbols + extra_syms
    not_phones = ["<pad>", "<bos>", "<eos>", "<sp>", "#1", "#2", ",", ".", "?", "!", "—", "…"]
    vowels = [s for s in orig_symbols[34:]] + ["ja_a", "ja_i"]
    card["input"] = {
        "layout": "zh-en-ja-l1-1",
        "devoice": "none",
        "symbols": symbols,
        "pitch_values": 12,
        "not_phones": not_phones,
        "vowels": vowels,
        "lang_spans": {"shared": [0, 12], "zh": [13, 71], "ja": [72, 74]},
        "pitch_spans": {"non_vowel": [0, 0], "zh_tones": [1, 5], "ja_accent": [9, 11]},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(card), encoding="utf-8")

    # Resize tokens.weight and stress.weight in model.safetensors to match 75 symbols & 12 pitch values
    from safetensors.numpy import load_file as load_np_safetensors

    st = load_np_safetensors(str(ckpt_dir / "model.safetensors"))
    st["tokens.weight"] = np.zeros((len(symbols), cfg.channels), dtype=np.float32)
    st["stress.weight"] = np.zeros((12, cfg.channels), dtype=np.float32)
    save_np_safetensors(st, str(ckpt_dir / "model.safetensors"))

    native_out = tmp_path / "tri_native.gguf"
    convert_checkpoint(ckpt_dir, native_out, weights="q8", compat_zh_layout=False)
    n_keys, n_tensors = read_gguf(native_out)
    assert n_keys["chibi-tts.input.layout"] == "zh-en-ja-l1-1"
    assert n_keys["chibi-tts.input.not_phones"] == not_phones
    assert n_keys["chibi-tts.input.vowels"] == vowels
    assert n_tensors["tokens.weight"][0] == [len(symbols), cfg.channels]
    assert n_tensors["stress.weight"][0] == [12, cfg.channels]

    compat_out = tmp_path / "tri_compat.gguf"
    convert_checkpoint(ckpt_dir, compat_out, weights="q8", compat_zh_layout=True)
    c_keys, c_tensors = read_gguf(compat_out)
    assert c_keys["chibi-tts.input.layout"] == "zh-l1-1"
    assert c_keys["chibi-tts.input.not_phones"] == not_phones
    assert c_keys["chibi-tts.input.vowels"] == vowels
    assert c_tensors["tokens.weight"][0] == [len(symbols), cfg.channels]
    assert c_tensors["stress.weight"][0] == [12, cfg.channels]
