"""Unit tests for zh-l1-1 72-symbol schema parity with M0 zh_frontend and Config invariants."""
from pathlib import Path
import re

import pytest

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.text import (
    DEVOICE,
    FINALS,
    INITIALS,
    LAYOUT,
    PITCH_VALUES,
    PUNCTUATION,
    SPECIALS,
    SYMBOLS,
    US_DELIMITER,
    ZhFrontendClient,
    encode_layer1_us,
    identity,
    model_input,
)


def test_72_symbols_match_m0_rust_source_byte_for_byte():
    rust_src = (Path(__file__).resolve().parent.parent / "zh_frontend" / "src" / "symbols.rs").read_text(encoding="utf-8")
    m = re.search(r"pub const SYMBOLS:\s*\[&str;\s*SYMBOL_COUNT\]\s*=\s*\[(.*?)\];", rust_src, re.S)
    assert m is not None
    rust_symbols = re.findall(r'"([^"]+)"', m.group(1))
    assert len(rust_symbols) == 72
    assert tuple(rust_symbols) == SYMBOLS
    assert len(SPECIALS) == 5
    assert len(PUNCTUATION) == 8
    assert len(INITIALS) == 21
    assert len(FINALS) == 38
    assert identity() == {
        "layout": "zh-l1-1",
        "devoice": "none",
        "symbols": list(SYMBOLS),
        "pitch_values": 6,
    }


def test_zh_frontend_batch_roundtrip_and_comma_transport():
    fe = ZhFrontendClient()
    texts = [
        "你好，世界！",
        "今天是2026年12月28日，一行人去中国银行。",
        "花儿真好看，一点儿也不贵。",
    ]
    results = fe.phonemize_batch(texts)
    assert len(results) == 3
    for res in results:
        syms, ids, stress = model_input(res.symbols, res.tones)
        assert syms[0] == "<bos>" and syms[-1] == "<eos>"
        assert len(ids) == len(stress)
        encoded = encode_layer1_us(syms)
        assert encoded.split(US_DELIMITER) == list(syms)
    # First sentence includes ',' punctuation token and encodes unambiguously via 0x1f
    assert "," in results[0].symbols
    assert encode_layer1_us(results[0].symbols).split(US_DELIMITER) == list(results[0].symbols)


def test_model_input_rejects_bad_tones():
    with pytest.raises(ValueError):
        model_input(["<bos>", "b", "a", "<eos>"], [0, 1, 1, 0])  # initial must be tone 0
    with pytest.raises(ValueError):
        model_input(["<bos>", "b", "a", "<eos>"], [0, 0, 0, 0])  # final must be tone 1..5
    with pytest.raises(ValueError):
        model_input(["<bos>", "b", "a", "<eos>"], [0, 0, 6, 0])  # tone out of range


def test_config_enforces_power_of_two_fft_and_harmonic_limit():
    cfg = Config(voices=("spk1", "spk2"))
    assert cfg.sample_rate == 24000
    assert cfg.hop == 256
    assert cfg.synth_fft == 512 and cfg.synth_hop == 128
    assert cfg.noise_fft == 256 and cfg.noise_hop == 64
    assert cfg.harmonic_limit == 0.47
    with pytest.raises(ValueError, match="power of 2"):
        Config(voices=("spk1",), synth_fft=960, synth_hop=240)
    with pytest.raises(ValueError, match="power of 2"):
        Config(voices=("spk1",), n_fft=960)


def test_calibrated_default_speeds_and_override(monkeypatch):
    from mili_tts.mili_tts_zh import infer

    assert infer.CALIBRATED_DEFAULT_SPEEDS == {"zh": 0.98, "en": 0.92, "cs": 0.95}
    assert infer.detect_language("今天天气很好。") == "zh"
    assert infer.detect_language("Good morning, how are you?") == "en"
    assert infer.detect_language("这个 audio pipeline 的 latency 很低。") == "cs"
    assert infer.resolve_speed(None, text="今天天气很好。") == pytest.approx(0.98)
    assert infer.resolve_speed(None, text="Good morning!") == pytest.approx(0.92)
    assert infer.resolve_speed(None, text="测试 API 接口") == pytest.approx(0.95)
    assert infer.resolve_speed(None, language="en") == pytest.approx(0.92)
    assert infer.resolve_speed(None, language="zh") == pytest.approx(0.98)
    assert infer.resolve_speed(None, language="cs") == pytest.approx(0.95)
    # Explicit override always wins over calibrated defaults
    assert infer.resolve_speed(1.15, text="Good morning!") == pytest.approx(1.15)
    assert infer.resolve_speed(1.0, language="en") == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown language"):
        infer.resolve_speed(None, language="fr")

    # Verify speak() routes calibrated default speed and explicit override to utterance()
    import torch

    recorded_speeds = []

    class DummyFrontend:
        def read(self, piece):
            return (["<bos>", "n", "i", "<eos>"], [0, 0, 3, 0])

    class DummyModel:
        config = Config(voices=("suqing",))

    def fake_utterance(model, ids, stress, voice, speed=1.0, *args, **kwargs):
        recorded_speeds.append(speed)
        return torch.zeros(256), {}

    monkeypatch.setattr(infer, "utterance", fake_utterance)
    infer.speak(DummyModel(), DummyFrontend(), "你好。", "suqing")
    infer.speak(DummyModel(), DummyFrontend(), "Hello world.", "suqing")
    infer.speak(DummyModel(), DummyFrontend(), "你好 world。", "suqing")
    infer.speak(DummyModel(), DummyFrontend(), "Hello world.", "suqing", speed=1.2)
    assert recorded_speeds == pytest.approx([0.98, 0.92, 0.95, 1.2])
