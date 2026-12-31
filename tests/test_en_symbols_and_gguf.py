import json
import os
from pathlib import Path

import pytest

from mili_tts.mili_tts_en.symbols import (
    BOS,
    COMPAT_LAYOUT,
    CONSONANT_SET,
    CONSONANTS,
    DEVOICE,
    EOS,
    LAYER1_SYMBOLS,
    LAYOUT,
    NOT_PHONE_SET,
    NOT_PHONES,
    PAD,
    PHONE_IDS,
    PHONE_SET,
    PHONES,
    PITCH_VALUES,
    PUNCTUATION,
    SP,
    SPECIALS,
    SYMBOL_TO_ID,
    SYMBOLS,
    UNK,
    US_DELIMITER,
    VOWEL_IDS,
    VOWEL_SET,
    VOWELS,
    EnFrontendClient,
    encode_layer1_us,
    export_random_en_gguf,
    identity,
    model_input,
    parse_arpa_phone,
    resolve_en_frontend_bin,
    to_arpa_phone,
)
from mili_tts.mili_tts_zh.config import Config, read as read_zh_ckpt, save as save_zh_ckpt
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint, read_gguf
from mili_tts.mili_tts_zh.model import MiliTTS


def test_en_symbol_inventory_and_chibi_not_phones_invariant():
    assert LAYOUT == "en-l1-1"
    assert COMPAT_LAYOUT == "zh-l1-1"
    assert DEVOICE == "none"
    assert PITCH_VALUES == 4

    assert SPECIALS == ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>")
    assert PUNCTUATION == ("#1", "#2", ",", ".", "?", "!", "—", "…")
    assert len(CONSONANTS) == 24
    assert len(VOWELS) == 15
    assert len(PHONES) == 39
    assert len(SYMBOLS) == 52
    assert len(set(SYMBOLS)) == 52

    assert SYMBOLS[0:5] == SPECIALS
    assert SYMBOLS[5:13] == PUNCTUATION
    assert SYMBOLS[13:37] == CONSONANTS
    assert SYMBOLS[37:52] == VOWELS
    assert SYMBOL_TO_ID[PAD] == 0
    assert SYMBOL_TO_ID[BOS] == 1
    assert SYMBOL_TO_ID[EOS] == 2
    assert SYMBOL_TO_ID[SP] == 3
    assert SYMBOL_TO_ID[UNK] == 4

    assert len(NOT_PHONES) == 12
    assert UNK not in NOT_PHONES
    assert UNK not in NOT_PHONE_SET
    assert SYMBOL_TO_ID[UNK] in PHONE_IDS
    assert len(PHONE_IDS) == 40
    assert len(VOWEL_IDS) == 15
    assert CONSONANT_SET.isdisjoint(VOWEL_SET)
    assert VOWEL_SET.isdisjoint(NOT_PHONE_SET)
    assert PAD not in LAYER1_SYMBOLS

    assert identity(compat_zh_layout=False) == {
        "layout": "en-l1-1",
        "devoice": "none",
        "symbols": list(SYMBOLS),
        "pitch_values": 4,
        "not_phones": list(NOT_PHONES),
        "vowels": list(VOWELS),
    }
    assert identity(compat_zh_layout=True) == {
        "layout": "zh-l1-1",
        "devoice": "none",
        "symbols": list(SYMBOLS),
        "pitch_values": 4,
        "not_phones": list(NOT_PHONES),
        "vowels": list(VOWELS),
    }


def test_arpa_phone_conversion_roundtrip_and_errors():
    for c in CONSONANTS:
        arpa = to_arpa_phone(c, 0)
        assert arpa == c
        assert parse_arpa_phone(arpa) == (c, 0)

    for v in VOWELS:
        for stress, cmu_digit in ((1, "0"), (2, "1"), (3, "2")):
            arpa = to_arpa_phone(v, stress)
            assert arpa == f"{v}{cmu_digit}"
            assert parse_arpa_phone(arpa) == (v, stress)

    with pytest.raises(ValueError):
        to_arpa_phone("AA", 0)
    with pytest.raises(ValueError):
        to_arpa_phone("AA", 4)
    with pytest.raises(ValueError):
        to_arpa_phone("B", 1)
    with pytest.raises(ValueError):
        to_arpa_phone("<bos>", 0)
    with pytest.raises(ValueError):
        parse_arpa_phone("")
    with pytest.raises(ValueError, match="unknown ARPA phone"):
        parse_arpa_phone("AA")
    with pytest.raises(ValueError, match="unknown ARPA phone"):
        parse_arpa_phone("AA3")
    with pytest.raises(ValueError, match="unknown stressed ARPA vowel"):
        parse_arpa_phone("B1")
    with pytest.raises(ValueError, match="unknown ARPA phone"):
        parse_arpa_phone("XX")


def test_model_input_valid_and_error_cases():
    syms = ["<bos>", "HH", "AH", "L", "OW", ",", "W", "ER", "L", "D", "!", "<eos>"]
    stress = [0, 0, 1, 0, 2, 0, 0, 2, 0, 0, 0, 0]
    out_syms, out_ids, out_stress = model_input(syms, stress)
    assert out_syms == tuple(syms)
    assert out_ids == tuple(SYMBOL_TO_ID[s] for s in syms)
    assert out_stress == tuple(stress)
    assert encode_layer1_us(out_syms).split(US_DELIMITER) == syms

    u_syms, u_ids, u_stress = model_input(["<bos>", "<unk>", "<eos>"], [0, 0, 0])
    assert u_syms == ("<bos>", "<unk>", "<eos>")
    assert u_ids == (1, 4, 2)
    assert u_stress == (0, 0, 0)

    with pytest.raises(ValueError, match="stress values"):
        model_input(["<bos>", "AA", "<eos>"], [0, 2])
    with pytest.raises(ValueError, match="<bos>"):
        model_input(["AA", "<eos>"], [2, 0])
    with pytest.raises(ValueError, match="<eos>"):
        model_input(["<bos>", "AA"], [0, 2])
    with pytest.raises(ValueError, match="not symbols of layer 1"):
        model_input(["<bos>", "<pad>", "AA", "<eos>"], [0, 0, 2, 0])
    with pytest.raises(ValueError, match="no pronounceable phonemes"):
        model_input(["<bos>", ",", ".", "<eos>"], [0, 0, 0, 0])
    with pytest.raises(ValueError, match="must have stress 0"):
        model_input(["<bos>", "HH", "AA", "<eos>"], [0, 1, 2, 0])
    with pytest.raises(ValueError, match="must have stress 1..3"):
        model_input(["<bos>", "HH", "AA", "<eos>"], [0, 0, 0, 0])
    with pytest.raises(ValueError, match="out of range"):
        model_input(["<bos>", "HH", "AA", "<eos>"], [0, 0, 4, 0])
    with pytest.raises(ValueError, match="not symbols of layer 1"):
        model_input(["<bos>", "BAD", "<eos>"], [0, 0, 0])


def test_export_random_en_gguf_compat_and_native_roundtrip(tmp_path):
    compat_path = tmp_path / "en_step0_compat_q8.gguf"
    info_compat = export_random_en_gguf(
        compat_path,
        voice="en_step0",
        weights="q8",
        compat_zh_layout=True,
        seed=42,
    )
    keys, tensors = read_gguf(compat_path)
    assert keys["general.architecture"] == "chibi-tts"
    assert keys["chibi.layout"] == 2
    assert keys["chibi-tts.input.layout"] == "zh-l1-1"
    assert keys["chibi-tts.input.devoice"] == "none"
    assert keys["chibi-tts.input.pitch_values"] == 4
    assert keys["chibi-tts.input.symbols"] == list(SYMBOLS)
    assert keys["chibi-tts.input.not_phones"] == list(NOT_PHONES)
    assert UNK not in keys["chibi-tts.input.not_phones"]
    assert keys["chibi-tts.input.vowels"] == list(VOWELS)
    assert keys["chibi-tts.voices"] == ["en_step0"]
    assert tensors["tokens.weight"][0] == [52, 192]
    assert tensors["tokens.weight"][1] == "q8"
    assert tensors["stress.weight"][0] == [4, 192]
    assert tensors["stress.weight"][1] == "f32"
    assert tensors["voices.weight"][0] == [1, 192]
    assert tensors["frame_voices.weight"][0] == [1, 192]
    assert 4.5 * 1024 * 1024 < info_compat["bytes"] < 5.2 * 1024 * 1024

    compat_path_2 = tmp_path / "en_step0_compat_q8_repeat.gguf"
    export_random_en_gguf(compat_path_2, voice="en_step0", weights="q8", compat_zh_layout=True, seed=42)
    assert compat_path.read_bytes() == compat_path_2.read_bytes()

    native_path = tmp_path / "en_step0_native_q8.gguf"
    info_native = export_random_en_gguf(
        native_path,
        voice="en_step0",
        weights="q8",
        compat_zh_layout=False,
        seed=42,
    )
    n_keys, n_tensors = read_gguf(native_path)
    assert n_keys["chibi-tts.input.layout"] == "en-l1-1"
    assert n_keys["chibi-tts.input.devoice"] == "none"
    assert n_keys["chibi-tts.input.pitch_values"] == 4
    assert n_keys["chibi-tts.input.symbols"] == list(SYMBOLS)
    assert n_keys["chibi-tts.input.not_phones"] == list(NOT_PHONES)
    assert n_keys["chibi-tts.input.vowels"] == list(VOWELS)
    assert n_tensors["tokens.weight"][0] == [52, 192]
    assert n_tensors["stress.weight"][0] == [4, 192]
    assert info_native["bytes"] == info_compat["bytes"]


def test_zh_gguf_export_omits_optional_keys_and_rejects_bad_en_metadata(tmp_path):
    cfg = Config(voices=("spk1",))
    model = MiliTTS(cfg).eval()
    zh_ckpt = tmp_path / "zh_ckpt"
    save_zh_ckpt(
        zh_ckpt,
        model,
        {
            "name": "mili-tts-zh-check",
            "version": "1.0.0",
            "license": "Apache-2.0",
            "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "test"},
            "data": [{"name": "AISHELL-3", "license": "Apache-2.0"}],
        },
        step=1,
    )
    zh_gguf = tmp_path / "zh.gguf"
    convert_checkpoint(zh_ckpt, zh_gguf, weights="q8")
    zh_keys, _ = read_gguf(zh_gguf)
    assert "chibi-tts.input.not_phones" not in zh_keys
    assert "chibi-tts.input.vowels" not in zh_keys

    bad_ckpt = tmp_path / "bad_en_ckpt"
    bad_ckpt.mkdir()
    (bad_ckpt / "model.safetensors").write_bytes((zh_ckpt / "model.safetensors").read_bytes())
    card = json.loads((zh_ckpt / "config.json").read_text(encoding="utf-8"))
    card["input"] = identity(compat_zh_layout=False)
    card["input"]["not_phones"] = list(NOT_PHONES) + [UNK]
    (bad_ckpt / "config.json").write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ValueError):
        read_zh_ckpt(bad_ckpt)
    with pytest.raises(ValueError, match="not_phones"):
        convert_checkpoint(bad_ckpt, tmp_path / "bad.gguf", weights="q8")


def test_en_frontend_symbol_parity():
    binary = resolve_en_frontend_bin()
    if not binary.is_file():
        if os.environ.get("MILI_REQUIRE_EN_FRONTEND") == "1":
            pytest.fail(f"en-frontend binary required by MILI_REQUIRE_EN_FRONTEND=1 but missing at {binary}")
        pytest.skip(f"en-frontend binary not present at {binary}")

    client = EnFrontendClient(binary)
    texts = [
        "Hello, world!",
        "The apple and the university are in 2026.",
        "I read the book yesterday, and I will read it again.",
        "Dr. Smith paid $12.50 at 3:05 PM.",
    ]
    results = client.phonemize_batch(texts)
    assert len(results) == len(texts)
    for res in results:
        assert all(s in SYMBOLS for s in res.symbols)
        assert UNK not in res.symbols
        for s, st in zip(res.symbols, res.stress):
            if s in VOWEL_SET:
                assert st in (1, 2, 3)
            else:
                assert st == 0
        expected_arpa = tuple(
            to_arpa_phone(s, st) for s, st in zip(res.symbols, res.stress) if s in PHONE_SET
        )
        assert res.arpa == expected_arpa
        syms, ids, stress = model_input(res.symbols, res.stress)
        assert syms == res.symbols
        assert stress == res.stress
        assert len(ids) == len(syms)
