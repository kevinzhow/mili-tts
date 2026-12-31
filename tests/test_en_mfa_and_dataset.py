"""Unit tests for en-l1-1 MFA alignment, dataset preparation, InputSpec, training dry-runs (d=192 & wide256), and leakage utils."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mili_tts.mili_tts_en.mfa_en import (
    EnWordSpec,
    build_en_l1_mfa_dict,
    extract_en_words,
    load_mfa_phone_set,
    map_mfa_to_durations_en,
    mfa_word_for_arpa,
    parse_textgrid_tiers,
    vowel_voiced_ratio_en,
)
from mili_tts.mili_tts_en.prepare_en_dataset import build_en_annotations
from mili_tts.mili_tts_en.symbols import (
    CONSONANTS,
    NOT_PHONES,
    PHONE_SET,
    PITCH_VALUES,
    SYMBOLS,
    UNK,
    VOWELS,
    EnFrontendClient,
    EnFrontendResult,
    identity as en_identity,
    resolve_en_frontend_bin,
    to_arpa_phone,
)
from mili_tts.mili_tts_zh import config as ckpt_config
from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint, read_gguf
from mili_tts.mili_tts_zh.input_spec import en_input_spec, resolve_input_spec, zh_input_spec
from mili_tts.mili_tts_zh.model import MiliTTS
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, pack_compact
from mili_tts.mili_tts_zh.train import checkpoint_main, main as train_main

# Exact 69-phone inventory of MFA english_us_arpa v3.0.0 (24 consonants + 15 vowels * 3 stresses).
MFA_EN_US_ARPA_PHONES = tuple(sorted(list(CONSONANTS) + [f"{v}{s}" for v in VOWELS for s in ("0", "1", "2")]))
assert len(MFA_EN_US_ARPA_PHONES) == 69


def _make_mfa_en_zip(tmp_path: Path, nested: bool = True) -> Path:
    mfa_zip = tmp_path / "english_us_arpa.zip"
    meta_entry = "english_us_arpa/meta.json" if nested else "meta.json"
    with zipfile.ZipFile(mfa_zip, "w") as zf:
        zf.writestr(meta_entry, json.dumps({"phones": list(MFA_EN_US_ARPA_PHONES)}))
    return mfa_zip


def test_mfa_en_phone_set_and_dict_covers_all_69_phones(tmp_path):
    mfa_zip = _make_mfa_en_zip(tmp_path, nested=True)
    phones = load_mfa_phone_set(mfa_zip)
    assert len(phones) == 69
    assert phones == set(MFA_EN_US_ARPA_PHONES)

    words = [
        EnWordSpec(token_indices=(1,), arpa_phones=(p,), mfa_word=mfa_word_for_arpa((p,)))
        for p in MFA_EN_US_ARPA_PHONES
    ]
    dict_path = tmp_path / "en_l1_mfa.dict"
    n_entries = build_en_l1_mfa_dict(mfa_zip, dict_path, words + words[:3])
    assert n_entries == 69
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 69
    for ln in lines:
        word, pron = ln.split("\t")
        assert word.startswith("enw_") and len(word) == 14
        assert all(p in phones for p in pron.split())

    bad_word = EnWordSpec(token_indices=(1,), arpa_phones=("BOGUS1",), mfa_word="enw_0000000000")
    with pytest.raises(ValueError, match="not in MFA acoustic phone set"):
        build_en_l1_mfa_dict(mfa_zip, tmp_path / "bad.dict", [bad_word])


def test_extract_en_words_spans_and_no_spans_and_unk_rejection():
    symbols = ["<bos>", "AY", "R", "IY", "D", ",", "W", "ER", "L", "D", ".", "<eos>"]
    stress = [0, 2, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0]
    spans = [
        None,
        {"char_start": 0, "char_end": 1, "utf16_start": 0, "utf16_end": 1},
        {"char_start": 2, "char_end": 6, "utf16_start": 2, "utf16_end": 6},
        {"char_start": 2, "char_end": 6, "utf16_start": 2, "utf16_end": 6},
        {"char_start": 2, "char_end": 6, "utf16_start": 2, "utf16_end": 6},
        {"char_start": 6, "char_end": 7, "utf16_start": 6, "utf16_end": 7},
        {"char_start": 8, "char_end": 13, "utf16_start": 8, "utf16_end": 13},
        {"char_start": 8, "char_end": 13, "utf16_start": 8, "utf16_end": 13},
        {"char_start": 8, "char_end": 13, "utf16_start": 8, "utf16_end": 13},
        {"char_start": 8, "char_end": 13, "utf16_start": 8, "utf16_end": 13},
        {"char_start": 13, "char_end": 14, "utf16_start": 13, "utf16_end": 14},
        None,
    ]
    w_spans = extract_en_words(symbols, stress, spans=spans)
    assert len(w_spans) == 3
    assert w_spans[0].token_indices == (1,) and w_spans[0].arpa_phones == ("AY1",)
    assert w_spans[1].token_indices == (2, 3, 4) and w_spans[1].arpa_phones == ("R", "IY1", "D")
    assert w_spans[2].token_indices == (6, 7, 8, 9) and w_spans[2].arpa_phones == ("W", "ER1", "L", "D")

    w_no_spans = extract_en_words(symbols, stress, spans=None)
    assert len(w_no_spans) == 2
    assert w_no_spans[0].token_indices == (1, 2, 3, 4)
    assert w_no_spans[1].token_indices == (6, 7, 8, 9)

    with pytest.raises(ValueError, match="<unk>"):
        extract_en_words(["<bos>", "<unk>", "<eos>"], [0, 0, 0])


def test_parse_textgrid_and_map_mfa_to_durations_en_pauses_trim_and_errors(tmp_path):
    symbols = ["<bos>", "HH", "AH", "L", "OW", ",", "W", "ER", "L", "D", "!", "<eos>"]
    stress = [0, 0, 1, 0, 2, 0, 0, 2, 0, 0, 0, 0]
    spans = [
        None,
        {"char_start": 0, "char_end": 5},
        {"char_start": 0, "char_end": 5},
        {"char_start": 0, "char_end": 5},
        {"char_start": 0, "char_end": 5},
        {"char_start": 5, "char_end": 6},
        {"char_start": 7, "char_end": 12},
        {"char_start": 7, "char_end": 12},
        {"char_start": 7, "char_end": 12},
        {"char_start": 7, "char_end": 12},
        {"char_start": 12, "char_end": 13},
        None,
    ]
    w_specs = extract_en_words(symbols, stress, spans=spans)
    assert len(w_specs) == 2

    tg_text = f'''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 1.50
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.50
        intervals: size = 5
        intervals [1]:
            xmin = 0.00
            xmax = 0.15
            text = ""
        intervals [2]:
            xmin = 0.15
            xmax = 0.55
            text = "{w_specs[0].mfa_word}"
        intervals [3]:
            xmin = 0.55
            xmax = 0.80
            text = ""
        intervals [4]:
            xmin = 0.80
            xmax = 1.30
            text = "{w_specs[1].mfa_word}"
        intervals [5]:
            xmin = 1.30
            xmax = 1.50
            text = ""
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1.50
        intervals: size = 11
        intervals [1]:
            xmin = 0.00
            xmax = 0.15
            text = ""
        intervals [2]:
            xmin = 0.15
            xmax = 0.23
            text = "HH"
        intervals [3]:
            xmin = 0.23
            xmax = 0.33
            text = "AH0"
        intervals [4]:
            xmin = 0.33
            xmax = 0.43
            text = "L"
        intervals [5]:
            xmin = 0.43
            xmax = 0.55
            text = "OW1"
        intervals [6]:
            xmin = 0.55
            xmax = 0.80
            text = ""
        intervals [7]:
            xmin = 0.80
            xmax = 0.90
            text = "W"
        intervals [8]:
            xmin = 0.90
            xmax = 1.05
            text = "ER1"
        intervals [9]:
            xmin = 1.05
            xmax = 1.18
            text = "L"
        intervals [10]:
            xmin = 1.18
            xmax = 1.30
            text = "D"
        intervals [11]:
            xmin = 1.30
            xmax = 1.50
            text = ""
'''
    tg_path = tmp_path / "sample.TextGrid"
    tg_path.write_text(tg_text, encoding="utf-8")
    words, phones = parse_textgrid_tiers(tg_path)
    assert len(words) == 5 and len(phones) == 11

    total_frames = int(round(1.50 * 24000 / 256))
    durations, qc = map_mfa_to_durations_en(symbols, stress, words, phones, total_frames=total_frames, spans=spans)
    assert len(durations) == len(symbols)
    assert sum(durations) == total_frames
    assert durations[0] > 0
    assert durations[-1] > 0
    assert durations[symbols.index(",")] >= 5
    for sym, dur in zip(symbols, durations):
        if sym in PHONE_SET:
            assert dur >= 1
    assert qc["n_words"] == 2
    assert qc["n_phones"] == 8
    assert qc["max_phone_frames"] >= 1
    assert qc["phones_per_second"] > 0
    assert 0.0 < qc["speech_ratio"] < 1.0

    trimmed_frames = int(round(1.40 * 24000 / 256))
    d_trim, _ = map_mfa_to_durations_en(
        symbols, stress, words, phones, total_frames=trimmed_frames, trim_offset_sec=0.10, spans=spans
    )
    assert sum(d_trim) == trimmed_frames
    assert d_trim[0] < durations[0]

    multi_p_syms = ["<bos>", "HH", "AH", "#1", ",", "<sp>", "W", "ER", "<eos>"]
    multi_p_stress = [0, 0, 1, 0, 0, 0, 0, 2, 0]
    multi_p_phones = [
        (0.0, 0.10, ""),
        (0.10, 0.20, "HH"),
        (0.20, 0.35, "AH0"),
        (0.35, 0.65, ""),
        (0.65, 0.78, "W"),
        (0.78, 0.95, "ER1"),
        (0.95, 1.05, ""),
    ]
    mp_frames = int(round(1.05 * 24000 / 256))
    mp_durs, _ = map_mfa_to_durations_en(multi_p_syms, multi_p_stress, [], multi_p_phones, total_frames=mp_frames)
    assert mp_durs[multi_p_syms.index(",")] >= 5
    assert mp_durs[multi_p_syms.index("#1")] == 0
    assert mp_durs[multi_p_syms.index("<sp>")] == 0

    voiced_all = np.ones(total_frames, dtype=np.float32)
    assert vowel_voiced_ratio_en(symbols, durations, voiced_all) == 1.0
    voiced_none = np.zeros(total_frames, dtype=np.float32)
    assert vowel_voiced_ratio_en(symbols, durations, voiced_none) == 0.0

    bad_phones_spn = [(0.15, 0.25, "spn")] + phones[2:]
    with pytest.raises(ValueError, match="OOV"):
        map_mfa_to_durations_en(symbols, stress, words, bad_phones_spn, total_frames=total_frames)

    bad_phones_mismatch = list(phones)
    bad_phones_mismatch[2] = (0.23, 0.33, "AA1")
    with pytest.raises(ValueError, match="phone sequence mismatch"):
        map_mfa_to_durations_en(symbols, stress, words, bad_phones_mismatch, total_frames=total_frames)

    with pytest.raises(ValueError, match="<unk>"):
        map_mfa_to_durations_en(["<bos>", "<unk>", "<eos>"], [0, 0, 0], [], [], total_frames=30)


def test_input_spec_resolution_and_rejection():
    zh = zh_input_spec()
    en = en_input_spec(compat_zh_layout=False)
    en_c = en_input_spec(compat_zh_layout=True)

    assert len(zh.symbols) == 72 and zh.pitch_values == 6
    assert "not_phones" not in zh.identity and "vowels" not in zh.identity
    assert len(en.symbols) == 52 and en.pitch_values == 4
    assert en.identity == en_identity(compat_zh_layout=False)
    assert en_c.identity == en_identity(compat_zh_layout=True)

    assert resolve_input_spec(None) == zh
    assert resolve_input_spec(zh) == zh
    assert resolve_input_spec("zh-l1-1") == zh
    assert resolve_input_spec("en-l1-1") == en
    assert resolve_input_spec("en-l1-1-compat") == en_c
    assert resolve_input_spec(zh.identity) == zh
    assert resolve_input_spec(en.identity) == en
    assert resolve_input_spec(en_c.identity) == en_c

    bad_unk = dict(en.identity)
    bad_unk["not_phones"] = list(NOT_PHONES) + [UNK]
    with pytest.raises(ValueError):
        resolve_input_spec(bad_unk)
    with pytest.raises(ValueError):
        resolve_input_spec("ja-l1-1")
    with pytest.raises(ValueError):
        resolve_input_spec({"layout": "en-l1-1"})

    cfg = Config(voices=("spk0",))
    m_en = MiliTTS(cfg, input_spec=en)
    assert m_en.tokens.weight.shape == (52, 192)
    assert m_en.stress.weight.shape == (4, 192)
    assert int(m_en.vowel_tokens.sum().item()) == 15
    assert int(m_en.phone_tokens.sum().item()) == 40


class _FakeEnFrontend:
    """Deterministic hermetic frontend double (used if en-frontend binary is unavailable or for <unk> tests)."""

    def __init__(self, binary: Path, mapping: dict[str, tuple[tuple[str, ...], tuple[int, ...]]]):
        self.binary = binary
        self.mapping = mapping

    def phonemize_batch(self, texts, *, ids=None, chunk_size=20000):
        out = []
        for idx, text in enumerate(texts):
            syms, st = self.mapping[text]
            arpa = tuple(to_arpa_phone(s, v) for s, v in zip(syms, st) if s in PHONE_SET)
            out.append(
                EnFrontendResult(
                    id=str(ids[idx] if ids is not None else idx),
                    text=text,
                    symbols=syms,
                    stress=st,
                    arpa=arpa,
                    oov_words=(),
                    spans=tuple(None for _ in syms),
                )
            )
        return out


def _make_en_dataset_for_training(tmp_path: Path):
    """Create a minimal valid compact en-l1-1 dataset (train + validation) using build_en_annotations."""
    cfg = Config(voices=("en_spk_0", "en_spk_1"))
    feat_dir = tmp_path / "features"
    ann_dir = tmp_path / "annotations"
    feat_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(feat_dir / "features.json", {"fingerprint": cfg.acoustic_fingerprint, "fields": cfg.acoustic_config})

    fe_bin = resolve_en_frontend_bin()
    use_real_fe = fe_bin.is_file()
    if use_real_fe:
        frontend = EnFrontendClient(fe_bin)
    else:
        dummy_bin = tmp_path / "fake-en-frontend"
        dummy_bin.write_text("fake\n", encoding="utf-8")
        frontend = _FakeEnFrontend(
            dummy_bin,
            {
                "Hello, world!": (
                    ("<bos>", "HH", "AH", "L", "OW", ",", "W", "ER", "L", "D", "!", "<eos>"),
                    (0, 0, 1, 0, 2, 0, 0, 2, 0, 0, 0, 0),
                ),
                "Good morning, everyone.": (
                    ("<bos>", "G", "UH", "D", "M", "AO", "R", "N", "IH", "NG", ",", "EH", "V", "R", "IY", "W", "AH", "N", ".", "<eos>"),
                    (0, 0, 2, 0, 0, 2, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 3, 0, 0, 0),
                ),
                "The sun is bright today.": (
                    ("<bos>", "DH", "AH", "S", "AH", "N", "IH", "Z", "B", "R", "AY", "T", "T", "AH", "D", "EY", ".", "<eos>"),
                    (0, 0, 1, 0, 2, 0, 1, 0, 0, 0, 2, 0, 0, 1, 0, 2, 0, 0),
                ),
                "Clear skies ahead.": (
                    ("<bos>", "K", "L", "IH", "R", "S", "K", "AY", "Z", "AH", "HH", "EH", "D", ".", "<eos>"),
                    (0, 0, 0, 2, 0, 0, 0, 2, 0, 1, 0, 2, 0, 0, 0),
                ),
            },
        )

    split_specs = {
        "train": [
            ("utt_tr_0", "en_spk_0", "Hello, world!"),
            ("utt_tr_1", "en_spk_1", "Good morning, everyone."),
        ],
        "validation": [
            ("utt_va_0", "en_spk_0", "The sun is bright today."),
            ("utt_va_1", "en_spk_1", "Clear skies ahead."),
        ],
    }

    all_alignments = []
    for split, items in split_specs.items():
        (feat_dir / split).mkdir(parents=True, exist_ok=True)
        rows = []
        fe_out = frontend.phonemize_batch([txt for _, _, txt in items], ids=[cid for cid, _, _ in items])
        for (cid, spk, txt), res in zip(items, fe_out):
            frames = 96
            dur_sec = frames * cfg.hop / cfg.sample_rate
            t = torch.linspace(0, dur_sec, frames * cfg.hop, dtype=torch.float32)
            wave = 0.3 * torch.sin(2 * np.pi * 180.0 * t)
            mel = torch.linspace(-6.0, -2.0, frames * cfg.n_mels, dtype=torch.float32).reshape(frames, cfg.n_mels)
            prosody = torch.zeros(frames, 3, dtype=torch.float32)
            prosody[:, 0] = -0.1
            prosody[:, 1] = 1.0
            prosody[:, 2] = -3.0
            sample = pack_compact({"wave": wave, "mel": mel, "prosody": prosody})
            fname = f"{cid}.pt"
            torch.save(sample, feat_dir / split / fname)

            arpa_phones = [to_arpa_phone(s, st) for s, st in zip(res.symbols, res.stress) if s in PHONE_SET]
            speech_start = 0.08
            speech_end = dur_sec - 0.08
            step_s = (speech_end - speech_start) / len(arpa_phones)
            phone_iv = [[0.0, speech_start, ""]]
            for k, ph in enumerate(arpa_phones):
                phone_iv.append([round(speech_start + k * step_s, 5), round(speech_start + (k + 1) * step_s, 5), ph])
            phone_iv.append([speech_end, dur_sec, ""])
            all_alignments.append({"id": cid, "words": [], "phones": phone_iv})

            rows.append(
                {
                    "id": cid,
                    "path": f"{split}/{fname}",
                    "acoustic": cfg.acoustic_fingerprint,
                    "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                    "text": txt,
                    "speaker": spk,
                    "frames": frames,
                    "trim_offset_sec": 0.0,
                    "provenance": {"origin": "test-en"},
                }
            )
        (feat_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        atomic_json(feat_dir / f"{split}.preparation.json", {"complete": True, "accepted": len(rows), "rejected": 0})

    aln_path = tmp_path / "mfa_alignments.jsonl"
    aln_path.write_text("".join(json.dumps(a) + "\n" for a in all_alignments), encoding="utf-8")

    summary = build_en_annotations(
        feat_dir,
        aln_path,
        ann_dir,
        cfg,
        frontend,
        splits=("train", "validation"),
        compat_zh_layout=False,
    )
    assert summary["train"]["accepted"] == 2
    assert summary["validation"]["accepted"] == 2

    identity_path = tmp_path / "identity.json"
    atomic_json(
        identity_path,
        {
            "name": "mili-tts-en-test",
            "version": "1.0.0",
            "license": "Apache-2.0",
            "data": [{"name": "LibriTTS-R", "license": "CC-BY-4.0"}],
        },
    )
    voices_file = tmp_path / "voices.txt"
    voices_file.write_text("en_spk_0\nen_spk_1\n", encoding="utf-8")
    return tmp_path, cfg, identity_path, voices_file


def test_build_en_annotations_rejects_unk_utterance(tmp_path):
    cfg = Config(voices=("spk0",))
    feat_dir = tmp_path / "features"
    (feat_dir / "train").mkdir(parents=True)
    frames = 60
    torch.save(
        pack_compact(
            {
                "wave": torch.zeros(frames * cfg.hop, dtype=torch.float32),
                "mel": torch.zeros(frames, cfg.n_mels, dtype=torch.float32),
                "prosody": torch.ones(frames, 3, dtype=torch.float32),
            }
        ),
        feat_dir / "train" / "u0.pt",
    )
    txt = "mystery word"
    (feat_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "u0",
                "path": "train/u0.pt",
                "acoustic": cfg.acoustic_fingerprint,
                "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                "text": txt,
                "speaker": "spk0",
                "frames": frames,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    atomic_json(feat_dir / "train.preparation.json", {"complete": True, "accepted": 1, "rejected": 0})
    aln_path = tmp_path / "aln.jsonl"
    aln_path.write_text(json.dumps({"id": "u0", "words": [], "phones": []}) + "\n", encoding="utf-8")

    dummy_bin = tmp_path / "fake-fe"
    dummy_bin.write_text("x\n", encoding="utf-8")
    fe = _FakeEnFrontend(dummy_bin, {txt: (("<bos>", "<unk>", "<eos>"), (0, 0, 0))})
    summary = build_en_annotations(feat_dir, aln_path, tmp_path / "ann", cfg, fe, splits=("train",))
    assert summary["train"]["accepted"] == 0
    assert summary["train"]["rejected"] == 1
    assert summary["train"]["rejection_reasons"]["contains_unk"] == 1


def test_en_train_dry_run_d192_and_wide256_and_compat_gguf_roundtrip(tmp_path):
    ds_root, cfg, identity_path, voices_file = _make_en_dataset_for_training(tmp_path)

    train_ds = AnnotatedDataset(ds_root / "annotations" / "train.jsonl", cfg, cache_max_items=8)
    assert train_ds.input_spec == en_input_spec(compat_zh_layout=False)
    sample = train_ds[0]
    assert int(sample["tokens"].max().item()) < 52
    assert int(sample["stress"].max().item()) < 4

    recipe_path = tmp_path / "recipe.json"
    atomic_json(
        recipe_path,
        {
            "batch_frames": 400,
            "max_batch": 2,
            "validation_size": 2,
            "gan_start": 100,
            "vocoder_crop_frames": 32,
            "seed": 123,
        },
    )

    for label, channels, feedforward, pred_ch in (
        ("d192", 192, 640, 128),
        ("wide256", 256, 896, 160),
    ):
        out_dir = tmp_path / f"run_{label}"
        train_main(
            [
                "--train", str(ds_root / "annotations" / "train.jsonl"),
                "--validation", str(ds_root / "annotations" / "validation.jsonl"),
                "--output", str(out_dir),
                "--voices-file", str(voices_file),
                "--identity", str(identity_path),
                "--recipe", str(recipe_path),
                "--channels", str(channels),
                "--feedforward", str(feedforward),
                "--predictor-channels", str(pred_ch),
                "--steps", "2",
                "--save-every", "2",
                "--val-batch-size", "2",
                "--device", "cpu",
            ]
        )
        metrics = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert metrics[-1]["step"] == 2
        assert np.isfinite(metrics[-1]["loss"]) and np.isfinite(metrics[-1]["grad_norm"])

        ckpt_dir = tmp_path / f"ckpt_{label}_compat"
        checkpoint_main([str(out_dir / "last.pt"), str(ckpt_dir), "--compat-zh-layout"])
        read_cfg, read_card = ckpt_config.read(ckpt_dir)
        assert read_cfg.channels == channels
        assert read_cfg.feedforward == feedforward
        assert read_cfg.predictor_channels == pred_ch
        assert read_card["input"] == en_identity(compat_zh_layout=True)

        gguf_path = tmp_path / f"en_{label}_compat_q8.gguf"
        convert_checkpoint(ckpt_dir, gguf_path, weights="q8")
        keys, tensors = read_gguf(gguf_path)
        assert keys["chibi-tts.input.layout"] == "zh-l1-1"
        assert keys["chibi-tts.input.pitch_values"] == PITCH_VALUES
        assert keys["chibi-tts.input.symbols"] == list(SYMBOLS)
        assert keys["chibi-tts.input.not_phones"] == list(NOT_PHONES)
        assert UNK not in keys["chibi-tts.input.not_phones"]
        assert keys["chibi-tts.input.vowels"] == list(VOWELS)
        assert keys["chibi-tts.channels"] == channels
        assert keys["chibi-tts.feedforward"] == feedforward
        assert keys["chibi-tts.predictor_channels"] == pred_ch
        assert tensors["tokens.weight"][0] == [52, channels]
        assert tensors["stress.weight"][0] == [4, channels]

    with pytest.raises(SystemExit):
        train_main(
            [
                "--train", str(ds_root / "annotations" / "train.jsonl"),
                "--validation", str(ds_root / "annotations" / "validation.jsonl"),
                "--output", str(tmp_path / "bad_cli_1"),
                "--voices-file", str(voices_file),
                "--identity", str(identity_path),
                "--channels", "0",
                "--steps", "1",
            ]
        )
    with pytest.raises(SystemExit):
        train_main(
            [
                "--train", str(ds_root / "annotations" / "train.jsonl"),
                "--validation", str(ds_root / "annotations" / "validation.jsonl"),
                "--output", str(tmp_path / "bad_cli_2"),
                "--resume", str(tmp_path / "run_d192" / "last.pt"),
                "--channels", "256",
                "--steps", "3",
            ]
        )


def test_seed_tts_eval_en_text_norm_and_leakage_detection(tmp_path):
    text_norm = pytest.importorskip("inhouse.en_m2.text_norm")
    build_leakage_index = text_norm.build_leakage_index
    find_text_overlaps = text_norm.find_text_overlaps
    load_seed_tts_eval_en_texts = text_norm.load_seed_tts_eval_en_texts
    normalize_text_for_leakage = text_norm.normalize_text_for_leakage

    assert normalize_text_for_leakage("  Hello,   WORLD! It's 2026 — okay? ") == "hello world it s 2026 okay"

    meta = tmp_path / "seed_tts_eval_en_meta.lst"
    meta.write_text(
        "id1|We asked over twenty people, and they said yes.|wavs/1.wav|Get the trust fund to the bank early.\n"
        "id2|The boy knew the desert sensed his fear!|wavs/2.wav|One by one, the campfires went out.\n",
        encoding="utf-8",
    )
    parsed = load_seed_tts_eval_en_texts(meta)
    assert len(parsed["prompt_texts"]) == 2
    assert len(parsed["target_texts"]) == 2
    assert len(parsed["all_texts"]) == 4

    ex, nm = build_leakage_index(parsed["all_texts"])
    candidates = [
        {"id": "c_clean", "text": "This sentence is completely unrelated to the benchmark."},
        {"id": "c_prompt_norm", "text": "we asked over twenty people and they said yes"},
        {"id": "c_target_exact", "text": "Get the trust fund to the bank early."},
        {"id": "c_target_norm", "text": "ONE BY ONE THE CAMPFIRES WENT OUT!"},
    ]
    n_overlap, examples = find_text_overlaps(candidates, ex, nm)
    assert n_overlap == 3
    hit_ids = {e["id"] for e in examples}
    assert hit_ids == {"c_prompt_norm", "c_target_exact", "c_target_norm"}

    bad_meta = tmp_path / "bad.lst"
    bad_meta.write_text("only_two|fields\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pipe-delimited"):
        load_seed_tts_eval_en_texts(bad_meta)
