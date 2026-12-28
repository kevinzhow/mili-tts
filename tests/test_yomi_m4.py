"""Unit tests for Blueprint M4 (mili-yomi-zh) model, GGUF export, datasets, and training helpers."""
from __future__ import annotations

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mili_tts.mili_tts_zh.yomi import (
    ARCH,
    LAYOUT,
    GgufWriter,
    MiliYomiZh,
    MiliYomiZhConfig,
    build_cand_mask_table,
    encode_text,
    export_model,
    load_cpp_split,
    norm_pinyin,
    parse_cpp_line,
    q4_1,
    q8_0,
    strip_hanzi,
)
from mili_tts.mili_tts_zh.yomi import distill as distill_mod
from mili_tts.mili_tts_zh.yomi import export_gguf as export_mod
from mili_tts.mili_tts_zh.yomi import train_student as student_mod
from mili_tts.mili_tts_zh.yomi import train_teacher as teacher_mod


def _tiny_vocab() -> dict:
    chars = ["<pad>", "<unk>", "中", "国", "银", "行", "一", "人", "好", "长", "大", "的"]
    syllables = [
        "zhong1",
        "guo2",
        "yin2",
        "hang2",
        "xing2",
        "yi1",
        "ren2",
        "hao3",
        "hao4",
        "chang2",
        "zhang3",
        "da4",
        "de5",
        "di2",
    ]
    return {
        "vocab_size": len(chars),
        "chars": chars,
        "syllable_size": len(syllables),
        "syllables": syllables,
        "breaks": ["none", "#1", "#2"],
        "poly_candidates": {
            "行": [3, 4],
            "好": [7, 8],
            "长": [9, 10],
            "的": [12, 13],
        },
    }


def _tiny_config(vocab: dict, *, layers: int = 2) -> MiliYomiZhConfig:
    return MiliYomiZhConfig(
        vocab_size=vocab["vocab_size"],
        emb_dim=32,
        d_model=64,
        layers=layers,
        ff_dim=128,
        heads=4,
        max_chars=32,
        syllable_size=vocab["syllable_size"],
        break_size=3,
        dropout=0.0,
    )


def _parse_gguf_v3(path: Path) -> tuple[dict, dict[str, dict], bytes, int]:
    """Minimal independent GGUF v3 binary parser for round-trip verification."""
    data = path.read_bytes()
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        chunk = data[pos : pos + n]
        assert len(chunk) == n, f"Unexpected EOF at {pos}"
        pos += n
        return chunk

    def read_u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def read_u64() -> int:
        return struct.unpack("<Q", take(8))[0]

    def read_f32() -> float:
        return struct.unpack("<f", take(4))[0]

    def read_str() -> str:
        n = read_u64()
        return take(n).decode("utf-8")

    def read_typed(code: int):
        if code == 4:
            return read_u32()
        if code == 6:
            return read_f32()
        if code == 8:
            return read_str()
        if code == 9:
            elem_code = read_u32()
            count = read_u64()
            return [read_typed(elem_code) for _ in range(count)]
        raise AssertionError(f"Unexpected GGUF value type code: {code}")

    magic = take(4)
    assert magic == b"GGUF"
    version = read_u32()
    assert version == 3
    n_tensors = read_u64()
    n_kv = read_u64()

    metadata = {}
    for _ in range(n_kv):
        key = read_str()
        val_type = read_u32()
        metadata[key] = read_typed(val_type)

    tensors = {}
    for _ in range(n_tensors):
        name = read_str()
        ndims = read_u32()
        dims_gguf = [read_u64() for _ in range(ndims)]
        kind_code = read_u32()
        offset = read_u64()
        tensors[name] = {
            "shape_gguf": tuple(dims_gguf),
            "shape_pt": tuple(reversed(dims_gguf)),
            "kind_code": kind_code,
            "offset": offset,
        }

    alignment = metadata.get("general.alignment", 32)
    pad = (-pos) % alignment
    assert take(pad) == b"\x00" * pad
    data_start = pos
    assert data_start % alignment == 0
    return metadata, tensors, data[data_start:], data_start


def _dequantize_q8_0(raw: bytes, numel: int) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=export_mod.Q8_0_BLOCK)
    vals = blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)
    return vals.reshape(-1)[:numel]


def _dequantize_q4_1(raw: bytes, numel: int) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=export_mod.Q4_1_BLOCK)
    qs = blocks["qs"]
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    unpacked = np.concatenate([lo, hi], axis=1)
    vals = blocks["m"].astype(np.float32)[:, None] + blocks["d"].astype(np.float32)[:, None] * unpacked
    return vals.reshape(-1)[:numel]


def test_model_forward_shapes_pad_mask_invariance_and_param_count():
    torch.manual_seed(0)
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab, layers=2)
    model = MiliYomiZh(cfg).eval()

    assert model.param_count() == sum(p.numel() for p in model.parameters())
    assert model.param_count() > 0

    char_ids_a = torch.tensor([[2, 3, 4, 5, 0, 0], [6, 7, 8, 9, 10, 11]], dtype=torch.long)
    char_ids_b = torch.tensor([[2, 3, 4, 5, 9, 10], [6, 7, 8, 9, 10, 11]], dtype=torch.long)
    pad_mask = torch.tensor(
        [[False, False, False, False, True, True], [False, False, False, False, False, False]],
        dtype=torch.bool,
    )

    with torch.no_grad():
        py_a, brk_a = model(char_ids_a, pad_mask)
        py_b, brk_b = model(char_ids_b, pad_mask)

    assert py_a.shape == (2, 6, vocab["syllable_size"])
    assert brk_a.shape == (2, 6, 3)
    assert torch.isfinite(py_a).all() and torch.isfinite(brk_a).all()

    # Modifying padded positions must not alter unpadded outputs.
    assert torch.allclose(py_a[0, :4], py_b[0, :4], atol=1e-5)
    assert torch.allclose(brk_a[0, :4], brk_b[0, :4], atol=1e-5)
    assert torch.allclose(py_a[1], py_b[1], atol=1e-5)

    # Sequence longer than max_chars raises ValueError.
    with pytest.raises(ValueError, match="max_chars"):
        model(torch.zeros((1, cfg.max_chars + 1), dtype=torch.long))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"emb_dim": 48},
        {"d_model": 100},
        {"ff_dim": 50},
        {"d_model": 64, "heads": 3},
        {"layers": 0},
    ],
)
def test_config_divisibility_validation(kwargs):
    with pytest.raises(ValueError):
        MiliYomiZhConfig(**kwargs)


def test_cand_mask_table_and_masked_cross_entropy():
    torch.manual_seed(1)
    vocab = _tiny_vocab()
    table = build_cand_mask_table(vocab)
    char2id = {ch: i for i, ch in enumerate(vocab["chars"])}

    assert table.shape == (vocab["vocab_size"], vocab["syllable_size"])
    assert table.dtype == torch.bool
    assert table[char2id["行"]].nonzero(as_tuple=True)[0].tolist() == [3, 4]
    assert table[char2id["好"]].nonzero(as_tuple=True)[0].tolist() == [7, 8]
    assert not table[char2id["中"]].any()

    cfg = _tiny_config(vocab, layers=1)
    model = MiliYomiZh(cfg)
    char_ids = torch.tensor([[char2id["中"], char2id["国"], char2id["银"], char2id["行"]]])
    py_logits, _ = model(char_ids)

    # Bias a non-candidate syllable strongly upward and verify candidate masking suppresses it.
    logits_mod = py_logits[0, 3:4].clone()
    logits_mod[:, 0] = 50.0
    c_ids = torch.tensor([char2id["行"]], dtype=torch.long)
    mask = table[c_ids]
    masked = logits_mod.masked_fill(~mask, -1e9)
    pred = int(masked.argmax(dim=-1).item())
    assert pred in (3, 4)

    target = torch.tensor([3], dtype=torch.long)
    loss = F.cross_entropy(masked, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.pinyin_head.weight.grad is not None


@pytest.mark.parametrize("quant", ["f32", "f16", "q8", "q4"])
def test_gguf_export_roundtrip_header_alignment_and_quant_accuracy(tmp_path, quant):
    torch.manual_seed(7)
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab, layers=2)
    model = MiliYomiZh(cfg).eval()

    out_path = tmp_path / f"model_{quant}.gguf"
    nbytes = export_model(model, vocab, out_path, quant=quant, include_poly_candidates=(quant == "q8"))
    assert nbytes == out_path.stat().st_size

    meta, tensors, payload, data_start = _parse_gguf_v3(out_path)
    assert data_start % 32 == 0
    assert meta["general.architecture"] == ARCH == "mili-yomi-zh"
    assert meta["general.alignment"] == 32
    assert meta["general.file_type"] == export_mod.FILE_TYPES[quant]
    assert meta["chibi.layout"] == LAYOUT == 1
    assert meta["mili-yomi-zh.emb"] == cfg.emb_dim
    assert meta["mili-yomi-zh.d"] == cfg.d_model
    assert meta["mili-yomi-zh.layers"] == cfg.layers
    assert meta["mili-yomi-zh.ff"] == cfg.ff_dim
    assert meta["mili-yomi-zh.heads"] == cfg.heads
    assert meta["mili-yomi-zh.max_chars"] == cfg.max_chars
    assert meta["mili-yomi-zh.activation"] == "gelu"
    assert meta["mili-yomi-zh.chars"] == vocab["chars"]
    assert meta["mili-yomi-zh.syllables"] == vocab["syllables"]
    assert meta["mili-yomi-zh.breaks"] == vocab["breaks"]
    if quant == "q8":
        assert "mili-yomi-zh.poly_candidates" in meta
        assert "行\thang2,xing2" in meta["mili-yomi-zh.poly_candidates"]
    else:
        assert "mili-yomi-zh.poly_candidates" not in meta

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    assert set(tensors.keys()) == set(sd.keys())

    ordered = sorted(tensors.items(), key=lambda kv: kv[1]["offset"])
    for idx, (name, info) in enumerate(ordered):
        arr = sd[name]
        assert info["shape_pt"] == arr.shape
        assert info["offset"] % 32 == 0

        # Verify expected tensor quantization kind.
        if arr.ndim == 1 or name.startswith("break_head."):
            expected_kind = "f32"
        elif name == "pos.weight":
            expected_kind = "f16" if quant != "f32" else "f32"
        elif name == "pinyin_head.weight":
            expected_kind = "q8" if quant in ("q8", "q4") else quant
        else:
            expected_kind = quant
        assert info["kind_code"] == export_mod.KINDS[expected_kind], f"{name}: {info['kind_code']}"

        end_offset = ordered[idx + 1][1]["offset"] if idx + 1 < len(ordered) else len(payload)
        raw_slice = payload[info["offset"] : end_offset]
        if expected_kind == "f32":
            rec = np.frombuffer(raw_slice[: arr.size * 4], dtype="<f4").reshape(arr.shape)
            assert np.allclose(rec, arr, atol=0.0)
        elif expected_kind == "f16":
            rec = np.frombuffer(raw_slice[: arr.size * 2], dtype="<f2").astype(np.float32).reshape(arr.shape)
            assert np.allclose(rec, arr, atol=1e-3, rtol=1e-2)
        elif expected_kind == "q8":
            nblocks = arr.size // 32
            rec = _dequantize_q8_0(raw_slice[: nblocks * export_mod.Q8_0_BLOCK.itemsize], arr.size).reshape(arr.shape)
            scale = max(float(np.std(arr)), 1e-6)
            assert float(np.sqrt(np.mean((rec - arr) ** 2))) / scale < 0.02
        elif expected_kind == "q4":
            nblocks = arr.size // 32
            rec = _dequantize_q4_1(raw_slice[: nblocks * export_mod.Q4_1_BLOCK.itemsize], arr.size).reshape(arr.shape)
            scale = max(float(np.std(arr)), 1e-6)
            assert float(np.sqrt(np.mean((rec - arr) ** 2))) / scale < 0.12


def test_q8_0_and_q4_1_block_reconstruction_accuracy():
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, size=(16, 64)).astype(np.float32)

    q8_bytes = q8_0(x).tobytes()
    rec_q8 = _dequantize_q8_0(q8_bytes, x.size).reshape(x.shape)
    assert float(np.sqrt(np.mean((rec_q8 - x) ** 2))) < 0.01

    q4_bytes = q4_1(x).tobytes()
    rec_q4 = _dequantize_q4_1(q4_bytes, x.size).reshape(x.shape)
    assert float(np.sqrt(np.mean((rec_q4 - x) ** 2))) < 0.08

    # Zero block should not produce NaN or Inf.
    zeros = np.zeros((1, 32), dtype=np.float32)
    assert np.all(_dequantize_q8_0(q8_0(zeros).tobytes(), 32) == 0.0)
    assert np.all(_dequantize_q4_1(q4_1(zeros).tobytes(), 32) == 0.0)

    writer = GgufWriter()
    with pytest.raises(ValueError, match="multiple of 32"):
        writer.tensor("bad.weight", np.zeros((1, 17), dtype=np.float32), kind="q8")
    with pytest.raises(ValueError, match="Unknown quantization"):
        writer.tensor("bad.weight", np.zeros((1, 32), dtype=np.float32), kind="q2")


def test_export_cli_smoke(tmp_path):
    vocab = _tiny_vocab()
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    out_gguf = tmp_path / "cli_out.gguf"

    rc = export_mod.main(
        [
            "--vocab",
            str(vocab_path),
            "--out",
            str(out_gguf),
            "--quant",
            "q8",
            "--layers",
            "1",
            "--d",
            "64",
            "--ff",
            "128",
            "--heads",
            "4",
            "--include-poly-candidates",
        ]
    )
    assert rc == 0
    meta, _, _, _ = _parse_gguf_v3(out_gguf)
    assert meta["mili-yomi-zh.layers"] == 1
    assert "mili-yomi-zh.poly_candidates" in meta


def test_text_helpers_and_cpp_loader(tmp_path):
    assert norm_pinyin("  LV3 ") == "lv3"
    assert norm_pinyin("nu:4") == "nv4"
    assert norm_pinyin("lü2") == "lv2"
    assert strip_hanzi("今天是2026年，中国银行！") == "今天是年中国银行"

    clean, pos, ch = parse_cpp_line("中国银▁行▁很好")
    assert clean == "中国银行很好"
    assert pos == 3
    assert ch == "行"

    with pytest.raises(ValueError):
        parse_cpp_line("没有标记")
    with pytest.raises(ValueError):
        parse_cpp_line("▁银行▁")

    vocab = _tiny_vocab()
    char2id = {c: i for i, c in enumerate(vocab["chars"])}
    syl2id = {s: i for i, s in enumerate(vocab["syllables"])}
    assert encode_text("中X行", char2id, max_chars=2) == [char2id["中"], char2id["<unk>"]]

    sent_file = tmp_path / "mini.sent"
    lb_file = tmp_path / "mini.lb"
    sent_file.write_text("中国银▁行▁\n一人▁好▁大\n", encoding="utf-8")
    lb_file.write_text("hang2\nhao3\n", encoding="utf-8")
    rows = load_cpp_split(sent_file, lb_file, syl2id)
    assert len(rows) == 2
    assert rows[0]["text"] == "中国银行"
    assert rows[0]["polyphones"] == [[3, "行", "hang2"]]
    assert rows[1]["hanzi_key"] == "一人好大"


def test_datasets_collators_and_evaluators_smoke():
    torch.manual_seed(2)
    vocab = _tiny_vocab()
    char2id = {c: i for i, c in enumerate(vocab["chars"])}
    syl2id = {s: i for i, s in enumerate(vocab["syllables"])}

    gold_rows = [
        {"text": "中国银行", "hanzi_key": "中国银行", "polyphones": [[3, "行", "hang2"]]},
        {"text": "一人长大", "hanzi_key": "一人长大", "polyphones": [[2, "长", "zhang3"]]},
    ]
    distill_rows = [
        {
            "text": "好人行",
            "hanzi_key": "好人行",
            "polyphones": [[0, "好", "hao3", 0.9, [[7, 0.9], [8, 0.1]]]],
        }
    ]
    train_ds = student_mod.PolyphoneTrainDataset(
        gold_rows, distill_rows, char2id, syl2id, max_chars=16, gold_repeat=2
    )
    assert len(train_ds) == 5

    batch = student_mod.collate_poly_train([train_ds[0], train_ds[4]])
    char_ids, pad_mask, b_idx, pos_idx, c_ids, g_ids, is_gold, s_row, s_sid, s_prob = batch
    assert char_ids.shape == (2, 4)
    assert pad_mask[0].tolist() == [False, False, False, False]
    assert pad_mask[1].tolist() == [False, False, False, True]
    assert is_gold.tolist() == [True, False]
    assert s_row.tolist() == [1, 1]
    assert s_sid.tolist() == [7, 8]
    assert torch.allclose(s_prob, torch.tensor([0.9, 0.1]))

    eval_ds = student_mod.PolyphoneEvalDataset(gold_rows, char2id, syl2id, max_chars=16)
    eval_loader = DataLoader(eval_ds, batch_size=2, collate_fn=student_mod.collate_poly_eval)
    cfg = _tiny_config(vocab, layers=1)
    model = MiliYomiZh(cfg).eval()
    cand_table = build_cand_mask_table(vocab)
    correct, total, acc, preds, golds = student_mod.evaluate_poly(
        model, eval_loader, cand_table, torch.device("cpu"), collect_preds=True
    )
    assert total == 2
    assert 0 <= correct <= 2
    assert 0.0 <= acc <= 100.0
    assert len(preds) == len(golds) == 2

    prosody_rows = [
        {"text": "中国银行", "breaks": [0, 1, 0, 2]},
        {"text": "好人", "breaks": [0, 1]},
    ]
    pros_ds = student_mod.ProsodyDataset(prosody_rows, char2id, max_chars=16)
    pros_loader = DataLoader(pros_ds, batch_size=2, collate_fn=student_mod.collate_prosody)
    p_ids, p_mask, p_labels = next(iter(pros_loader))
    assert p_ids.shape == (2, 4)
    assert p_labels[1, 2:].tolist() == [-100, -100]

    metrics = student_mod.evaluate_prosody(model, pros_loader, torch.device("cpu"))
    assert set(metrics.keys()) == {"macro_f1_all3", "macro_f1_b1_b2", "per_class"}
    assert set(metrics["per_class"].keys()) == {"none", "#1", "#2"}
    assert metrics["per_class"]["#1"]["support"] == 2
    assert metrics["per_class"]["#2"]["support"] == 1


def test_teacher_and_distill_modules_work_without_transformers():
    """Verify teacher/distill components work cleanly with lazy transformers imports."""
    assert callable(teacher_mod.main)
    assert callable(distill_mod.main)

    vocab = _tiny_vocab()
    char2id = {c: i for i, c in enumerate(vocab["chars"])}
    syl2id = {s: i for i, s in enumerate(vocab["syllables"])}

    def fake_tokenizer(texts, **_kwargs):
        input_ids, offsets = [], []
        for text in texts:
            ids = [1] + [2 + i for i in range(len(text))] + [2]
            offs = [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]
            input_ids.append(ids)
            offsets.append(offs)
        return {"input_ids": input_ids, "offset_mapping": offsets}

    class DummyBackbone(nn.Module):
        def __init__(self, hidden: int = 32):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=hidden)
            self.emb = nn.Embedding(64, hidden)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    rows = [{"text": "中国银行", "hanzi_key": "中国银行", "polyphones": [[3, "行", "hang2"]]}]
    ds = teacher_mod.BertPolyphoneDataset(rows, fake_tokenizer, char2id, syl2id)
    assert ds.aligned_targets == 1 and ds.dropped_targets == 0
    loader = DataLoader(ds, batch_size=1, collate_fn=teacher_mod.collate_bert)
    teacher = teacher_mod.G2pWCppTeacher(
        "unused",
        vocab["vocab_size"],
        vocab["syllable_size"],
        backbone=DummyBackbone(32),
    )
    cand_table = build_cand_mask_table(vocab)
    correct, total, acc = teacher_mod.evaluate_teacher(teacher, loader, cand_table, torch.device("cpu"))
    assert total == 1 and correct in (0, 1) and 0.0 <= acc <= 100.0


def test_student_cli_smoke_and_leakage_guard(tmp_path):
    vocab = _tiny_vocab()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    train_rows = [
        {"text": "中国银行", "hanzi_key": "中国银行", "polyphones": [[3, "行", "hang2"]]},
        {"text": "一人长大", "hanzi_key": "一人长大", "polyphones": [[2, "长", "zhang3"]]},
    ]
    dev_rows = [
        {"text": "好人行", "hanzi_key": "好人行", "polyphones": [[2, "行", "xing2"]]},
    ]
    pros_train = [
        {"text": "中国银行", "hanzi_key": "中国银行", "breaks": [0, 1, 0, 2]},
    ]
    pros_val = [
        {"text": "好人行", "hanzi_key": "好人行", "breaks": [0, 1, 0]},
    ]
    for fname, rows in [
        ("cpp_train_clean.jsonl", train_rows),
        ("cpp_dev_clean.jsonl", dev_rows),
        ("prosody_train_clean.jsonl", pros_train),
        ("prosody_val_clean.jsonl", pros_val),
    ]:
        (data_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    out_dir = tmp_path / "run"
    rc = student_mod.main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--layers",
            "1",
            "--d",
            "64",
            "--ff",
            "128",
            "--heads",
            "4",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--gold-repeat",
            "1",
            "--num-workers",
            "0",
        ]
    )
    assert rc == 0
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "mili_yomi_zh_q8_0.gguf").exists()
    assert (out_dir / "mili_yomi_zh_q4_1.gguf").exists()
    summary = json.loads((out_dir / "student_summary.json").read_text(encoding="utf-8"))
    assert summary["dev_total"] == 1
    assert summary["prosody_val"] is not None

    # Passing a held-out file that overlaps training data must raise ValueError.
    held_path = tmp_path / "held.jsonl"
    held_path.write_text(json.dumps({"text": "中国银行"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps held-out"):
        student_mod.main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(tmp_path / "run_leak"),
                "--held-out-jsonl",
                str(held_path),
                "--layers",
                "1",
                "--d",
                "64",
                "--ff",
                "128",
                "--epochs",
                "1",
                "--num-workers",
                "0",
            ]
        )
