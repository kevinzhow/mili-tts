"""Unit tests for compact int16/float16 acoustic features, multi-worker prepare_features, and merge_m2_datasets."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import INT16_SCALE, AnnotatedDataset
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, pack_compact, prepare_features
from mili_tts.mili_tts_zh.text import annotation_identity
from mili_tts.mili_tts_zh.train import check_leakage

MERGE_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "merge_m2_datasets.py"


def _load_merge_module():
    spec = importlib.util.spec_from_file_location("merge_m2_datasets", MERGE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_dataset(root: Path, voice: str, clip_prefix: str, compact: bool, texts: dict[str, list[str]]) -> Path:
    cfg = Config(voices=(voice,))
    feat_dir = root / "features"
    ann_dir = root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(feat_dir / "features.json", {"fingerprint": cfg.acoustic_fingerprint, "fields": cfg.acoustic_config})
    ann_fp = f"fp-{clip_prefix}"
    counts = {}

    for split, txts in texts.items():
        (feat_dir / split).mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, txt in enumerate(txts):
            cid = f"{clip_prefix}_{split}_{idx}"
            frames = 40
            wave_f32 = torch.linspace(-0.8, 0.8, frames * cfg.hop, dtype=torch.float32)
            mel_f32 = torch.linspace(-6.0, -1.0, frames * cfg.n_mels, dtype=torch.float32).reshape(frames, cfg.n_mels)
            prosody = torch.zeros(frames, 3, dtype=torch.float32)
            prosody[:, 1] = 1.0
            prosody[:, 2] = -3.0
            sample = {"wave": wave_f32, "mel": mel_f32, "prosody": prosody}
            if compact:
                sample = pack_compact(sample)
            fname = f"{cid}.pt"
            torch.save(sample, feat_dir / split / fname)
            rows.append(
                {
                    "id": cid,
                    "split": split,
                    "speaker": voice,
                    "text": txt,
                    "text_hash": f"hash_{txt}",
                    "path": f"{split}/{fname}",
                    "frames": frames,
                    "symbols": "<bos> n i <eos>",
                    "tokens": [1, 16, 40, 2],
                    "stress": [0, 0, 3, 0],
                    "durations": [5, 10, 20, 5],
                    "qc": {"vowel_voiced": 1.0},
                    "provenance": {"origin": clip_prefix},
                    "acoustic": cfg.acoustic_fingerprint,
                    "input": annotation_identity(),
                    "annotation": ann_fp,
                }
            )
        (ann_dir / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[split] = len(rows)

    atomic_json(
        ann_dir / "annotations.json",
        {
            "identity": {"acoustic": cfg.acoustic_fingerprint, "input": annotation_identity()},
            "fingerprint": ann_fp,
            "complete": True,
            "counts": counts,
        },
    )
    (root / "voices.txt").write_text(f"{voice}\n", encoding="utf-8")
    atomic_json(root / "identity.json", {"name": clip_prefix, "data": [{"name": clip_prefix, "license": "Apache-2.0"}]})
    return root


def test_annotated_dataset_backward_compatible_compact_and_float32(tmp_path):
    """AnnotatedDataset loads both int16/float16 compact .pt and legacy float32 .pt with matching values."""
    ds_compact_dir = _make_fake_dataset(tmp_path / "compact", "spk_a", "c", compact=True, texts={"train": ["你好"]})
    ds_f32_dir = _make_fake_dataset(tmp_path / "f32", "spk_a", "f", compact=False, texts={"train": ["你好"]})
    cfg = Config(voices=("spk_a",))

    # Verify on-disk dtypes
    stored_c = torch.load(ds_compact_dir / "features/train/c_train_0.pt", map_location="cpu", weights_only=True)
    assert stored_c["wave"].dtype == torch.int16
    assert stored_c["mel"].dtype == torch.float16
    assert stored_c["prosody"].dtype == torch.float32

    ds_c = AnnotatedDataset(ds_compact_dir / "annotations/train.jsonl", cfg, cache_max_items=4)
    ds_f = AnnotatedDataset(ds_f32_dir / "annotations/train.jsonl", cfg, cache_max_items=4)

    # First read (cold) and second read (LRU cache hit)
    item_c1 = ds_c[0]
    item_c2 = ds_c[0]
    item_f1 = ds_f[0]

    assert item_c1["wave"].dtype == torch.float32
    assert item_c1["mel"].dtype == torch.float32
    assert torch.allclose(item_c1["wave"], item_c2["wave"], atol=1e-7)
    assert torch.allclose(item_c1["wave"], item_f1["wave"], atol=1.0 / INT16_SCALE + 1e-6)
    assert torch.allclose(item_c1["mel"], item_f1["mel"], atol=5e-3)
    assert torch.allclose(item_c1["prosody"], item_f1["prosody"], atol=1e-6)
    assert float(item_c1["wave"].abs().max()) <= 0.85


def test_prepare_features_compact_resumable_and_multiworker(tmp_path):
    """prepare_features writes int16/float16 compact .pt files with workers=2 and resumes cleanly."""
    sr = 24000
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    wav = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    rows = []
    for i in range(4):
        p = tmp_path / f"clip_{i}.wav"
        sf.write(p, wav, sr, subtype="PCM_16")
        rows.append({"id": f"utt_{i}", "text": f"测试{i}", "voice_id": "v1", "audio": str(p), "split": "train"})
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    out = tmp_path / "features"
    cfg = Config(voices=("v1",))
    ok, rej = prepare_features(src, out, "train", cfg, device="cpu", trim=False, compact=True, workers=2)
    assert (ok, rej) == (4, 0)
    pt_files = list((out / "train").glob("*.pt"))
    assert len(pt_files) == 4
    loaded = torch.load(pt_files[0], map_location="cpu", weights_only=True)
    assert loaded["wave"].dtype == torch.int16
    assert loaded["mel"].dtype == torch.float16
    assert loaded["prosody"].dtype == torch.float32

    # Second run is a no-op resume
    ok2, rej2 = prepare_features(src, out, "train", cfg, device="cpu", trim=False, compact=True, workers=2)
    assert (ok2, rej2) == (4, 0)


def test_merge_m2_datasets_hardlinks_and_leakage_checks(tmp_path):
    """merge_m2_datasets merges two corpora via hardlinks, passes AnnotatedDataset + check_leakage, and catches leakage."""
    mod = _load_merge_module()
    ds1 = _make_fake_dataset(
        tmp_path / "aishell3",
        "SSB0005",
        "aishell3",
        compact=True,
        texts={"train": ["北京天气不错", "明天去公园"], "validation": ["今天风很大"], "test": ["晚上吃面条"]},
    )
    ds2 = _make_fake_dataset(
        tmp_path / "suqing",
        "suqing",
        "custom",
        compact=False,
        texts={"train": ["欢迎来到东京", "语音合成测试"], "validation": ["早上好世界"], "test": ["晚安好梦"]},
    )
    cpp_file = tmp_path / "cpp_test.sent"
    cpp_file.write_text("专案组反复调查▁了▁结案报告。\n", encoding="utf-8")

    out = tmp_path / "m2_combined"
    res = mod.merge_datasets([ds1, ds2], out, exclude_texts=[cpp_file], verify=True)
    assert res["verified"] is True
    assert res["voices"] == 2
    assert res["splits"]["train"]["accepted"] == 4
    assert res["splits"]["validation"]["accepted"] == 2
    assert res["splits"]["test"]["accepted"] == 2
    assert res["link_counts"]["hardlinked"] == 8

    # Verify combined AnnotatedDataset loads both compact int16 and float32 features cleanly
    voices = tuple((out / "voices.txt").read_text(encoding="utf-8").splitlines())
    assert voices == ("SSB0005", "suqing")
    cfg = Config(voices=voices)
    train_ds = AnnotatedDataset(out / "annotations/train.jsonl", cfg, cache_max_items=8)
    val_ds = AnnotatedDataset(out / "annotations/validation.jsonl", cfg, cache_max_items=8)
    test_ds = AnnotatedDataset(out / "annotations/test.jsonl", cfg, cache_max_items=8)
    check_leakage(train_ds, val_ds)
    check_leakage(train_ds, test_ds)
    check_leakage(val_ds, test_ds)
    for i in range(len(train_ds)):
        item = train_ds[i]
        assert torch.isfinite(item["wave"]).all()
        assert float(item["wave"].abs().max()) <= 0.85

    # Idempotent re-run reuses hardlinks
    res2 = mod.merge_datasets([ds1, ds2], out, exclude_texts=[cpp_file], verify=True)
    assert res2["link_counts"]["reused"] == 8

    # Cross-split text_hash leakage must raise ValueError
    ds_leak = _make_fake_dataset(
        tmp_path / "leaky",
        "spk_leak",
        "leak",
        compact=True,
        texts={"train": ["今天风很大"], "validation": ["唯一文本"], "test": ["另一文本"]},
    )
    with pytest.raises(ValueError, match="cross-split text_hash leakage"):
        mod.merge_datasets([ds1, ds_leak], tmp_path / "bad_out")
