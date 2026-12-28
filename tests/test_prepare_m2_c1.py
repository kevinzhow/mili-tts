"""Unit tests for prepare_m2_c1.py (leakage filtering, split mapping, and exhaustive verification)."""
import importlib.util
import json
from pathlib import Path

import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, pack_compact
from mili_tts.mili_tts_zh.text import annotation_identity

PREPARE_C1_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_m2_c1.py"


def _load_c1_module():
    spec = importlib.util.spec_from_file_location("prepare_m2_c1", PREPARE_C1_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_build_splits_filters_explicit_cpp_and_reference_cross_split_leakage(tmp_path):
    mod = _load_c1_module()

    # Fake reference m2_aishell3 annotations
    ref_dir = tmp_path / "m2_aishell3"
    _write_jsonl(ref_dir / "annotations/train.jsonl", [{"id": "a1", "text": "今天天气很好", "text_hash": mod.text_hash("今天天气很好")}])
    _write_jsonl(ref_dir / "annotations/validation.jsonl", [{"id": "a2", "text": "验证集句子", "text_hash": mod.text_hash("验证集句子")}])
    _write_jsonl(ref_dir / "annotations/test.jsonl", [{"id": "a3", "text": "测试集句子", "text_hash": mod.text_hash("测试集句子")}])

    cpp_test = tmp_path / "test.sent"
    cpp_test.write_text("专案组▁反复▁调查。\n", encoding="utf-8")

    manifest = tmp_path / "accepted_manifest.jsonl"
    _write_jsonl(
        manifest,
        [
            {"utt_id": "c1_00001", "split": "train", "source": "cpp_train_apache2", "text": "正常的训练句子。", "wav_path": "/tmp/a.wav"},
            {"utt_id": "c1_05785", "split": "train", "source": "aishell3_train_apache2", "text": "显式排除一。", "wav_path": "/tmp/b.wav"},
            {"utt_id": "c1_06355", "split": "train", "source": "aishell3_train_apache2", "text": "显式排除二。", "wav_path": "/tmp/c.wav"},
            {"utt_id": "c1_00002", "split": "train", "source": "cpp_train_apache2", "text": "专案组反复调查。", "wav_path": "/tmp/d.wav"},
            {"utt_id": "c1_00003", "split": "train", "source": "aishell3_train_apache2", "text": "验证集句子。", "wav_path": "/tmp/e.wav"},
            {"utt_id": "c1_00004", "split": "train", "source": "aishell3_train_apache2", "text": "测试集句子。", "wav_path": "/tmp/f.wav"},
            {"utt_id": "c1_00005", "split": "val", "source": "aishell3_train_apache2", "text": "今天天气很好。", "wav_path": "/tmp/g.wav"},
            {"utt_id": "c1_00006", "split": "val", "source": "original_template", "text": "干净的验证句子。", "wav_path": "/tmp/h.wav"},
            {"utt_id": "c1_00007", "split": "test", "source": "original_template", "text": "干净的测试句子。", "wav_path": "/tmp/i.wav"},
        ],
    )

    out_dir = tmp_path / "m2_suqing"
    summary = mod.build_splits(manifest, cpp_test, out_dir, reference_m2_dir=ref_dir)

    assert summary["input_total"] == 9
    assert summary["clean_total"] == 3
    assert summary["excluded_counts"]["explicit_id"] == 2
    assert summary["excluded_counts"]["cpp_test_overlap"] == 1
    assert summary["excluded_counts"]["train_overlaps_ref_eval"] == 2
    assert summary["excluded_counts"]["eval_overlaps_ref_train"] == 1
    assert summary["splits"]["train"]["clips"] == 1
    assert summary["splits"]["validation"]["clips"] == 1
    assert summary["splits"]["test"]["clips"] == 1
    assert (out_dir / "voices.txt").read_text(encoding="utf-8").strip() == "suqing"
    assert (out_dir / "sources/validation.jsonl").exists()


def test_verify_dataset_checks_compact_dtypes_alignment_and_leakage(tmp_path):
    mod = _load_c1_module()
    out_dir = tmp_path / "m2_suqing"
    cfg = Config(voices=("suqing",))
    feat_dir = out_dir / "features"
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(feat_dir / "features.json", {"fingerprint": cfg.acoustic_fingerprint, "fields": cfg.acoustic_config})
    (out_dir / "voices.txt").write_text("suqing\n", encoding="utf-8")

    counts = {}
    for sp, txt in (("train", "训练一"), ("validation", "验证一"), ("test", "测试一")):
        (feat_dir / sp).mkdir(parents=True, exist_ok=True)
        frames = 40
        sample = pack_compact(
            {
                "wave": torch.linspace(-0.5, 0.5, frames * cfg.hop, dtype=torch.float32),
                "mel": torch.full((frames, cfg.n_mels), -2.0, dtype=torch.float32),
                "prosody": torch.zeros(frames, 3, dtype=torch.float32),
            }
        )
        fname = f"{sp}_0.pt"
        torch.save(sample, feat_dir / sp / fname)
        _write_jsonl(
            ann_dir / f"{sp}.jsonl",
            [
                {
                    "id": f"c1_{sp}_0",
                    "split": sp,
                    "speaker": "suqing",
                    "text": txt,
                    "text_hash": mod.text_hash(txt),
                    "path": f"{sp}/{fname}",
                    "frames": frames,
                    "symbols": "<bos> n i <eos>",
                    "tokens": [1, 16, 40, 2],
                    "stress": [0, 0, 3, 0],
                    "durations": [5, 10, 20, 5],
                    "qc": {"vowel_voiced": 1.0},
                    "provenance": {"origin": "custom_voice:test"},
                    "acoustic": cfg.acoustic_fingerprint,
                    "input": annotation_identity(),
                    "annotation": "fp-test",
                }
            ],
        )
        counts[sp] = 1

    atomic_json(
        ann_dir / "annotations.json",
        {
            "identity": {"acoustic": cfg.acoustic_fingerprint, "input": annotation_identity()},
            "fingerprint": "fp-test",
            "complete": True,
            "counts": counts,
        },
    )

    cpp_test = tmp_path / "test.sent"
    cpp_test.write_text("完全无关的句子。\n", encoding="utf-8")

    res = mod.verify_dataset(out_dir, cpp_test, reference_m2_dir=None)
    assert res["voice"] == "suqing"
    assert res["total_accepted"] == 3
    assert res["exhaustively_checked_items"] == 3
    assert res["nan_or_inf"] == 0
    assert res["cpp_overlap"] == 0
    assert res["check_leakage"] == "PASS"
