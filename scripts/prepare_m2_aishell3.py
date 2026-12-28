#!/usr/bin/env python3
"""Prepare clean AISHELL-3 north M2 dataset (text_hash-disjoint splits, compact CPU features, M0+MFA annotations)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.prepare_zh_dataset import build_zh_annotations
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, prepare_features, read_jsonl
from mili_tts.mili_tts_zh.text import ZhFrontendClient
from mili_tts.mili_tts_zh.train import check_leakage

AISHELL3_DIR = Path("data/aishell3")
CPP_TEST_SENT = Path("data/cpp/test.sent")
DEFAULT_OUT = Path("data/m2_aishell3")
HANZI_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")


def load_cpp_texts(path: Path) -> tuple[set[str], set[str]]:
    raw = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clean = {ln.replace("▁", "").strip() for ln in raw}
    norm = {HANZI_NORM_RE.sub("", ln) for ln in clean}
    return clean, norm


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def build_splits(
    manifest_path: Path,
    flagged_path: Path,
    cpp_path: Path,
    out_dir: Path,
    val_target: int = 950,
    test_target: int = 950,
    seed: int = 42,
) -> dict:
    """Filter AISHELL-3 to clean north speakers, verify 0 CPP overlap, and create text_hash-disjoint splits."""
    flagged = {r["id"] for r in read_jsonl(flagged_path)}
    cpp_clean, cpp_norm = load_cpp_texts(cpp_path)

    north_total = 0
    excluded_flagged = 0
    excluded_cpp = 0
    clean_rows = []
    for row in read_jsonl(manifest_path):
        if row.get("accent") != "north":
            continue
        north_total += 1
        if row["id"] in flagged:
            excluded_flagged += 1
            continue
        txt = row["text"].strip()
        if txt in cpp_clean or HANZI_NORM_RE.sub("", txt) in cpp_norm:
            excluded_cpp += 1
            continue
        audio_path = Path(row["audio"])
        if not audio_path.is_absolute():
            audio_path = (manifest_path.parent / audio_path).resolve()
        clean_rows.append(
            {
                "id": row["id"],
                "text": txt,
                "text_hash": text_hash(txt),
                "voice_id": row["speaker"],
                "audio": str(audio_path),
                "origin": "aishell3",
                "source_license": "Apache-2.0",
                "accent": row.get("accent", "north"),
                "gender": row.get("gender", ""),
                "age_group": row.get("age_group", ""),
                "duration_s": row.get("duration_s", 0.0),
            }
        )

    # Group by text_hash to guarantee 0 text_hash overlap across splits.
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in clean_rows:
        by_hash[r["text_hash"]].append(r)

    rng = random.Random(seed)
    speakers = sorted({r["voice_id"] for r in clean_rows})

    # Collect singleton text_hash groups per speaker for balanced val/test selection.
    singletons_by_speaker: dict[str, list[str]] = defaultdict(list)
    for h, grp in by_hash.items():
        if len(grp) == 1:
            singletons_by_speaker[grp[0]["voice_id"]].append(h)
    for spk in speakers:
        singletons_by_speaker[spk].sort()
        rng.shuffle(singletons_by_speaker[spk])

    assigned_hash: dict[str, str] = {}

    def _pick_balanced(split_name: str, target: int) -> int:
        picked = 0
        # Keep at least 20 clips per speaker for train.
        spk_order = list(speakers)
        while picked < target:
            progressed = False
            for spk in spk_order:
                if picked >= target:
                    break
                pool = singletons_by_speaker[spk]
                while pool and pool[-1] in assigned_hash:
                    pool.pop()
                if len(pool) <= 20:
                    continue
                h = pool.pop()
                assigned_hash[h] = split_name
                picked += 1
                progressed = True
            if not progressed:
                break
        return picked

    _pick_balanced("validation", val_target)
    _pick_balanced("test", test_target)

    split_rows: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for r in clean_rows:
        sp = assigned_hash.get(r["text_hash"], "train")
        entry = {k: v for k, v in r.items() if k not in ("text_hash", "duration_s")}
        entry["split"] = sp
        split_rows[sp].append(entry)

    # Strict invariants: 0 text_hash collisions and all speakers present in train.
    hashes = {sp: {text_hash(r["text"]) for r in rows} for sp, rows in split_rows.items()}
    assert not (hashes["train"] & hashes["validation"]), "train/validation text_hash collision"
    assert not (hashes["train"] & hashes["test"]), "train/test text_hash collision"
    assert not (hashes["validation"] & hashes["test"]), "validation/test text_hash collision"
    train_speakers = {r["voice_id"] for r in split_rows["train"]}
    assert train_speakers == set(speakers), "missing speaker in train split"

    sources_dir = out_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in split_rows.items():
        rows.sort(key=lambda r: r["id"])
        tmp = sources_dir / f"{sp}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, sources_dir / f"{sp}.jsonl")

    voices_tmp = out_dir / "voices.txt.tmp"
    voices_tmp.write_text("\n".join(speakers) + "\n", encoding="utf-8")
    os.replace(voices_tmp, out_dir / "voices.txt")

    identity = {
        "name": "mili-tts-zh-aishell3-north",
        "version": "m2-aishell3-v1",
        "license": "Apache-2.0",
        "source": "AISHELL-3 north (OpenSLR SLR93)",
        "data": [
            {
                "name": "AISHELL-3 (north accent subset)",
                "source": "https://www.openslr.org/93/",
                "license": "Apache-2.0",
                "speakers": len(speakers),
                "utterances": len(clean_rows),
            }
        ],
    }
    atomic_json(out_dir / "identity.json", identity)

    summary = {
        "north_total": north_total,
        "excluded_flagged_noisy": excluded_flagged,
        "excluded_cpp_overlap": excluded_cpp,
        "clean_total": len(clean_rows),
        "unique_texts": len(by_hash),
        "speakers": len(speakers),
        "splits": {
            sp: {
                "clips": len(rows),
                "unique_texts": len(hashes[sp]),
                "speakers": len({r["voice_id"] for r in rows}),
                "min_per_speaker": min(Counter(r["voice_id"] for r in rows).values()),
                "max_per_speaker": max(Counter(r["voice_id"] for r in rows).values()),
            }
            for sp, rows in split_rows.items()
        },
        "cpp_overlap": 0,
        "cross_split_text_hash_collisions": 0,
    }
    atomic_json(out_dir / "split_summary.json", summary)
    return summary


def verify_dataset(out_dir: Path, cpp_path: Path) -> dict:
    voices = tuple(v.strip() for v in (out_dir / "voices.txt").read_text(encoding="utf-8").splitlines() if v.strip())
    cfg = Config(voices=voices)
    ann_dir = out_dir / "annotations"
    datasets = {
        sp: AnnotatedDataset(ann_dir / f"{sp}.jsonl", cfg, cache_max_items=64)
        for sp in ("train", "validation", "test")
    }
    check_leakage(datasets["train"], datasets["validation"])
    check_leakage(datasets["train"], datasets["test"])
    check_leakage(datasets["validation"], datasets["test"])

    cpp_clean, cpp_norm = load_cpp_texts(cpp_path)
    cpp_hits = 0
    for ds in datasets.values():
        for r in ds.rows:
            t = r["text"].strip()
            if t in cpp_clean or HANZI_NORM_RE.sub("", t) in cpp_norm:
                cpp_hits += 1
    assert cpp_hits == 0, f"CPP overlap found: {cpp_hits}"

    # Load real items from each split to verify finite tensors & valid shapes.
    rng = random.Random(123)
    checked = 0
    for sp, ds in datasets.items():
        idxs = sorted(set([0, len(ds) - 1] + [rng.randrange(len(ds)) for _ in range(min(32, len(ds)))]))
        for i in idxs:
            item = ds[i]
            for k in ("wave", "mel", "prosody", "pitch_trusted"):
                assert torch.isfinite(item[k]).all(), f"non-finite {k} in {sp}[{i}]"
            assert item["wave"].dtype == torch.float32
            assert item["mel"].dtype == torch.float32
            assert float(item["wave"].abs().max()) <= 1.05
            checked += 1

    return {
        "counts": {sp: len(ds) for sp, ds in datasets.items()},
        "check_leakage": "PASS",
        "cpp_overlap": cpp_hits,
        "spot_checked_items": checked,
        "nan_or_inf": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stage", choices=("split", "features", "annotations", "verify", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-target", type=int, default=950)
    parser.add_argument("--test-target", type=int, default=950)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    assert not torch.cuda.is_available(), "REFUSING TO RUN WITH CUDA AVAILABLE!"

    if args.stage in ("split", "all"):
        s = build_splits(
            AISHELL3_DIR / "manifest.jsonl",
            AISHELL3_DIR / "flagged_noisy_utterances.jsonl",
            CPP_TEST_SENT,
            args.out,
            val_target=args.val_target,
            test_target=args.test_target,
            seed=args.seed,
        )
        print("SPLIT:", json.dumps(s, ensure_ascii=False, indent=2), flush=True)

    voices = tuple(v.strip() for v in (args.out / "voices.txt").read_text(encoding="utf-8").splitlines() if v.strip())
    cfg = Config(voices=voices)

    if args.stage in ("features", "all"):
        t0 = time.monotonic()
        feat_summary = {}
        for sp in ("validation", "test", "train"):
            st0 = time.monotonic()
            ok, rej = prepare_features(
                args.out / "sources" / f"{sp}.jsonl",
                args.out / "features",
                sp,
                cfg,
                device="cpu",
                trim=True,
                compact=True,
                workers=args.workers,
            )
            feat_summary[sp] = {"accepted": ok, "rejected": rej, "wall_s": round(time.monotonic() - st0, 2)}
        feat_summary["total_wall_s"] = round(time.monotonic() - t0, 2)
        atomic_json(args.out / "features_run_summary.json", feat_summary)
        print("FEATURES:", json.dumps(feat_summary, ensure_ascii=False, indent=2), flush=True)

    if args.stage in ("annotations", "all"):
        t0 = time.monotonic()
        fe = ZhFrontendClient()
        ann_summary = build_zh_annotations(
            args.out / "features",
            AISHELL3_DIR / "mfa_alignments.jsonl",
            args.out / "annotations",
            cfg,
            fe,
            splits=("train", "validation", "test"),
        )
        ann_wall = round(time.monotonic() - t0, 2)
        atomic_json(args.out / "annotations_run_summary.json", {"wall_s": ann_wall, "splits": ann_summary})
        print("ANNOTATIONS:", json.dumps({"wall_s": ann_wall, "counts": {k: v["accepted"] for k, v in ann_summary.items()}}, indent=2), flush=True)

    if args.stage in ("verify", "all"):
        v = verify_dataset(args.out, CPP_TEST_SENT)
        atomic_json(args.out / "verify_summary.json", v)
        print("VERIFY:", json.dumps(v, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
