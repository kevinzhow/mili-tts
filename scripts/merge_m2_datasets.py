#!/usr/bin/env python3
"""Merge two or more prepared M2 mili-tts-zh datasets into one combined dataset in <5s via hardlinks."""
import argparse
from collections import Counter
import errno
import json
import os
from pathlib import Path
import re
import shutil
import time

from mili_tts.mili_tts_zh.config import Config, digest
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.prepare_zh_dataset import ANNOTATION_VERSION, SPLITS
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, read_jsonl
from mili_tts.mili_tts_zh.text import annotation_identity
from mili_tts.mili_tts_zh.train import check_leakage

HANZI_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")


def _link_or_copy(src: Path, dst: Path) -> str:
    """Hardlink src -> dst (0 extra bytes, stays inside dst root); fallback to atomic copy on EXDEV."""
    if dst.exists():
        if os.path.samefile(src, dst):
            return "reused"
        raise ValueError(f"feature path collision at {dst} (different source file than {src})")
    try:
        os.link(src, dst)
        return "hardlinked"
    except OSError as err:
        if err.errno != errno.EXDEV:
            raise
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return "copied"


def _load_exclude_texts(paths: list[Path]) -> tuple[set[str], set[str]]:
    clean, norm = set(), set()
    for p in paths:
        for ln in p.read_text(encoding="utf-8").splitlines():
            s = ln.replace("▁", "").strip()
            if s:
                clean.add(s)
                norm.add(HANZI_NORM_RE.sub("", s))
    return clean, norm


def merge_datasets(
    inputs: list[Path],
    output: Path,
    splits: tuple[str, ...] = SPLITS,
    exclude_texts: list[Path] | None = None,
    name: str = "mili-tts-zh-m2-combined",
    version: str = "m2-combined-v1",
    verify: bool = True,
) -> dict:
    """Merge prepared M2 dataset dirs (each containing features/, annotations/, voices.txt) into `output`."""
    t0 = time.monotonic()
    if not inputs:
        raise ValueError("at least one input dataset directory is required")
    inputs = [Path(p) for p in inputs]
    output = Path(output)
    expected_input = annotation_identity()

    acoustic_fp = None
    features_meta = None
    all_voices: set[str] = set()
    input_metas: list[tuple[Path, dict]] = []
    merged_credits: list[dict] = []

    for inp in inputs:
        ann_meta_path = inp / "annotations" / "annotations.json"
        feat_meta_path = inp / "features" / "features.json"
        voices_path = inp / "voices.txt"
        if not ann_meta_path.exists():
            raise ValueError(f"missing {ann_meta_path}")
        if not feat_meta_path.exists():
            raise ValueError(f"missing {feat_meta_path}")
        if not voices_path.exists():
            raise ValueError(f"missing {voices_path}")

        ann_meta = json.loads(ann_meta_path.read_text(encoding="utf-8"))
        if not ann_meta.get("complete"):
            raise ValueError(f"input dataset annotations incomplete: {inp}")
        feat_meta = json.loads(feat_meta_path.read_text(encoding="utf-8"))
        if acoustic_fp is None:
            acoustic_fp = feat_meta["fingerprint"]
            features_meta = feat_meta
        elif feat_meta["fingerprint"] != acoustic_fp:
            raise ValueError(f"acoustic fingerprint mismatch in {inp}: {feat_meta['fingerprint']} != {acoustic_fp}")

        if ann_meta["identity"].get("input") != expected_input:
            raise ValueError(f"input schema mismatch in {inp}: {ann_meta['identity'].get('input')} != {expected_input}")

        voices = [v.strip() for v in voices_path.read_text(encoding="utf-8").splitlines() if v.strip()]
        if not voices:
            raise ValueError(f"empty voices.txt in {inp}")
        all_voices.update(voices)
        input_metas.append((inp, ann_meta))

        id_path = inp / "identity.json"
        if id_path.exists():
            id_obj = json.loads(id_path.read_text(encoding="utf-8"))
            if isinstance(id_obj.get("data"), list):
                merged_credits.extend(id_obj["data"])
            else:
                merged_credits.append({"name": id_obj.get("name", inp.name), "source": str(inp.resolve())})
        else:
            merged_credits.append({"name": inp.name, "source": str(inp.resolve())})

    sorted_voices = tuple(sorted(all_voices))
    exclude_clean, exclude_norm = _load_exclude_texts(exclude_texts or [])

    seen_ids: set[str] = set()
    rows_by_split: dict[str, list[tuple[Path, dict]]] = {sp: [] for sp in splits}
    hashes_by_split: dict[str, set[str]] = {sp: set() for sp in splits}

    for inp, _ in input_metas:
        for sp in splits:
            sp_path = inp / "annotations" / f"{sp}.jsonl"
            if not sp_path.exists():
                continue
            for row in read_jsonl(sp_path):
                cid = row["id"]
                if cid in seen_ids:
                    raise ValueError(f"duplicate clip id {cid!r} across input datasets")
                seen_ids.add(cid)
                if row.get("acoustic") != acoustic_fp:
                    raise ValueError(f"row acoustic fingerprint mismatch on {cid} in {inp}")
                if row.get("input") != expected_input:
                    raise ValueError(f"row input schema mismatch on {cid} in {inp}")
                if row["speaker"] not in all_voices:
                    raise ValueError(f"unknown speaker {row['speaker']!r} on {cid} in {inp}")
                txt = row["text"].strip()
                if exclude_clean and (txt in exclude_clean or HANZI_NORM_RE.sub("", txt) in exclude_norm):
                    raise ValueError(f"excluded evaluation text leaked in {inp} clip {cid!r}: {txt[:80]}")
                rows_by_split[sp].append((inp, row))
                hashes_by_split[sp].add(row["text_hash"])

    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = hashes_by_split[a] & hashes_by_split[b]
            if overlap:
                raise ValueError(f"cross-split text_hash leakage between {a} and {b}: {len(overlap)} texts")

    ann_identity = {
        "annotation_version": ANNOTATION_VERSION,
        "acoustic": acoustic_fp,
        "input": expected_input,
        "merged_from": [
            {"path": str(inp.resolve()), "fingerprint": meta["fingerprint"], "counts": meta.get("counts", {})}
            for inp, meta in input_metas
        ],
    }
    fingerprint = digest(ann_identity)

    feat_out = output / "features"
    ann_out = output / "annotations"
    feat_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)
    atomic_json(feat_out / "features.json", features_meta)
    atomic_json(ann_out / "annotations.json", {"identity": ann_identity, "fingerprint": fingerprint, "complete": False})

    link_counts: Counter = Counter()
    summary_splits: dict[str, dict] = {}
    for sp in splits:
        (feat_out / sp).mkdir(parents=True, exist_ok=True)
        out_rows = []
        for inp, row in rows_by_split[sp]:
            src_feat = (inp / "features" / row["path"]).resolve()
            if not src_feat.exists():
                raise ValueError(f"missing feature file {src_feat} for clip {row['id']}")
            rel_path = f"{sp}/{Path(row['path']).name}"
            dst_feat = feat_out / rel_path
            mode = _link_or_copy(src_feat, dst_feat)
            link_counts[mode] += 1
            merged_row = dict(row)
            merged_row["split"] = sp
            merged_row["path"] = rel_path
            merged_row["annotation"] = fingerprint
            out_rows.append(merged_row)

        tmp = ann_out / f"{sp}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
        os.replace(tmp, ann_out / f"{sp}.jsonl")
        summary_splits[sp] = {
            "accepted": len(out_rows),
            "speakers": len({r["speaker"] for r in out_rows}),
            "unique_texts": len(hashes_by_split[sp]),
        }

    voices_tmp = output / "voices.txt.tmp"
    voices_tmp.write_text("\n".join(sorted_voices) + "\n", encoding="utf-8")
    os.replace(voices_tmp, output / "voices.txt")

    atomic_json(
        output / "identity.json",
        {
            "name": name,
            "version": version,
            "license": "Apache-2.0",
            "source": "merged M2 corpora",
            "data": merged_credits,
        },
    )
    atomic_json(ann_out / "summary.json", {"splits": summary_splits, "link_counts": dict(link_counts)})
    atomic_json(
        ann_out / "annotations.json",
        {
            "identity": ann_identity,
            "fingerprint": fingerprint,
            "complete": True,
            "counts": {sp: summary_splits[sp]["accepted"] for sp in splits},
        },
    )

    verified = False
    if verify:
        cfg = Config(voices=sorted_voices)
        loaded = {}
        for sp in splits:
            if summary_splits[sp]["accepted"] > 0:
                ds = AnnotatedDataset(ann_out / f"{sp}.jsonl", cfg, cache_max_items=16)
                _ = ds[0]
                loaded[sp] = ds
        if "train" in loaded and "validation" in loaded:
            check_leakage(loaded["train"], loaded["validation"])
        if "train" in loaded and "test" in loaded:
            check_leakage(loaded["train"], loaded["test"])
        if "validation" in loaded and "test" in loaded:
            check_leakage(loaded["validation"], loaded["test"])
        verified = True

    return {
        "output": str(output.resolve()),
        "voices": len(sorted_voices),
        "splits": summary_splits,
        "link_counts": dict(link_counts),
        "verified": verified,
        "wall_s": round(time.monotonic() - t0, 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Merge prepared M2 mili-tts-zh datasets into one combined dataset.")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="Input M2 dataset directories")
    parser.add_argument("--output", type=Path, required=True, help="Output merged dataset directory")
    parser.add_argument("--exclude-texts", type=Path, nargs="*", default=[], help="Optional text files (e.g. CPP test.sent) to assert 0 overlap")
    parser.add_argument("--name", default="mili-tts-zh-m2-combined")
    parser.add_argument("--version", default="m2-combined-v1")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    result = merge_datasets(
        inputs=args.inputs,
        output=args.output,
        exclude_texts=args.exclude_texts,
        name=args.name,
        version=args.version,
        verify=not args.no_verify,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
