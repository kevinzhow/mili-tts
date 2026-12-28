#!/usr/bin/env python3
"""Prepare clean custom-voice M2 dataset (leakage-filtered splits, M0+MFA alignment, compact CPU features, annotations)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.mfa_zh import build_zh_l1_mfa_dict, extract_syllables, parse_textgrid_tiers
from mili_tts.mili_tts_zh.prepare_zh_dataset import build_zh_annotations
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, prepare_features, read_jsonl
from mili_tts.mili_tts_zh.text import ZhFrontendClient
from mili_tts.mili_tts_zh.train import check_leakage

DEFAULT_MANIFEST = Path("data/c1_corpus/accepted_manifest.jsonl")
DEFAULT_CPP_TEST = Path("data/cpp/test.sent")
DEFAULT_AISHELL3_M2 = Path("data/m2_aishell3")
DEFAULT_OUT = Path("data/m2_custom_voice")
MFA_ENV_BIN = Path("mfa_env/bin")
MFA_ACOUSTIC = Path("mfa_models/mandarin_mfa.zip")

VOICE_ID = "suqing"
DEFAULT_EXCLUDE_IDS = frozenset({"c1_05785", "c1_06355"})
HANZI_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")
SPLIT_MAP = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
SPLITS = ("train", "validation", "test")


def norm_hanzi(text: str) -> str:
    return HANZI_NORM_RE.sub("", text.strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def load_cpp_texts(path: Path) -> tuple[set[str], set[str]]:
    raw = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clean = {ln.replace("▁", "").strip() for ln in raw}
    norm = {norm_hanzi(ln) for ln in clean}
    return clean, norm


def load_reference_splits(ref_dir: Path | None) -> dict[str, tuple[set[str], set[str]]]:
    """Load exact text_hash and stripped-Hanzi sets per split from a reference M2 dataset (e.g. m2_aishell3)."""
    out: dict[str, tuple[set[str], set[str]]] = {sp: (set(), set()) for sp in SPLITS}
    if ref_dir is None:
        return out
    ann_dir = Path(ref_dir) / "annotations"
    for sp in SPLITS:
        sp_path = ann_dir / f"{sp}.jsonl"
        if not sp_path.exists():
            continue
        exact_hashes, norm_texts = out[sp]
        for row in read_jsonl(sp_path):
            txt = row["text"].strip()
            exact_hashes.add(row.get("text_hash") or text_hash(txt))
            norm_texts.add(norm_hanzi(txt))
    return out


def build_splits(
    manifest_path: Path,
    cpp_path: Path,
    out_dir: Path,
    reference_m2_dir: Path | None = DEFAULT_AISHELL3_M2,
    exclude_ids: set[str] | frozenset[str] = DEFAULT_EXCLUDE_IDS,
    voice_id: str = VOICE_ID,
) -> dict:
    """Filter C1 accepted_manifest.jsonl against leakage gates and preserve deterministic train/validation/test splits."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    cpp_clean, cpp_norm = load_cpp_texts(cpp_path)
    ref_splits = load_reference_splits(reference_m2_dir)
    ref_eval_hashes = ref_splits["validation"][0] | ref_splits["test"][0]
    ref_eval_norm = ref_splits["validation"][1] | ref_splits["test"][1]
    ref_train_hashes, ref_train_norm = ref_splits["train"]

    total_input = 0
    excluded: dict[str, list[str]] = {
        "explicit_id": [],
        "cpp_test_overlap": [],
        "train_overlaps_ref_eval": [],
        "eval_overlaps_ref_train": [],
        "duplicate_text_cross_split": [],
    }
    split_rows: dict[str, list[dict]] = {sp: [] for sp in SPLITS}
    seen_ids: set[str] = set()

    for row in read_jsonl(manifest_path):
        total_input += 1
        uid = row["utt_id"]
        if uid in seen_ids:
            raise ValueError(f"duplicate utt_id {uid!r} in {manifest_path}")
        seen_ids.add(uid)

        raw_split = row["split"]
        if raw_split not in SPLIT_MAP:
            raise ValueError(f"unexpected split {raw_split!r} on {uid}")
        sp = SPLIT_MAP[raw_split]

        txt = row["text"].strip()
        th = text_hash(txt)
        nh = norm_hanzi(txt)

        if uid in exclude_ids:
            excluded["explicit_id"].append(uid)
            continue
        if txt in cpp_clean or nh in cpp_norm:
            excluded["cpp_test_overlap"].append(uid)
            continue
        if sp == "train" and (th in ref_eval_hashes or nh in ref_eval_norm):
            excluded["train_overlaps_ref_eval"].append(uid)
            continue
        if sp in ("validation", "test") and (th in ref_train_hashes or nh in ref_train_norm):
            excluded["eval_overlaps_ref_train"].append(uid)
            continue

        audio_path = Path(row["wav_path"])
        if not audio_path.is_absolute():
            audio_path = (manifest_path.parent / audio_path).resolve()

        split_rows[sp].append(
            {
                "id": uid,
                "text": txt,
                "voice_id": voice_id,
                "audio": str(audio_path),
                "split": sp,
                "text_id": uid,
                "origin": f"custom_voice:{row.get('source', 'unknown')}",
                "source_license": "Apache-2.0",
                "accent": "north",
                "gender": "female",
                "age_group": "young",
            }
        )

    # Verify 0 internal cross-split collisions (both exact text_hash and stripped-Hanzi).
    exact_by_sp = {sp: {text_hash(r["text"]) for r in rows} for sp, rows in split_rows.items()}
    norm_by_sp = {sp: {norm_hanzi(r["text"]) for r in rows} for sp, rows in split_rows.items()}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not (exact_by_sp[a] & exact_by_sp[b]), f"internal exact text_hash collision {a} & {b}"
            assert not (norm_by_sp[a] & norm_by_sp[b]), f"internal stripped-Hanzi collision {a} & {b}"

    # Verify 0 cross-split collisions against reference M2 dataset (both exact and stripped-Hanzi).
    assert not (exact_by_sp["train"] & ref_eval_hashes), "train overlaps reference eval (exact)"
    assert not (norm_by_sp["train"] & ref_eval_norm), "train overlaps reference eval (stripped-Hanzi)"
    eval_exact = exact_by_sp["validation"] | exact_by_sp["test"]
    eval_norm = norm_by_sp["validation"] | norm_by_sp["test"]
    assert not (eval_exact & ref_train_hashes), "eval overlaps reference train (exact)"
    assert not (eval_norm & ref_train_norm), "eval overlaps reference train (stripped-Hanzi)"

    sources_dir = out_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in split_rows.items():
        rows.sort(key=lambda r: r["id"])
        tmp = sources_dir / f"{sp}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, sources_dir / f"{sp}.jsonl")

    voices_tmp = out_dir / "voices.txt.tmp"
    voices_tmp.write_text(f"{voice_id}\n", encoding="utf-8")
    os.replace(voices_tmp, out_dir / "voices.txt")

    clean_total = sum(len(rows) for rows in split_rows.values())
    identity = {
        "name": f"mili-tts-zh-{voice_id}",
        "version": "m2-custom-v1",
        "license": "Apache-2.0",
        "source": "Custom Mandarin voice corpus (accepted_manifest.jsonl)",
        "data": [
            {
                "name": f"Custom Mandarin Voice ({voice_id})",
                "source": str(manifest_path.resolve()),
                "license": "Apache-2.0",
                "speakers": 1,
                "utterances": clean_total,
            }
        ],
    }
    atomic_json(out_dir / "identity.json", identity)

    summary = {
        "input_total": total_input,
        "clean_total": clean_total,
        "excluded_total": total_input - clean_total,
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "excluded_ids": {k: sorted(v) for k, v in excluded.items() if v},
        "unique_texts": len(exact_by_sp["train"] | exact_by_sp["validation"] | exact_by_sp["test"]),
        "speakers": 1,
        "voice_id": voice_id,
        "splits": {
            sp: {
                "clips": len(rows),
                "unique_texts": len(exact_by_sp[sp]),
                "speakers": 1 if rows else 0,
                "origins": dict(Counter(r["origin"] for r in rows)),
            }
            for sp, rows in split_rows.items()
        },
        "cpp_overlap": 0,
        "cross_split_text_hash_collisions": 0,
        "cross_split_stripped_hanzi_collisions_vs_reference": 0,
    }
    atomic_json(out_dir / "split_summary.json", summary)
    return summary


def run_mfa_alignment(
    out_dir: Path,
    jobs: int = 6,
    shard_size: int = 1500,
    beam: int = 100,
    retry_beam: int = 400,
    mfa_env_bin: Path = MFA_ENV_BIN,
    mfa_acoustic: Path = MFA_ACOUSTIC,
) -> dict:
    """Run resumable CPU MFA mandarin_mfa v3.0 forced alignment using zero-OOV M0 zh_l1_mfa.dict."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    mfa_work = out_dir / "mfa_work"
    shards_out = mfa_work / "shards"
    mfa_work.mkdir(parents=True, exist_ok=True)
    shards_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sp in SPLITS:
        rows.extend(read_jsonl(out_dir / "sources" / f"{sp}.jsonl"))
    rows.sort(key=lambda r: r["id"])

    fe = ZhFrontendClient()
    fe_results = fe.phonemize_batch([r["text"] for r in rows])

    items = []
    used_syllables: set[tuple[str, str, int]] = set()
    skipped_m0 = 0
    for row, res in zip(rows, fe_results):
        try:
            syls = extract_syllables(res.symbols, res.tones)
        except ValueError:
            skipped_m0 += 1
            continue
        if not syls:
            skipped_m0 += 1
            continue
        for s in syls:
            used_syllables.add((s.initial, s.final, s.tone))
        items.append(
            {
                "id": row["id"],
                "speaker": row["voice_id"],
                "audio": Path(row["audio"]),
                "lab": " ".join(s.mfa_word for s in syls),
            }
        )

    dict_path = mfa_work / "zh_l1_mfa.dict"
    n_dict_lines = build_zh_l1_mfa_dict(mfa_acoustic, dict_path, syllables=used_syllables)
    cfg_path = mfa_work / "align_cfg.yaml"
    cfg_path.write_text(f"beam: {beam}\nretry_beam: {retry_beam}\n", encoding="utf-8")

    shards = [items[i : i + shard_size] for i in range(0, len(items), shard_size)]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PATH"] = f"{mfa_env_bin}:{env.get('PATH', '')}"
    env["TMPDIR"] = str(mfa_work / "tmp")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    total_expected = 0
    total_aligned = 0
    shard_stats = []

    for sidx, shard_items in enumerate(shards):
        shard_jsonl = shards_out / f"shard_{sidx:03d}.jsonl"
        shard_meta = shards_out / f"shard_{sidx:03d}.meta.json"
        total_expected += len(shard_items)

        if shard_jsonl.exists() and shard_meta.exists():
            meta = json.loads(shard_meta.read_text(encoding="utf-8"))
            if meta.get("complete") and meta.get("expected") == len(shard_items):
                total_aligned += meta["aligned"]
                shard_stats.append(meta)
                print(
                    f"[mfa shard {sidx:02d}/{len(shards)-1:02d}] CACHED aligned={meta['aligned']}/{meta['expected']}",
                    flush=True,
                )
                continue

        corpus_dir = mfa_work / f"corpus_{sidx:03d}"
        tg_dir = mfa_work / f"tg_{sidx:03d}"
        tmp_dir = mfa_work / f"tmp_{sidx:03d}"
        for d in (corpus_dir, tg_dir, tmp_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        for it in shard_items:
            spk_dir = corpus_dir / it["speaker"]
            spk_dir.mkdir(exist_ok=True)
            os.symlink(it["audio"], spk_dir / f"{it['id']}.wav")
            (spk_dir / f"{it['id']}.lab").write_text(it["lab"] + "\n", encoding="utf-8")

        shard_env = dict(env)
        shard_env["MFA_ROOT_DIR"] = str(tmp_dir)
        cmd = [
            str(mfa_env_bin / "mfa"),
            "align",
            "--clean",
            "--no_use_postgres",
            "--no_tokenization",
            "-j",
            str(jobs),
            "--config_path",
            str(cfg_path),
            "-t",
            str(tmp_dir),
            str(corpus_dir),
            str(dict_path),
            str(mfa_acoustic),
            str(tg_dir),
        ]
        t_s = time.perf_counter()
        proc = subprocess.run(cmd, env=shard_env, capture_output=True, text=True)
        wall = time.perf_counter() - t_s
        if proc.returncode != 0:
            raise RuntimeError(
                f"MFA align failed on shard {sidx} (rc={proc.returncode})\n"
                f"STDOUT tail:\n{proc.stdout[-1500:]}\nSTDERR tail:\n{proc.stderr[-1500:]}"
            )

        tmp_out = shard_jsonl.with_suffix(".jsonl.tmp")
        aligned_count = 0
        with tmp_out.open("w", encoding="utf-8") as out_f:
            for tg in sorted(tg_dir.rglob("*.TextGrid")):
                words, phones = parse_textgrid_tiers(tg)
                if not words or not phones:
                    continue
                rec = {
                    "id": tg.stem,
                    "speaker": tg.parent.name,
                    "words": [[round(a, 4), round(b, 4), w] for a, b, w in words],
                    "phones": [[round(a, 4), round(b, 4), p] for a, b, p in phones],
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                aligned_count += 1
        os.replace(tmp_out, shard_jsonl)

        for d in (corpus_dir, tg_dir, tmp_dir):
            shutil.rmtree(d, ignore_errors=True)

        meta = {
            "shard": sidx,
            "expected": len(shard_items),
            "aligned": aligned_count,
            "failed": len(shard_items) - aligned_count,
            "pass_rate": round(aligned_count / max(len(shard_items), 1), 5),
            "wall_s": round(wall, 2),
            "complete": True,
        }
        atomic_json(shard_meta, meta)
        shard_stats.append(meta)
        total_aligned += aligned_count
        print(
            f"[mfa shard {sidx:02d}/{len(shards)-1:02d}] aligned={aligned_count}/{len(shard_items)} "
            f"({meta['pass_rate']*100:.2f}%) in {wall:.1f}s",
            flush=True,
        )

    merged_tmp = out_dir / "mfa_alignments.jsonl.tmp"
    merged_lines = 0
    with merged_tmp.open("w", encoding="utf-8") as out_f:
        for sidx in range(len(shards)):
            with (shards_out / f"shard_{sidx:03d}.jsonl").open(encoding="utf-8") as in_f:
                for ln in in_f:
                    if ln.strip():
                        out_f.write(ln)
                        merged_lines += 1
    os.replace(merged_tmp, out_dir / "mfa_alignments.jsonl")

    # Clean up temporary mfa_work directory once merged alignments are persisted atomically.
    shutil.rmtree(mfa_work, ignore_errors=True)

    summary = {
        "num_shards": len(shards),
        "skipped_m0": skipped_m0,
        "expected_utterances": total_expected,
        "aligned_utterances": total_aligned,
        "merged_lines": merged_lines,
        "failed_utterances": total_expected - total_aligned,
        "pass_rate": round(total_aligned / max(total_expected, 1), 5),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "beam": beam,
        "retry_beam": retry_beam,
        "jobs": jobs,
        "dict_entries": n_dict_lines,
        "unique_m0_syllables": len(used_syllables),
        "shards": shard_stats,
    }
    atomic_json(out_dir / "mfa_run_summary.json", summary)
    return summary


def verify_dataset(
    out_dir: Path,
    cpp_path: Path,
    reference_m2_dir: Path | None = DEFAULT_AISHELL3_M2,
    expected_voice: str = VOICE_ID,
) -> dict:
    """Exhaustively verify every .pt file and annotation in out_dir (zero NaN/Inf, exact alignment, 0 leakage)."""
    out_dir = Path(out_dir)
    voices = tuple(v.strip() for v in (out_dir / "voices.txt").read_text(encoding="utf-8").splitlines() if v.strip())
    assert voices == (expected_voice,), f"expected voices == ({expected_voice!r},), got {voices!r}"
    cfg = Config(voices=voices)
    ann_dir = out_dir / "annotations"
    feat_dir = out_dir / "features"

    datasets = {
        sp: AnnotatedDataset(ann_dir / f"{sp}.jsonl", cfg, cache_max_items=64)
        for sp in SPLITS
    }
    check_leakage(datasets["train"], datasets["validation"])
    check_leakage(datasets["train"], datasets["test"])
    check_leakage(datasets["validation"], datasets["test"])

    cpp_clean, cpp_norm = load_cpp_texts(cpp_path)
    ref_splits = load_reference_splits(reference_m2_dir)
    ref_eval_hashes = ref_splits["validation"][0] | ref_splits["test"][0]
    ref_eval_norm = ref_splits["validation"][1] | ref_splits["test"][1]
    ref_train_hashes, ref_train_norm = ref_splits["train"]

    cpp_hits = 0
    ref_cross_hits = 0
    checked_items = 0
    total_frames = 0

    for sp, ds in datasets.items():
        for i, row in enumerate(ds.rows):
            assert row["speaker"] == expected_voice, f"unexpected speaker {row['speaker']!r} in {sp}[{i}]"
            t = row["text"].strip()
            th = row["text_hash"]
            nh = norm_hanzi(t)
            if t in cpp_clean or nh in cpp_norm:
                cpp_hits += 1
            if sp == "train" and (th in ref_eval_hashes or nh in ref_eval_norm):
                ref_cross_hits += 1
            if sp in ("validation", "test") and (th in ref_train_hashes or nh in ref_train_norm):
                ref_cross_hits += 1

            # Verify on-disk compact dtypes
            stored = torch.load(feat_dir / row["path"], map_location="cpu", weights_only=True)
            assert stored["wave"].dtype == torch.int16, f"wave dtype {stored['wave'].dtype} != int16 on {row['id']}"
            assert stored["mel"].dtype == torch.float16, f"mel dtype {stored['mel'].dtype} != float16 on {row['id']}"
            assert stored["prosody"].dtype == torch.float32, f"prosody dtype {stored['prosody'].dtype} != float32 on {row['id']}"

            # Verify decoded AnnotatedDataset item & exact frame alignment
            item = ds[i]
            frames = int(row["frames"])
            assert sum(row["durations"]) == frames, f"duration sum mismatch on {row['id']}"
            assert item["mel"].shape == (frames, cfg.n_mels), f"mel shape mismatch on {row['id']}"
            assert item["prosody"].shape == (frames, 3), f"prosody shape mismatch on {row['id']}"
            assert item["wave"].shape == (frames * cfg.hop,), f"wave shape mismatch on {row['id']}"
            assert item["wave"].dtype == torch.float32
            assert item["mel"].dtype == torch.float32
            for k in ("wave", "mel", "prosody", "pitch_trusted"):
                assert torch.isfinite(item[k]).all(), f"non-finite {k} in {sp}[{i}] ({row['id']})"
            assert float(item["wave"].abs().max()) <= 1.05, f"wave amplitude > 1.05 on {row['id']}"

            checked_items += 1
            total_frames += frames

    assert cpp_hits == 0, f"CPP overlap found: {cpp_hits}"
    assert ref_cross_hits == 0, f"reference cross-split overlap found: {ref_cross_hits}"

    trimmed_hours = round(total_frames * cfg.hop / cfg.sample_rate / 3600.0, 4)
    return {
        "voice": expected_voice,
        "counts": {sp: len(ds) for sp, ds in datasets.items()},
        "total_accepted": checked_items,
        "trimmed_hours": trimmed_hours,
        "check_leakage": "PASS",
        "cpp_overlap": cpp_hits,
        "reference_cross_split_overlap": ref_cross_hits,
        "exhaustively_checked_items": checked_items,
        "nan_or_inf": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare compact M2 dataset for a custom Mandarin voice.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cpp-test", type=Path, default=DEFAULT_CPP_TEST)
    parser.add_argument("--reference-m2", type=Path, default=DEFAULT_AISHELL3_M2)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stage", choices=("split", "mfa", "features", "annotations", "verify", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mfa-jobs", type=int, default=6)
    parser.add_argument("--mfa-shard-size", type=int, default=1500)
    args = parser.parse_args(argv)

    if args.stage in ("split", "all"):
        s = build_splits(args.manifest, args.cpp_test, args.out, reference_m2_dir=args.reference_m2)
        print("SPLIT:", json.dumps(s, ensure_ascii=False, indent=2), flush=True)

    if args.stage in ("mfa", "all"):
        m = run_mfa_alignment(args.out, jobs=args.mfa_jobs, shard_size=args.mfa_shard_size)
        print("MFA:", json.dumps({k: v for k, v in m.items() if k != "shards"}, ensure_ascii=False, indent=2), flush=True)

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
            args.out / "mfa_alignments.jsonl",
            args.out / "annotations",
            cfg,
            fe,
            splits=SPLITS,
        )
        ann_wall = round(time.monotonic() - t0, 2)
        atomic_json(args.out / "annotations_run_summary.json", {"wall_s": ann_wall, "splits": ann_summary})
        print(
            "ANNOTATIONS:",
            json.dumps({"wall_s": ann_wall, "counts": {k: v["accepted"] for k, v in ann_summary.items()}}, indent=2),
            flush=True,
        )

    if args.stage in ("verify", "all"):
        v = verify_dataset(args.out, args.cpp_test, reference_m2_dir=args.reference_m2)
        atomic_json(args.out / "verify_summary.json", v)
        print("VERIFY:", json.dumps(v, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
