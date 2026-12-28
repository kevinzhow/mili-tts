"""Join prepared 24 kHz features + M0 zh-frontend outputs + MFA alignments into mili-tts-zh annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .config import Config, digest
from .mfa_zh import map_mfa_to_durations, vowel_voiced_ratio
from .prepare_zh_features import atomic_json, file_hash, read_jsonl
from .text import ZhFrontendClient, annotation_identity, model_input

ANNOTATION_VERSION = 1
SPLITS = ("train", "validation", "test")
LIMITS = {
    "max_phone_frames": 80,
    "min_vowel_voiced": 0.5,
    "min_phones_per_second": 4.0,
    "max_phones_per_second": 32.0,
}


def load_alignments_jsonl(path: Path) -> dict[str, dict]:
    """Load compact MFA alignment JSONL ({id, words: [[a,b,w],...], phones: [[a,b,p],...]})."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            out[obj["id"]] = obj
    return out


def gate_zh(qc: dict, limits: dict = LIMITS) -> list[str]:
    reasons = []
    if qc["max_phone_frames"] > limits["max_phone_frames"]:
        reasons.append("overlong_phone")
    if qc.get("vowel_voiced") is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]:
        reasons.append("vowels_not_voiced")
    if not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"]:
        reasons.append("implausible_rate")
    return reasons


def build_zh_annotations(
    features_dir: Path,
    alignments_jsonl: Path,
    output_dir: Path,
    config: Config,
    frontend: ZhFrontendClient,
    splits: tuple[str, ...] = SPLITS,
    limits: dict = LIMITS,
    check_cross_split_text: bool = True,
) -> dict:
    """Create annotations.json + <split>.jsonl + <split>.rejected.jsonl + summary.json."""
    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict]] = {}
    for split in splits:
        meta = features_dir / f"{split}.preparation.json"
        if not meta.exists() or not json.loads(meta.read_text(encoding="utf-8")).get("complete"):
            raise ValueError(f"features for split {split!r} missing or incomplete in {features_dir}")
        rows = read_jsonl(features_dir / f"{split}.jsonl")
        for r in rows:
            if r.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError(f"acoustic fingerprint mismatch on {r['id']}")
            if r["speaker"] not in config.voices:
                raise ValueError(f"unknown speaker {r['speaker']!r}")
        rows_by_split[split] = rows

    if check_cross_split_text:
        hashes = {s: {r["text_hash"] for r in rows_by_split[s]} for s in splits}
        for i, a in enumerate(splits):
            for b in splits[i + 1 :]:
                overlap = hashes[a] & hashes[b]
                if overlap:
                    raise ValueError(f"text_hash leakage between {a} and {b}: {len(overlap)} sentences")

    # Phonemize all distinct texts in one fast M0 batch call
    distinct_texts: dict[str, str] = {}
    for split in splits:
        for r in rows_by_split[split]:
            if r["text_hash"] not in distinct_texts:
                distinct_texts[r["text_hash"]] = r["text"]
    keys_ordered = list(distinct_texts.keys())
    fe_results = frontend.phonemize_batch([distinct_texts[k] for k in keys_ordered])
    phonemes: dict[str, tuple | str] = {}
    for k, res in zip(keys_ordered, fe_results):
        try:
            phonemes[k] = model_input(res.symbols, res.tones)
        except ValueError as err:
            phonemes[k] = f"unreadable: {err}"

    alignments = load_alignments_jsonl(Path(alignments_jsonl))
    identity = {
        "annotation_version": ANNOTATION_VERSION,
        "acoustic": config.acoustic_fingerprint,
        "input": annotation_identity(),
        "front_end": {"binary": str(frontend.binary), "sha256": file_hash(frontend.binary)},
        "aligner": {"type": "mfa_mandarin_v3.0", "alignments_sha256": file_hash(Path(alignments_jsonl))},
        "limits": limits,
        "sources": {split: file_hash(features_dir / f"{split}.jsonl") for split in splits},
    }
    fingerprint = digest(identity)
    meta_path = output_dir / "annotations.json"
    atomic_json(meta_path, {"identity": identity, "fingerprint": fingerprint, "complete": False})

    summary = {}
    for split in splits:
        accepted, rejected = [], []
        for row in rows_by_split[split]:
            ph = phonemes[row["text_hash"]]
            if isinstance(ph, str):
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": [ph]})
                continue
            symbols, ids, stress = ph
            if len(ids) > config.max_tokens:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": ["too_many_tokens"]})
                continue
            aln = alignments.get(row["id"])
            if aln is None:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": ["missing_mfa_alignment"]})
                continue
            try:
                durations, qc = map_mfa_to_durations(
                    symbols,
                    stress,
                    aln["words"],
                    aln["phones"],
                    total_frames=row["frames"],
                    hop=config.hop,
                    sample_rate=config.sample_rate,
                    trim_offset_sec=float(row.get("trim_offset_sec", 0.0)),
                )
                feat = torch.load(features_dir / row["path"], map_location="cpu", weights_only=True)
                if feat["mel"].shape[0] != row["frames"]:
                    raise ValueError("feature frame count differs from manifest")
                qc["vowel_voiced"] = vowel_voiced_ratio(symbols, durations, feat["prosody"][:, 1].numpy())
            except ValueError as err:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": [f"align_error: {err}"]})
                continue
            reasons = gate_zh(qc, limits)
            if reasons:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": reasons})
                continue
            accepted.append(
                {
                    "id": row["id"],
                    "split": split,
                    "speaker": row["speaker"],
                    "text": row["text"],
                    "text_hash": row["text_hash"],
                    "path": row["path"],
                    "frames": row["frames"],
                    "symbols": " ".join(symbols),
                    "tokens": list(ids),
                    "stress": list(stress),
                    "durations": durations,
                    "qc": qc,
                    "provenance": row.get("provenance", {}),
                    "acoustic": config.acoustic_fingerprint,
                    "input": annotation_identity(),
                    "annotation": fingerprint,
                }
            )

        for fname, payload in ((f"{split}.jsonl", accepted), (f"{split}.rejected.jsonl", rejected)):
            tmp = output_dir / (fname + ".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload), encoding="utf-8")
            tmp.replace(output_dir / fname)
        summary[split] = {
            "accepted": len(accepted),
            "rejected": len(rejected),
            "accepted_by_voice": {v: sum(r["speaker"] == v for r in accepted) for v in config.voices if any(r["speaker"] == v for r in accepted)},
            "rejection_reasons": dict(Counter(r.split(":")[0] for row in rejected for r in row["reasons"])),
        }

    atomic_json(output_dir / "summary.json", {"splits": summary})
    atomic_json(
        meta_path,
        {
            "identity": identity,
            "fingerprint": fingerprint,
            "complete": True,
            "counts": {split: summary[split]["accepted"] for split in splits},
        },
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh prepare-dataset")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--alignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", help="comma-separated voices")
    parser.add_argument("--voices-file", type=Path)
    parser.add_argument("--splits", default="train,validation,test")
    parser.add_argument("--zh-frontend", type=Path, default=None)
    args = parser.parse_args(argv)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    if args.voices_file:
        voices = tuple(v.strip() for v in args.voices_file.read_text(encoding="utf-8").splitlines() if v.strip())
    elif args.voices:
        voices = tuple(v.strip() for v in args.voices.split(",") if v.strip())
    else:
        speakers = set()
        for s in splits:
            for r in read_jsonl(args.features / f"{s}.jsonl"):
                speakers.add(r["speaker"])
        voices = tuple(sorted(speakers))
    cfg = Config(voices=voices)
    fe = ZhFrontendClient(args.zh_frontend)
    summary = build_zh_annotations(args.features, args.alignments, args.output, cfg, fe, splits=splits)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
