"""Join prepared 24 kHz features + M0 en-frontend outputs + MFA english_us_arpa alignments into en-l1-1 annotations."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch

from ..mili_tts_zh.config import Config, digest
from ..mili_tts_zh.prepare_zh_dataset import load_alignments_jsonl
from ..mili_tts_zh.prepare_zh_features import atomic_json, file_hash, read_jsonl
from .mfa_en import map_mfa_to_durations_en, vowel_voiced_ratio_en
from .symbols import UNK, EnFrontendClient, identity as en_input_identity, model_input

ANNOTATION_VERSION = 1
SPLITS = ("train", "validation", "test")
LIMITS = {
    "max_phone_frames": 80,
    "min_vowel_voiced": 0.5,
    "min_phones_per_second": 4.0,
    "max_phones_per_second": 32.0,
}


def gate_en(qc: dict, limits: dict = LIMITS) -> list[str]:
    reasons = []
    if qc["max_phone_frames"] > limits["max_phone_frames"]:
        reasons.append("overlong_phone")
    if qc.get("vowel_voiced") is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]:
        reasons.append("vowels_not_voiced")
    if not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"]:
        reasons.append("implausible_rate")
    return reasons


def build_en_annotations(
    features_dir: Path,
    alignments_jsonl: Path,
    output_dir: Path,
    config: Config,
    frontend: EnFrontendClient,
    splits: tuple[str, ...] = SPLITS,
    limits: dict = LIMITS,
    check_cross_split_text: bool = True,
    compat_zh_layout: bool = False,
) -> dict:
    """Create annotations.json + <split>.jsonl + <split>.rejected.jsonl + summary.json for en-l1-1."""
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

    distinct_texts: dict[str, str] = {}
    for split in splits:
        for r in rows_by_split[split]:
            if r["text_hash"] not in distinct_texts:
                distinct_texts[r["text_hash"]] = r["text"]
    keys_ordered = list(distinct_texts.keys())
    fe_results = frontend.phonemize_batch([distinct_texts[k] for k in keys_ordered], ids=keys_ordered)
    phonemes: dict[str, tuple | str] = {}
    for k, res in zip(keys_ordered, fe_results):
        if UNK in res.symbols:
            phonemes[k] = "contains_unk"
            continue
        try:
            symbols, ids, stress = model_input(res.symbols, res.stress)
            phonemes[k] = (symbols, ids, stress, res.spans if len(res.spans) == len(symbols) else None)
        except ValueError as err:
            phonemes[k] = f"unreadable: {err}"

    alignments = load_alignments_jsonl(Path(alignments_jsonl))
    input_ident = en_input_identity(compat_zh_layout=compat_zh_layout)
    identity = {
        "annotation_version": ANNOTATION_VERSION,
        "acoustic": config.acoustic_fingerprint,
        "input": input_ident,
        "front_end": {"binary": str(frontend.binary), "sha256": file_hash(frontend.binary)},
        "aligner": {"type": "mfa_english_us_arpa_v3.0", "alignments_sha256": file_hash(Path(alignments_jsonl))},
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
            symbols, ids, stress, spans = ph
            if len(ids) > config.max_tokens:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": ["too_many_tokens"]})
                continue
            aln = alignments.get(row["id"])
            if aln is None:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": ["missing_mfa_alignment"]})
                continue
            try:
                durations, qc = map_mfa_to_durations_en(
                    symbols,
                    stress,
                    aln["words"],
                    aln["phones"],
                    total_frames=row["frames"],
                    hop=config.hop,
                    sample_rate=config.sample_rate,
                    trim_offset_sec=float(row.get("trim_offset_sec", 0.0)),
                    spans=spans,
                )
                feat = torch.load(features_dir / row["path"], map_location="cpu", weights_only=True)
                if feat["mel"].shape[0] != row["frames"]:
                    raise ValueError("feature frame count differs from manifest")
                qc["vowel_voiced"] = vowel_voiced_ratio_en(symbols, durations, feat["prosody"][:, 1].numpy())
            except ValueError as err:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": [f"align_error: {err}"]})
                continue
            reasons = gate_en(qc, limits)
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
                    "input": input_ident,
                    "annotation": fingerprint,
                }
            )

        for fname, payload in ((f"{split}.jsonl", accepted), (f"{split}.rejected.jsonl", rejected)):
            tmp = output_dir / (fname + ".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload), encoding="utf-8")
            os.replace(tmp, output_dir / fname)
        summary[split] = {
            "accepted": len(accepted),
            "rejected": len(rejected),
            "accepted_by_voice": {
                v: sum(r["speaker"] == v for r in accepted)
                for v in config.voices
                if any(r["speaker"] == v for r in accepted)
            },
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
    parser = argparse.ArgumentParser(prog="mili-tts-en prepare-dataset")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--alignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", help="comma-separated voices")
    parser.add_argument("--voices-file", type=Path)
    parser.add_argument("--splits", default="train,validation,test")
    parser.add_argument("--en-frontend", type=Path, default=None)
    parser.add_argument("--compat-zh-layout", action="store_true")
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
    fe = EnFrontendClient(args.en_frontend)
    summary = build_en_annotations(
        args.features,
        args.alignments,
        args.output,
        cfg,
        fe,
        splits=splits,
        compat_zh_layout=args.compat_zh_layout,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
