"""Stage 2: Distill soft candidate syllable distributions from a trained polyphone teacher."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .model import build_cand_mask_table
from .train_teacher import G2pWCppTeacher


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def distill_pool(
    teacher_ckpt: Path | str,
    vocab_path: Path | str,
    pool_jsonl: Path | str,
    out_jsonl: Path | str,
    *,
    summary_json: Path | str | None = None,
    batch_size: int = 256,
    min_conf: float = 0.55,
    temperature: float = 1.0,
    max_length: int = 128,
) -> dict:
    """Run teacher inference over an unlabeled sentence pool and write soft targets."""
    from transformers import AutoTokenizer

    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    char2id = {ch: i for i, ch in enumerate(vocab["chars"])}
    id2syl = vocab["syllables"]
    unk_cid = char2id["<unk>"]
    cand_table_cpu = build_cand_mask_table(vocab)

    rows = [
        json.loads(line)
        for line in Path(pool_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda r: len(r["text"]))

    ckpt_meta = torch.load(Path(teacher_ckpt), map_location="cpu", weights_only=False)
    model_name = ckpt_meta["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = G2pWCppTeacher(model_name, vocab["vocab_size"], vocab["syllable_size"]).to(device)
    model.load_state_dict(ckpt_meta["state_dict"])
    model.eval()
    cand_table = cand_table_cpu.to(device)

    t0 = time.perf_counter()
    total_sents_written = 0
    total_pos_seen = 0
    total_pos_kept = 0
    conf_sum = 0.0

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            texts = [r["text"] for r in chunk]
            enc = tokenizer(
                texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attn_mask = enc["attention_mask"].to(device, non_blocking=True)

            b_idx, t_idx, c_ids, meta = [], [], [], []
            for b, (row, offs) in enumerate(zip(chunk, offsets_batch)):
                pos_to_tok = {}
                for ti, (so, eo) in enumerate(offs):
                    if eo > so:
                        for cp in range(so, eo):
                            pos_to_tok[cp] = ti
                for pos, ch in row["positions"]:
                    ti = pos_to_tok.get(pos)
                    if ti is None:
                        continue
                    cid = char2id.get(ch, unk_cid)
                    if not bool(cand_table_cpu[cid].any()):
                        continue
                    b_idx.append(b)
                    t_idx.append(ti)
                    c_ids.append(cid)
                    meta.append((b, pos, ch, cid))

            if not b_idx:
                continue

            b_t = torch.tensor(b_idx, dtype=torch.long, device=device)
            t_t = torch.tensor(t_idx, dtype=torch.long, device=device)
            c_t = torch.tensor(c_ids, dtype=torch.long, device=device)

            with _autocast_ctx(device):
                logits = model(input_ids, attn_mask, b_t, t_t, c_t)
            masked = logits.float().masked_fill(~cand_table[c_t], -1e9)
            probs = F.softmax(masked / temperature, dim=-1)

            k = min(8, probs.size(-1))
            top_p, top_i = torch.topk(probs, k=k, dim=-1)
            top_p_cpu = top_p.cpu().tolist()
            top_i_cpu = top_i.cpu().tolist()

            per_sent: list[list] = [[] for _ in range(len(chunk))]
            for (b, pos, ch, cid), p_list, i_list in zip(meta, top_p_cpu, top_i_cpu):
                total_pos_seen += 1
                best_p = p_list[0]
                best_sid = i_list[0]
                if best_p < min_conf:
                    continue
                soft = []
                psum = 0.0
                for p_val, sid in zip(p_list, i_list):
                    if p_val >= 0.005 and bool(cand_table_cpu[cid, sid]):
                        soft.append([sid, p_val])
                        psum += p_val
                if not soft:
                    soft = [[best_sid, 1.0]]
                else:
                    soft = [[sid, round(pv / psum, 4)] for sid, pv in soft]
                per_sent[b].append([pos, ch, id2syl[best_sid], round(best_p, 4), soft])
                total_pos_kept += 1
                conf_sum += best_p

            for row, polys in zip(chunk, per_sent):
                if polys:
                    fout.write(
                        json.dumps(
                            {
                                "text": row["text"],
                                "hanzi_key": row["hanzi_key"],
                                "source": row.get("source", ""),
                                "polyphones": polys,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    total_sents_written += 1

    wall_s = time.perf_counter() - t0
    summary = {
        "teacher_ckpt": str(teacher_ckpt),
        "pool_sentences": len(rows),
        "written_sentences": total_sents_written,
        "total_pos_seen": total_pos_seen,
        "total_pos_kept": total_pos_kept,
        "min_conf": min_conf,
        "mean_kept_conf": round(conf_sum / max(1, total_pos_kept), 5),
        "wall_s": round(wall_s, 1),
        "throughput_sent_s": round(len(rows) / max(1e-3, wall_s), 1),
    }
    if summary_json is not None:
        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distill polyphone soft targets from a trained teacher.")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--pool-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--min-conf", type=float, default=0.55)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args(argv)

    summary = distill_pool(
        args.teacher_ckpt,
        args.vocab,
        args.pool_jsonl,
        args.out_jsonl,
        summary_json=args.summary_json,
        batch_size=args.batch_size,
        min_conf=args.min_conf,
        temperature=args.temperature,
        max_length=args.max_length,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
