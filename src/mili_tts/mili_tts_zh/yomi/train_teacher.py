"""Stage 1: Fine-tune a Chinese BERT backbone as a Mainland Putonghua polyphone teacher."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import build_cand_mask_table, load_cpp_split


class BertPolyphoneDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        char2id: dict[str, int],
        syl2id: dict[str, int],
        max_len: int = 256,
    ) -> None:
        self.samples: list[tuple[list[int], list[tuple[int, int, int]]]] = []
        unk_cid = char2id["<unk>"]
        aligned_targets = 0
        dropped_targets = 0

        texts = [r["text"] for r in rows]
        for start in range(0, len(texts), 2048):
            chunk_texts = texts[start : start + 2048]
            chunk_rows = rows[start : start + 2048]
            enc = tokenizer(
                chunk_texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_len,
                return_offsets_mapping=True,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for row, input_ids, offsets in zip(chunk_rows, enc["input_ids"], enc["offset_mapping"]):
                targets = []
                for pos, ch, py in row["polyphones"]:
                    if py not in syl2id:
                        dropped_targets += 1
                        continue
                    tok_idx = None
                    for t_i, (s_off, e_off) in enumerate(offsets):
                        if e_off > s_off and s_off <= pos < e_off:
                            tok_idx = t_i
                            break
                    if tok_idx is None:
                        dropped_targets += 1
                        continue
                    cid = char2id.get(ch, unk_cid)
                    targets.append((tok_idx, cid, syl2id[py]))
                    aligned_targets += 1
                if targets:
                    self.samples.append((input_ids, targets))
        self.aligned_targets = aligned_targets
        self.dropped_targets = dropped_targets

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_bert(batch):
    max_t = max(len(x[0]) for x in batch)
    batch_size = len(batch)
    input_ids = torch.zeros((batch_size, max_t), dtype=torch.long)
    attn_mask = torch.zeros((batch_size, max_t), dtype=torch.long)
    b_idx, t_idx, c_ids, g_ids = [], [], [], []
    for b, (ids, targets) in enumerate(batch):
        n = len(ids)
        input_ids[b, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[b, :n] = 1
        for ti, ci, gi in targets:
            b_idx.append(b)
            t_idx.append(ti)
            c_ids.append(ci)
            g_ids.append(gi)
    return (
        input_ids,
        attn_mask,
        torch.tensor(b_idx, dtype=torch.long),
        torch.tensor(t_idx, dtype=torch.long),
        torch.tensor(c_ids, dtype=torch.long),
        torch.tensor(g_ids, dtype=torch.long),
    )


class G2pWCppTeacher(nn.Module):
    def __init__(
        self,
        model_name: str,
        vocab_size: int,
        syllable_size: int,
        dropout: float = 0.1,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone is None:
            from transformers import AutoModel

            self.bert = AutoModel.from_pretrained(model_name)
        else:
            self.bert = backbone
        hidden = self.bert.config.hidden_size
        self.char_emb = nn.Embedding(vocab_size, hidden)
        nn.init.normal_(self.char_emb.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, syllable_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        b_idx: torch.Tensor,
        t_idx: torch.Tensor,
        c_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = out[b_idx, t_idx] + self.char_emb(c_ids)
        return self.classifier(self.dropout(h))


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_teacher(
    model: G2pWCppTeacher,
    loader: DataLoader,
    cand_table: torch.Tensor,
    device: torch.device,
) -> tuple[int, int, float]:
    model.eval()
    correct = total = 0
    for input_ids, attn_mask, b_idx, t_idx, c_ids, g_ids in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        b_idx = b_idx.to(device, non_blocking=True)
        t_idx = t_idx.to(device, non_blocking=True)
        c_ids = c_ids.to(device, non_blocking=True)
        g_ids = g_ids.to(device, non_blocking=True)
        with _autocast_ctx(device):
            logits = model(input_ids, attn_mask, b_idx, t_idx, c_ids)
        logits_f = logits.float()
        mask = cand_table[c_ids].clone()
        mask[torch.arange(len(g_ids), device=device), g_ids] = True
        masked = logits_f.masked_fill(~mask, -1e9)
        preds = masked.argmax(dim=-1)
        correct += int((preds == g_ids).sum().item())
        total += int(g_ids.numel())
    return correct, total, 100.0 * correct / max(1, total)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune a BERT polyphone disambiguation teacher.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="google-bert/bert-base-chinese")
    ap.add_argument("--cpp-test-sent", type=Path, default=None)
    ap.add_argument("--cpp-test-lb", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args(argv)

    if (args.cpp_test_sent is None) != (args.cpp_test_lb is None):
        ap.error("--cpp-test-sent and --cpp-test-lb must be provided together")

    from transformers import AutoTokenizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    char2id = {ch: i for i, ch in enumerate(vocab["chars"])}
    syl2id = {s: i for i, s in enumerate(vocab["syllables"])}

    train_rows = _read_jsonl(args.data_dir / "cpp_train_clean.jsonl")
    dev_rows = _read_jsonl(args.data_dir / "cpp_dev_clean.jsonl")
    test_rows = (
        load_cpp_split(args.cpp_test_sent, args.cpp_test_lb, syl2id)
        if args.cpp_test_sent is not None and args.cpp_test_lb is not None
        else None
    )

    train_keys = {r["hanzi_key"] for r in train_rows}
    dev_keys = {r["hanzi_key"] for r in dev_rows}
    if train_keys & dev_keys:
        raise ValueError(f"Leakage between train and dev: {len(train_keys & dev_keys)} overlaps")
    if test_rows is not None:
        test_keys = {r["hanzi_key"] for r in test_rows}
        if train_keys & test_keys:
            raise ValueError(f"Leakage between train and test: {len(train_keys & test_keys)} overlaps")
        if dev_keys & test_keys:
            raise ValueError(f"Leakage between dev and test: {len(dev_keys & test_keys)} overlaps")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_ds = BertPolyphoneDataset(train_rows, tokenizer, char2id, syl2id)
    dev_ds = BertPolyphoneDataset(dev_rows, tokenizer, char2id, syl2id)
    test_ds = BertPolyphoneDataset(test_rows, tokenizer, char2id, syl2id) if test_rows is not None else None
    if test_ds is not None and test_ds.dropped_targets != 0:
        raise ValueError(f"Test alignment dropped {test_ds.dropped_targets} targets")

    cand_table_cpu = build_cand_mask_table(vocab)
    for ds in [d for d in (train_ds, dev_ds, test_ds) if d is not None]:
        for _, targets in ds.samples:
            for _, cid, gid in targets:
                cand_table_cpu[cid, gid] = True

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_bert,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_bert,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=128,
            shuffle=False,
            collate_fn=collate_bert,
            num_workers=args.num_workers,
            pin_memory=pin,
        )
        if test_ds is not None
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cand_table = cand_table_cpu.to(device)

    model = G2pWCppTeacher(args.model_name, vocab["vocab_size"], vocab["syllable_size"]).to(device)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(param_groups, lr=args.lr)
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.perf_counter()
    best_dev_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for input_ids, attn_mask, b_idx, t_idx, c_ids, g_ids in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            b_idx = b_idx.to(device, non_blocking=True)
            t_idx = t_idx.to(device, non_blocking=True)
            c_ids = c_ids.to(device, non_blocking=True)
            g_ids = g_ids.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device):
                logits = model(input_ids, attn_mask, b_idx, t_idx, c_ids)
            masked = logits.float().masked_fill(~cand_table[c_ids], -1e9)
            loss = F.cross_entropy(masked, g_ids, label_smoothing=args.label_smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            steps += 1

        c_dev, n_dev, acc_dev = evaluate_teacher(model, dev_loader, cand_table, device)
        dt = time.perf_counter() - t_ep
        mean_loss = loss_sum / max(1, steps)
        print(
            f"Epoch {epoch}/{args.epochs} | loss={mean_loss:.4f} | "
            f"dev={c_dev}/{n_dev} ({acc_dev:.3f}%) | time={dt:.1f}s",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "loss": round(mean_loss, 5),
                "dev_correct": c_dev,
                "dev_total": n_dev,
                "dev_acc_pct": round(acc_dev, 4),
                "time_s": round(dt, 1),
            }
        )
        if acc_dev > best_dev_acc:
            best_dev_acc = acc_dev
            torch.save(
                {
                    "model_name": args.model_name,
                    "vocab_size": vocab["vocab_size"],
                    "syllable_size": vocab["syllable_size"],
                    "state_dict": model.state_dict(),
                    "best_epoch": epoch,
                    "dev_acc_pct": best_dev_acc,
                },
                args.out_dir / "best.pt",
            )

    best = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    c_dev, n_dev, acc_dev = evaluate_teacher(model, dev_loader, cand_table, device)
    summary: dict[str, object] = {
        "model_name": args.model_name,
        "best_epoch": best["best_epoch"],
        "dev_correct": c_dev,
        "dev_total": n_dev,
        "dev_acc_pct": round(acc_dev, 4),
        "wall_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    if test_loader is not None:
        c_test, n_test, acc_test = evaluate_teacher(model, test_loader, cand_table, device)
        summary["test_correct"] = c_test
        summary["test_total"] = n_test
        summary["test_acc_pct"] = round(acc_test, 4)

    (args.out_dir / "teacher_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
