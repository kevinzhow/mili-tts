"""Stage 3: Multi-task student training for MiliYomiZh (polyphone distillation + #1/#2 prosody)."""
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

from .export_gguf import export_model
from .model import (
    MiliYomiZh,
    MiliYomiZhConfig,
    build_cand_mask_table,
    encode_text,
    load_cpp_split,
    strip_hanzi,
)


class PolyphoneTrainDataset(Dataset):
    """Unified dataset supporting both gold hard labels and teacher soft distributions."""

    def __init__(
        self,
        gold_rows: list[dict],
        distill_rows: list[dict],
        char2id: dict[str, int],
        syl2id: dict[str, int],
        max_chars: int = 128,
        gold_repeat: int = 2,
    ) -> None:
        self.samples: list[tuple[list[int], list[tuple]]] = []
        unk_cid = char2id["<unk>"]

        def add_rows(rows: list[dict], is_gold: bool) -> None:
            for row in rows:
                ids = encode_text(row["text"], char2id, max_chars)
                targets = []
                for entry in row["polyphones"]:
                    pos, ch, py = entry[0], entry[1], entry[2]
                    if pos >= max_chars or py not in syl2id:
                        continue
                    cid = char2id.get(ch, unk_cid)
                    gid = syl2id[py]
                    if is_gold or len(entry) < 5:
                        targets.append((pos, cid, gid, True, None))
                    else:
                        targets.append((pos, cid, gid, False, entry[4]))
                if targets:
                    self.samples.append((ids, targets))

        for _ in range(gold_repeat):
            add_rows(gold_rows, is_gold=True)
        if distill_rows:
            add_rows(distill_rows, is_gold=False)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


class PolyphoneEvalDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        char2id: dict[str, int],
        syl2id: dict[str, int],
        max_chars: int = 128,
    ) -> None:
        self.samples: list[tuple[list[int], list[tuple[int, int, int]]]] = []
        unk_cid = char2id["<unk>"]
        for row in rows:
            ids = encode_text(row["text"], char2id, max_chars)
            targets = []
            for entry in row["polyphones"]:
                pos, ch, py = entry[0], entry[1], entry[2]
                if pos < max_chars and py in syl2id:
                    targets.append((pos, char2id.get(ch, unk_cid), syl2id[py]))
            if targets:
                self.samples.append((ids, targets))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


class ProsodyDataset(Dataset):
    def __init__(self, rows: list[dict], char2id: dict[str, int], max_chars: int = 128) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for row in rows:
            ids = encode_text(row["text"], char2id, max_chars)
            brks = row["breaks"][:max_chars]
            if len(ids) == len(brks) and len(ids) > 0:
                self.samples.append((ids, brks))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_poly_train(batch):
    max_t = max(len(x[0]) for x in batch)
    batch_size = len(batch)
    char_ids = torch.zeros((batch_size, max_t), dtype=torch.long)
    pad_mask = torch.ones((batch_size, max_t), dtype=torch.bool)
    b_idx, pos_idx, c_ids, g_ids, is_gold = [], [], [], [], []
    soft_row, soft_sid, soft_prob = [], [], []
    k_idx = 0
    for b, (ids, targets) in enumerate(batch):
        n = len(ids)
        char_ids[b, :n] = torch.tensor(ids, dtype=torch.long)
        pad_mask[b, :n] = False
        for pos, cid, gid, gold_flag, soft in targets:
            b_idx.append(b)
            pos_idx.append(pos)
            c_ids.append(cid)
            g_ids.append(gid)
            is_gold.append(gold_flag)
            if not gold_flag and soft is not None:
                for sid, prob in soft:
                    soft_row.append(k_idx)
                    soft_sid.append(sid)
                    soft_prob.append(prob)
            k_idx += 1
    return (
        char_ids,
        pad_mask,
        torch.tensor(b_idx, dtype=torch.long),
        torch.tensor(pos_idx, dtype=torch.long),
        torch.tensor(c_ids, dtype=torch.long),
        torch.tensor(g_ids, dtype=torch.long),
        torch.tensor(is_gold, dtype=torch.bool),
        torch.tensor(soft_row, dtype=torch.long),
        torch.tensor(soft_sid, dtype=torch.long),
        torch.tensor(soft_prob, dtype=torch.float32),
    )


def collate_poly_eval(batch):
    max_t = max(len(x[0]) for x in batch)
    batch_size = len(batch)
    char_ids = torch.zeros((batch_size, max_t), dtype=torch.long)
    pad_mask = torch.ones((batch_size, max_t), dtype=torch.bool)
    b_idx, pos_idx, c_ids, g_ids = [], [], [], []
    for b, (ids, targets) in enumerate(batch):
        n = len(ids)
        char_ids[b, :n] = torch.tensor(ids, dtype=torch.long)
        pad_mask[b, :n] = False
        for pos, cid, gid in targets:
            b_idx.append(b)
            pos_idx.append(pos)
            c_ids.append(cid)
            g_ids.append(gid)
    return (
        char_ids,
        pad_mask,
        torch.tensor(b_idx, dtype=torch.long),
        torch.tensor(pos_idx, dtype=torch.long),
        torch.tensor(c_ids, dtype=torch.long),
        torch.tensor(g_ids, dtype=torch.long),
    )


def collate_prosody(batch):
    max_t = max(len(x[0]) for x in batch)
    batch_size = len(batch)
    char_ids = torch.zeros((batch_size, max_t), dtype=torch.long)
    pad_mask = torch.ones((batch_size, max_t), dtype=torch.bool)
    labels = torch.full((batch_size, max_t), -100, dtype=torch.long)
    for b, (ids, brks) in enumerate(batch):
        n = len(ids)
        char_ids[b, :n] = torch.tensor(ids, dtype=torch.long)
        pad_mask[b, :n] = False
        labels[b, :n] = torch.tensor(brks, dtype=torch.long)
    return char_ids, pad_mask, labels


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_poly(
    model: MiliYomiZh,
    loader: DataLoader,
    cand_table: torch.Tensor,
    device: torch.device,
    collect_preds: bool = False,
):
    model.eval()
    correct = total = 0
    all_preds: list[int] = []
    all_golds: list[int] = []
    for char_ids, pad_mask, b_idx, pos_idx, c_ids, g_ids in loader:
        char_ids = char_ids.to(device, non_blocking=True)
        pad_mask = pad_mask.to(device, non_blocking=True)
        b_idx = b_idx.to(device, non_blocking=True)
        pos_idx = pos_idx.to(device, non_blocking=True)
        c_ids = c_ids.to(device, non_blocking=True)
        g_ids = g_ids.to(device, non_blocking=True)
        with _autocast_ctx(device):
            py_logits, _ = model(char_ids, pad_mask)
        sel = py_logits[b_idx, pos_idx].float()
        mask = cand_table[c_ids].clone()
        mask[torch.arange(len(g_ids), device=device), g_ids] = True
        preds = sel.masked_fill(~mask, -1e9).argmax(dim=-1)
        correct += int((preds == g_ids).sum().item())
        total += int(g_ids.numel())
        if collect_preds:
            all_preds.extend(preds.cpu().tolist())
            all_golds.extend(g_ids.cpu().tolist())
    acc = 100.0 * correct / max(1, total)
    if collect_preds:
        return correct, total, acc, all_preds, all_golds
    return correct, total, acc


@torch.no_grad()
def evaluate_prosody(model: MiliYomiZh, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    cm = np.zeros((3, 3), dtype=np.int64)
    for char_ids, pad_mask, labels in loader:
        char_ids = char_ids.to(device, non_blocking=True)
        pad_mask = pad_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast_ctx(device):
            _, brk_logits = model(char_ids, pad_mask)
        preds = brk_logits.argmax(dim=-1)
        valid = labels != -100
        y_true = labels[valid].cpu().numpy()
        y_pred = preds[valid].cpu().numpy()
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1

    f1s = {}
    for cls, name in [(0, "none"), (1, "#1"), (2, "#2")]:
        tp = cm[cls, cls]
        fp = cm[:, cls].sum() - tp
        fn = cm[cls, :].sum() - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        f1s[name] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(cm[cls, :].sum()),
        }
    macro_f1_all = float(np.mean([f1s["none"]["f1"], f1s["#1"]["f1"], f1s["#2"]["f1"]]))
    macro_f1_b12 = float(np.mean([f1s["#1"]["f1"], f1s["#2"]["f1"]]))
    return {
        "macro_f1_all3": round(macro_f1_all, 4),
        "macro_f1_b1_b2": round(macro_f1_b12, 4),
        "per_class": f1s,
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_hanzi_keys(rows: list[dict]) -> set[str]:
    keys = set()
    for row in rows:
        key = row.get("hanzi_key") or strip_hanzi(row.get("text", ""))
        if key:
            keys.add(key)
    return keys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a MiliYomiZh student model and export GGUFs.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--distill-jsonl", type=Path, default=None)
    ap.add_argument("--cpp-test-sent", type=Path, default=None)
    ap.add_argument("--cpp-test-lb", type=Path, default=None)
    ap.add_argument("--prosody-val-jsonl", type=Path, default=None)
    ap.add_argument("--held-out-jsonl", type=Path, action="append", default=None)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--gold-repeat", type=int, default=3)
    ap.add_argument("--gold-weight", type=float, default=1.5)
    ap.add_argument("--prosody-weight", type=float, default=0.30)
    ap.add_argument("--prosody-every", type=int, default=3)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--include-poly-candidates", action="store_true")
    args = ap.parse_args(argv)

    if (args.cpp_test_sent is None) != (args.cpp_test_lb is None):
        ap.error("--cpp-test-sent and --cpp-test-lb must be provided together")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    char2id = {ch: i for i, ch in enumerate(vocab["chars"])}
    syl2id = {s: i for i, s in enumerate(vocab["syllables"])}

    gold_train_rows = _read_jsonl(args.data_dir / "cpp_train_clean.jsonl")
    dev_rows = _read_jsonl(args.data_dir / "cpp_dev_clean.jsonl")
    test_rows = (
        load_cpp_split(args.cpp_test_sent, args.cpp_test_lb, syl2id)
        if args.cpp_test_sent is not None and args.cpp_test_lb is not None
        else None
    )

    prosody_train_path = args.data_dir / "prosody_train_clean.jsonl"
    prosody_train_rows = _read_jsonl(prosody_train_path) if prosody_train_path.exists() else []

    prosody_val_path = args.prosody_val_jsonl
    if prosody_val_path is None:
        default_val = args.data_dir / "prosody_val_clean.jsonl"
        if default_val.exists():
            prosody_val_path = default_val
    prosody_val_rows = _read_jsonl(prosody_val_path) if prosody_val_path is not None else []

    distill_rows = _read_jsonl(args.distill_jsonl) if args.distill_jsonl is not None else []

    # Verify zero stripped-Hanzi leakage against dev, optional test, and any held-out files.
    all_train_keys = (
        _extract_hanzi_keys(gold_train_rows)
        | _extract_hanzi_keys(distill_rows)
        | _extract_hanzi_keys(prosody_train_rows)
    )
    dev_keys = _extract_hanzi_keys(dev_rows)
    if all_train_keys & dev_keys:
        raise ValueError(f"Train overlaps dev by {len(all_train_keys & dev_keys)} keys")

    held_keys: set[str] = set()
    if test_rows is not None:
        held_keys |= _extract_hanzi_keys(test_rows)
    for held_path in args.held_out_jsonl or []:
        held_keys |= _extract_hanzi_keys(_read_jsonl(held_path))
    if all_train_keys & held_keys:
        raise ValueError(f"Train overlaps held-out set by {len(all_train_keys & held_keys)} keys")

    cand_table_cpu = build_cand_mask_table(vocab)
    for rows_src in [r for r in (gold_train_rows, dev_rows, test_rows) if r is not None]:
        for row in rows_src:
            for entry in row["polyphones"]:
                ch, py = entry[1], entry[2]
                if ch in char2id and py in syl2id:
                    cand_table_cpu[char2id[ch], syl2id[py]] = True

    cfg = MiliYomiZhConfig(
        vocab_size=vocab["vocab_size"],
        d_model=args.d,
        layers=args.layers,
        ff_dim=args.ff,
        heads=args.heads,
        syllable_size=vocab["syllable_size"],
        dropout=args.dropout,
    )

    poly_train_ds = PolyphoneTrainDataset(
        gold_train_rows,
        distill_rows,
        char2id,
        syl2id,
        cfg.max_chars,
        gold_repeat=args.gold_repeat,
    )
    poly_dev_ds = PolyphoneEvalDataset(dev_rows, char2id, syl2id, cfg.max_chars)
    poly_test_ds = (
        PolyphoneEvalDataset(test_rows, char2id, syl2id, cfg.max_chars)
        if test_rows is not None
        else None
    )
    prosody_train_ds = ProsodyDataset(prosody_train_rows, char2id, cfg.max_chars) if prosody_train_rows else None
    prosody_val_ds = ProsodyDataset(prosody_val_rows, char2id, cfg.max_chars) if prosody_val_rows else None

    pin = torch.cuda.is_available()
    poly_train_loader = DataLoader(
        poly_train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_poly_train,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    poly_dev_loader = DataLoader(
        poly_dev_ds,
        batch_size=256,
        shuffle=False,
        collate_fn=collate_poly_eval,
        num_workers=min(2, args.num_workers),
        pin_memory=pin,
    )
    poly_test_loader = (
        DataLoader(
            poly_test_ds,
            batch_size=256,
            shuffle=False,
            collate_fn=collate_poly_eval,
            num_workers=min(2, args.num_workers),
            pin_memory=pin,
        )
        if poly_test_ds is not None
        else None
    )
    prosody_train_loader = (
        DataLoader(
            prosody_train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_prosody,
            num_workers=args.num_workers,
            pin_memory=pin,
        )
        if prosody_train_ds is not None and len(prosody_train_ds) > 0
        else None
    )
    prosody_val_loader = (
        DataLoader(
            prosody_val_ds,
            batch_size=256,
            shuffle=False,
            collate_fn=collate_prosody,
            num_workers=min(2, args.num_workers),
            pin_memory=pin,
        )
        if prosody_val_ds is not None and len(prosody_val_ds) > 0
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cand_table = cand_table_cpu.to(device)

    model = MiliYomiZh(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(poly_train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    brk_weights = torch.tensor([1.0, 2.0, 8.0], device=device)

    t0 = time.perf_counter()
    best_dev = -1.0
    best_pros = -1.0
    history = []
    prosody_iter = iter(prosody_train_loader) if prosody_train_loader is not None else None

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        poly_loss_sum = brk_loss_sum = 0.0
        steps = 0

        for char_ids, pad_mask, b_idx, pos_idx, c_ids, g_ids, is_gold, s_row, s_sid, s_prob in poly_train_loader:
            do_prosody = prosody_train_loader is not None and (steps % args.prosody_every == 0)
            if do_prosody and prosody_iter is not None:
                try:
                    p_ids, p_mask, p_labels = next(prosody_iter)
                except StopIteration:
                    prosody_iter = iter(prosody_train_loader)
                    p_ids, p_mask, p_labels = next(prosody_iter)
                p_ids = p_ids.to(device, non_blocking=True)
                p_mask = p_mask.to(device, non_blocking=True)
                p_labels = p_labels.to(device, non_blocking=True)

            char_ids = char_ids.to(device, non_blocking=True)
            pad_mask = pad_mask.to(device, non_blocking=True)
            b_idx = b_idx.to(device, non_blocking=True)
            pos_idx = pos_idx.to(device, non_blocking=True)
            c_ids = c_ids.to(device, non_blocking=True)
            g_ids = g_ids.to(device, non_blocking=True)
            is_gold = is_gold.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device):
                py_logits, _ = model(char_ids, pad_mask)
                brk_logits = model(p_ids, p_mask)[1] if do_prosody else None

            sel = py_logits[b_idx, pos_idx].float()
            mask = cand_table[c_ids]
            masked = sel.masked_fill(~mask, -1e9)
            logp = F.log_softmax(masked, dim=-1)

            loss_terms = []
            weight_sum = 0.0
            if is_gold.any():
                g_logp = logp[is_gold]
                g_target = g_ids[is_gold]
                g_mask = mask[is_gold]
                nll = F.nll_loss(g_logp, g_target, reduction="mean")
                if args.label_smoothing > 0.0:
                    valid_cnt = g_mask.float().sum(dim=-1).clamp(min=1.0)
                    smooth = -((g_logp * g_mask.float()).sum(dim=-1) / valid_cnt).mean()
                    loss_gold = (1.0 - args.label_smoothing) * nll + args.label_smoothing * smooth
                else:
                    loss_gold = nll
                loss_terms.append(args.gold_weight * loss_gold)
                weight_sum += args.gold_weight

            n_soft = int((~is_gold).sum().item())
            if n_soft > 0 and s_row.numel() > 0:
                s_row_d = s_row.to(device, non_blocking=True)
                s_sid_d = s_sid.to(device, non_blocking=True)
                s_prob_d = s_prob.to(device, non_blocking=True)
                loss_soft = -(s_prob_d * logp[s_row_d, s_sid_d]).sum() / float(n_soft)
                loss_terms.append(loss_soft)
                weight_sum += 1.0

            loss_poly = sum(loss_terms) / max(1e-6, weight_sum)
            if do_prosody and brk_logits is not None:
                loss_brk = F.cross_entropy(
                    brk_logits.float().reshape(-1, cfg.break_size),
                    p_labels.reshape(-1),
                    weight=brk_weights,
                    ignore_index=-100,
                )
                loss = loss_poly + args.prosody_weight * loss_brk
                brk_loss_sum += float(loss_brk.item())
            else:
                loss = loss_poly
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            poly_loss_sum += float(loss_poly.item())
            steps += 1

        c_dev, n_dev, acc_dev = evaluate_poly(model, poly_dev_loader, cand_table, device)
        pros_m = (
            evaluate_prosody(model, prosody_val_loader, device)
            if prosody_val_loader is not None
            else None
        )
        pros_score = pros_m["macro_f1_b1_b2"] if pros_m is not None else 0.0
        dt = time.perf_counter() - t_ep
        history.append(
            {
                "epoch": epoch,
                "poly_loss": round(poly_loss_sum / max(1, steps), 5),
                "brk_loss": round(brk_loss_sum / max(1, steps), 5),
                "dev_correct": c_dev,
                "dev_total": n_dev,
                "dev_acc_pct": round(acc_dev, 4),
                "prosody_val": pros_m,
                "time_s": round(dt, 1),
            }
        )
        if acc_dev > best_dev or (acc_dev == best_dev and pros_score > best_pros):
            best_dev = acc_dev
            best_pros = pros_score
            torch.save(
                {
                    "config": cfg.__dict__,
                    "state_dict": model.state_dict(),
                    "best_epoch": epoch,
                    "dev_acc_pct": best_dev,
                    "prosody_val": pros_m,
                },
                args.out_dir / "best.pt",
            )

    best_ckpt = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    c_dev, n_dev, acc_dev, dev_preds, dev_golds = evaluate_poly(
        model, poly_dev_loader, cand_table, device, collect_preds=True
    )
    pros_final = (
        evaluate_prosody(model, prosody_val_loader, device)
        if prosody_val_loader is not None
        else None
    )

    model.cpu().eval()
    gguf_sizes = {}
    for quant, fname in [("q8", "mili_yomi_zh_q8_0.gguf"), ("q4", "mili_yomi_zh_q4_1.gguf")]:
        out_gguf = args.out_dir / fname
        gguf_sizes[quant] = export_model(
            model,
            vocab,
            out_gguf,
            quant=quant,
            include_poly_candidates=args.include_poly_candidates,
        )

    (args.out_dir / "py_cpp_dev_preds.json").write_text(
        json.dumps({"preds": dev_preds, "golds": dev_golds}, ensure_ascii=False),
        encoding="utf-8",
    )

    summary: dict[str, object] = {
        "config": cfg.__dict__,
        "params": model.param_count(),
        "best_epoch": best_ckpt["best_epoch"],
        "dev_correct": c_dev,
        "dev_total": n_dev,
        "dev_acc_pct": round(acc_dev, 4),
        "prosody_val": pros_final,
        "gguf_bytes": gguf_sizes,
        "wall_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    if poly_test_loader is not None:
        model.to(device)
        c_test, n_test, acc_test, test_preds, test_golds = evaluate_poly(
            model, poly_test_loader, cand_table, device, collect_preds=True
        )
        (args.out_dir / "py_cpp_test_preds.json").write_text(
            json.dumps({"preds": test_preds, "golds": test_golds}, ensure_ascii=False),
            encoding="utf-8",
        )
        summary["test_correct"] = c_test
        summary["test_total"] = n_test
        summary["test_acc_pct"] = round(acc_test, 4)

    (args.out_dir / "student_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
