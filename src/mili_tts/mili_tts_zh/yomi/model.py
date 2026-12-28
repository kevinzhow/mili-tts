from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import torch
import torch.nn as nn

HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


@dataclass
class MiliYomiZhConfig:
    vocab_size: int = 4500
    emb_dim: int = 64
    d_model: int = 192
    layers: int = 6
    ff_dim: int = 512
    heads: int = 4
    max_chars: int = 128
    syllable_size: int = 1494
    break_size: int = 3  # 0=none, 1=#1, 2=#2
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.syllable_size <= 0 or self.break_size <= 0:
            raise ValueError("vocab_size, syllable_size, and break_size must be positive")
        if self.layers <= 0 or self.heads <= 0 or self.max_chars <= 0:
            raise ValueError("layers, heads, and max_chars must be positive")
        if self.emb_dim <= 0 or self.emb_dim % 32 != 0:
            raise ValueError(f"emb_dim must be a positive multiple of 32, got {self.emb_dim}")
        if self.d_model <= 0 or self.d_model % 32 != 0:
            raise ValueError(f"d_model must be a positive multiple of 32, got {self.d_model}")
        if self.ff_dim <= 0 or self.ff_dim % 32 != 0:
            raise ValueError(f"ff_dim must be a positive multiple of 32, got {self.ff_dim}")
        if self.d_model % self.heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by heads ({self.heads})")


class MiliYomiZh(nn.Module):
    def __init__(self, cfg: MiliYomiZhConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Sequential(
            nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=0),
            nn.Linear(cfg.emb_dim, cfg.d_model, bias=False),
        )
        self.pos = nn.Embedding(cfg.max_chars, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            activation="gelu",
            layer_norm_eps=cfg.layer_norm_eps,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.pinyin_head = nn.Linear(cfg.d_model, cfg.syllable_size)
        self.break_head = nn.Linear(cfg.d_model, cfg.break_size)

    def forward(
        self,
        char_ids: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute syllable logits [B, T, syllable_size] and break logits [B, T, break_size]."""
        batch_size, seq_len = char_ids.shape
        if seq_len > self.cfg.max_chars:
            raise ValueError(f"Sequence length {seq_len} exceeds max_chars {self.cfg.max_chars}")
        pos_ids = torch.arange(seq_len, device=char_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.embed(char_ids) + self.pos(pos_ids)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        return self.pinyin_head(x), self.break_head(x)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def strip_hanzi(text: str) -> str:
    """Keep only CJK ideographs for leakage-free deduplication across punctuation variants."""
    return "".join(HANZI_RE.findall(text))


def norm_pinyin(py: str) -> str:
    """Normalize pinyin syllable spelling to lowercase ASCII with 'v' for umlaut u."""
    return py.strip().lower().replace("u:", "v").replace("ü", "v")


def encode_text(text: str, char2id: dict[str, int], max_chars: int) -> list[int]:
    """Encode characters to vocabulary IDs, truncating to max_chars."""
    unk = char2id["<unk>"]
    return [char2id.get(ch, unk) for ch in text[:max_chars]]


def parse_cpp_line(sent_line: str) -> tuple[str, int, str]:
    """Parse a CPP benchmark line containing a single ▁<char>▁ anchor into (clean, pos, ch)."""
    try:
        first = sent_line.index("▁")
        second = sent_line.index("▁", first + 1)
    except ValueError as exc:
        raise ValueError(f"Missing ▁ anchor pair in CPP line: {sent_line!r}") from exc
    ch = sent_line[first + 1 : second]
    if len(ch) != 1:
        raise ValueError(f"Expected single character between ▁ anchors, got {ch!r}")
    clean = sent_line[:first] + ch + sent_line[second + 1 :]
    return clean, first, ch


def load_cpp_split(
    sent_path: Path | str,
    lb_path: Path | str,
    syl2id: dict[str, int] | None = None,
) -> list[dict]:
    """Load a CPP .sent and .lb file pair into normalized polyphone records."""
    sents = Path(sent_path).read_text(encoding="utf-8").splitlines()
    lbs = Path(lb_path).read_text(encoding="utf-8").splitlines()
    if len(sents) != len(lbs):
        raise ValueError(f"Line count mismatch: {len(sents)} sentences vs {len(lbs)} labels")
    rows = []
    for idx, (sent, lb) in enumerate(zip(sents, lbs)):
        clean, pos, ch = parse_cpp_line(sent.strip())
        py = norm_pinyin(lb)
        if syl2id is not None and py not in syl2id:
            raise ValueError(f"Unknown syllable {py!r} for {ch!r} at index {idx}")
        rows.append(
            {
                "idx": idx,
                "text": clean,
                "hanzi_key": strip_hanzi(clean),
                "polyphones": [[pos, ch, py]],
            }
        )
    return rows


def build_cand_mask_table(vocab: dict) -> torch.Tensor:
    """Build bool tensor [vocab_size, syllable_size] where True marks a valid candidate syllable."""
    vocab_size = int(vocab["vocab_size"])
    syllable_size = int(vocab["syllable_size"])
    char2id = {ch: i for i, ch in enumerate(vocab["chars"])}
    poly_cands = vocab.get("poly_candidates", {})
    table = torch.zeros((vocab_size, syllable_size), dtype=torch.bool)
    for ch, cands in poly_cands.items():
        cid = char2id.get(ch)
        if cid is None:
            continue
        for sid in cands:
            table[cid, int(sid)] = True
    return table
