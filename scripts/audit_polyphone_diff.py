#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

DIGITS = "一二两三四五六七八九十百千万几半"
DETERMINERS = "多数每这那哪某各另整"
MAX_GAP = 6

RARE_COMPOUND_MAX_FREQ = 5
HIGH_FREQ_TARGET_MIN = 10000
HIGH_FREQ_NEIGHBOR_MIN = 15000
PRODUCTIVE_AFFIX_MIN_WORDS = 120

ItemKind = Literal["char", "class", "gap"]


@dataclass(frozen=True)
class Item:
    kind: ItemKind
    char: str = ""
    chars: frozenset[str] = frozenset()
    negated: bool = False
    edge: bool = False
    min_n: int = 1
    max_n: int = 1


@dataclass(frozen=True)
class CompiledPattern:
    target: str
    reading: str
    guess: bool
    raw: str
    left: tuple[Item, ...]
    right: tuple[Item, ...]
    weight: int


def parse_items(pattern: str) -> list[tuple[Item, bool]]:
    def make_class(spec: str) -> Item:
        negated = spec.startswith("!")
        body = spec[1:] if negated else spec
        chars: set[str] = set()
        edge = False
        for c in body:
            if c == "N":
                chars.update(DIGITS)
                chars.update(DETERMINERS)
            elif c == "D":
                chars.update(DIGITS)
            elif c in ("^", "$"):
                edge = True
            else:
                chars.add(c)
        return Item(kind="class", chars=frozenset(chars), negated=negated, edge=edge)

    out: list[tuple[Item, bool]] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        i += 1
        if c == "[":
            end = pattern.index("]", i)
            item = make_class(pattern[i:end])
            i = end + 1
        elif c in ("N", "D", "^", "$"):
            item = make_class(c)
        elif c == "~":
            item = Item(kind="gap", min_n=1, max_n=MAX_GAP)
        elif c in ("'", "?", "*"):
            prev_item, prev_mark = out[-1]
            if c == "'":
                out[-1] = (prev_item, True)
            elif c == "?" and prev_item.kind != "gap":
                out[-1] = (
                    Item(
                        kind=prev_item.kind,
                        char=prev_item.char,
                        chars=prev_item.chars,
                        negated=prev_item.negated,
                        edge=prev_item.edge,
                        min_n=0,
                        max_n=prev_item.max_n,
                    ),
                    prev_mark,
                )
            elif c == "*":
                out[-1] = (
                    Item(
                        kind=prev_item.kind,
                        char=prev_item.char,
                        chars=prev_item.chars,
                        negated=prev_item.negated,
                        edge=prev_item.edge,
                        min_n=0,
                        max_n=MAX_GAP,
                    ),
                    prev_mark,
                )
            continue
        else:
            item = Item(kind="char", char=c)
        out.append((item, False))
    return out


def calc_weight(items: tuple[Item, ...]) -> int:
    total = 0
    for it in items:
        if it.min_n == 0:
            total += 1
        elif it.kind == "char":
            total += 4
        elif it.kind == "class" and not it.negated and it.chars:
            total += 3
        elif it.kind == "class":
            total += 1
    return total


def walk(
    items: tuple[Item, ...],
    idx: int,
    text_fn: Callable[[int], str | None],
    at: int,
) -> tuple[int, bool] | None:
    if idx >= len(items):
        return (at, True)
    it = items[idx]
    if it.kind == "gap":
        for skip in range(it.max_n + 1):
            if walk(items, idx + 1, text_fn, at + skip) is not None:
                return (at, True)
            if text_fn(at + skip) is None:
                return None
        return None
    if it.kind == "char":
        if text_fn(at) == it.char:
            hit = walk(items, idx + 1, text_fn, at + 1)
            if hit is not None:
                return hit
        if it.min_n == 0:
            return walk(items, idx + 1, text_fn, at)
        return None
    count = 0
    while count < it.max_n:
        ch = text_fn(at + count)
        if ch is not None and ((ch in it.chars) != it.negated):
            count += 1
        else:
            break
    while True:
        if count >= max(it.min_n, 1):
            hit = walk(items, idx + 1, text_fn, at + count)
            if hit is not None:
                end, fixed = hit
                return (end, fixed and end != at + count)
        if count == 0:
            break
        count -= 1
    at_edge = (it.edge or it.negated) and text_fn(at) is None
    if it.min_n == 0 or at_edge:
        return walk(items, idx + 1, text_fn, at)
    return None


def match_pattern(pat: CompiledPattern, text: str, at: int) -> tuple[int, int, bool, bool] | None:
    if at < 0 or at >= len(text) or text[at] != pat.target:
        return None
    n = len(text)
    to_right = lambda d: text[at + 1 + d] if at + 1 + d < n else None
    to_left = lambda d: text[at - 1 - d] if at - 1 - d >= 0 else None
    r_hit = walk(pat.right, 0, to_right, 0)
    if r_hit is None:
        return None
    l_hit = walk(pat.left, 0, to_left, 0)
    if l_hit is None:
        return None
    right_len, end_fixed = r_hit
    left_len, start_fixed = l_hit
    return (at - left_len, at + 1 + right_len, start_fixed, end_fixed)


def parse_polyphone_table(table_text: str) -> list[CompiledPattern]:
    patterns: list[CompiledPattern] = []
    for raw_line in table_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(" ")
        target = fields[0][0]
        reading_raw = fields[1]
        guess = reading_raw.endswith("?")
        reading = reading_raw.rstrip("?")
        for tok in fields[2:]:
            if not tok:
                continue
            marked = "'" in tok
            items = parse_items(tok)
            for idx, (it, is_marked) in enumerate(items):
                if it.kind != "char" or it.char != target:
                    continue
                if marked and not is_marked:
                    continue
                left = tuple(x[0] for x in reversed(items[:idx]))
                right = tuple(x[0] for x in items[idx + 1 :])
                w = calc_weight(left) + calc_weight(right)
                patterns.append(
                    CompiledPattern(
                        target=target,
                        reading=reading,
                        guess=guess,
                        raw=tok,
                        left=left,
                        right=right,
                        weight=w,
                    )
                )
    return patterns


def load_jieba_dict(data_dir: Path) -> dict[str, tuple[int, str]]:
    raw = zlib.decompress((data_dir / "jieba_dict.zlib").read_bytes()).decode("utf-8")
    out: dict[str, tuple[int, str]] = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = (int(parts[1]), parts[2] if len(parts) >= 3 else "")
    return out


def load_lexicon_with_kd(
    data_dir: Path,
) -> tuple[dict[str, str], dict[str, list[str]], set[str]]:
    b = zlib.decompress((data_dir / "lexicon.bin.zlib").read_bytes())
    assert b[:8] in (b"ZHLEX001", b"ZHLEX002"), "Unexpected lexicon magic"
    is_v2 = b[:8] == b"ZHLEX002"
    syl_count, _max_phrase, rare_count, phrase_count, cpp_blob_len = struct.unpack_from("<HHIII", b, 8)
    syl_records_off = 24
    cpp_blob_off = syl_records_off + syl_count * 6
    bmp_off = cpp_blob_off + cpp_blob_len
    rare_off = bmp_off + (0x9FFF - 0x4E00 + 1) * 2
    key_offsets_off = rare_off + rare_count * 6
    syl_offsets_off = key_offsets_off + (phrase_count + 1) * 4
    blobs_header_off = syl_offsets_off + (phrase_count + 1) * 4
    key_blob_len, syl_blob_len = struct.unpack_from("<II", b, blobs_header_off)
    key_blob_off = blobs_header_off + 8
    syl_blob_off = key_blob_off + key_blob_len

    syls: list[str] = []
    for i in range(syl_count):
        off = syl_records_off + i * 6
        cpp_len = b[off + 3]
        cpp_rel = struct.unpack_from("<H", b, off + 4)[0]
        syls.append(b[cpp_blob_off + cpp_rel : cpp_blob_off + cpp_rel + cpp_len].decode("ascii"))

    char_defaults: dict[str, str] = {}
    for cp in range(0x4E00, 0x9FFF + 1):
        sid = struct.unpack_from("<H", b, bmp_off + (cp - 0x4E00) * 2)[0]
        if sid != 0xFFFF:
            char_defaults[chr(cp)] = syls[sid]

    phrases: dict[str, list[str]] = {}
    for i in range(phrase_count):
        ks, ke = struct.unpack_from("<II", b, key_offsets_off + i * 4)
        ss, se = struct.unpack_from("<II", b, syl_offsets_off + i * 4)
        key = b[key_blob_off + ks : key_blob_off + ke].decode("utf-8")
        phrases[key] = [
            syls[struct.unpack_from("<H", b, syl_blob_off + j * 2)[0]] for j in range(ss, se)
        ]

    known_defaults: set[str] = set()
    if is_v2:
        kd_header_off = syl_blob_off + syl_blob_len
        kd_count, _kd_blob_len = struct.unpack_from("<II", b, kd_header_off)
        kd_lens_off = kd_header_off + 8
        kd_blob_off = kd_lens_off + kd_count
        acc = 0
        for i in range(kd_count):
            ln = b[kd_lens_off + i]
            known_defaults.add(b[kd_blob_off + acc : kd_blob_off + acc + ln].decode("utf-8"))
            acc += ln
    return char_defaults, phrases, known_defaults


def load_lexicon(data_dir: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    char_defaults, phrases, _ = load_lexicon_with_kd(data_dir)
    return char_defaults, phrases


def load_poly_cands(data_dir: Path) -> dict[str, set[str]]:
    raw = zlib.decompress((data_dir / "poly_candidates.txt.zlib").read_bytes()).decode("utf-8")
    out: dict[str, set[str]] = {}
    for line in raw.splitlines():
        if "\t" not in line:
            continue
        ch, pys = line.split("\t", 1)
        out[ch] = {norm_py(p) for p in pys.split(",") if p.strip()}
    return out


def read_table_at_ref(repo: Path, ref: str) -> str:
    rel = "zh_frontend/src/polyphone_words.txt"
    if ref == "WORKTREE":
        return (repo / rel).read_text(encoding="utf-8")
    return subprocess.check_output(["git", "show", f"{ref}:{rel}"], cwd=str(repo), text=True)


def is_pure_literal(tok: str) -> bool:
    return not any(c in tok for c in "[]^$~?*ND")


def literal_surface(tok: str) -> str:
    return tok.replace("'", "")


def has_explicit_boundary_guard(pat: CompiledPattern) -> bool:
    for side in (pat.left, pat.right):
        for it in side:
            if it.kind == "class" and (it.negated or it.edge):
                return True
    return False


def find_word_collisions(
    pat: CompiledPattern,
    known_words: list[str],
    jieba_words: dict[str, tuple[int, str]],
    lex_phrases: dict[str, list[str]],
    expected_subword_reading: Callable[[str, int], str | None],
    winning_head_reading: Callable[[str, int], tuple[str, str, int] | None],
) -> dict | None:
    word_hits: list[str] = []
    for w in known_words:
        if w in lex_phrases:
            continue
        for pos, ch in enumerate(w):
            if ch != pat.target:
                continue
            m = match_pattern(pat, w, pos)
            if m is None:
                continue
            c_start, c_end, _sf, _ef = m
            if len(w) <= (c_end - c_start):
                continue
            win = winning_head_reading(w, pos)
            if win is not None and win[0] != pat.reading and win[2] > pat.weight:
                continue
            collided = find_straddling_subword(
                w, pos, c_start, c_end, pat.reading, jieba_words, lex_phrases, expected_subword_reading
            )
            if collided is not None:
                word_hits.append(collided)

    if not word_hits:
        return None
    unique = sorted(set(word_hits))
    return {
        "kind": "word_collision",
        "char": pat.target,
        "reading": pat.reading,
        "pattern": pat.raw,
        "examples": unique[:10],
        "count": len(unique),
    }


def find_straddling_subword(
    word: str,
    pos: int,
    c_start: int,
    c_end: int,
    pat_reading: str,
    jieba_words: dict[str, tuple[int, str]],
    lex_phrases: dict[str, list[str]],
    expected_subword_reading: Callable[[str, int], str | None],
) -> str | None:
    if c_end < len(word) and pos > c_start:
        for k in range(c_end + 1, len(word) + 1):
            sub = word[pos:k]
            if sub == word or len(sub) < 2:
                continue
            if sub in jieba_words or sub in lex_phrases:
                sub_exp = expected_subword_reading(sub, 0)
                if sub_exp is not None and sub_exp != pat_reading:
                    return f"{word}[{sub}={sub_exp}]"
    if c_start > 0 and pos + 1 < c_end:
        tail = word[pos + 1 :]
        if len(tail) >= 2 and (tail in jieba_words or tail[:2] in jieba_words):
            for j in range(0, c_start):
                sub = word[j : pos + 1]
                if sub == word or len(sub) < 2:
                    continue
                if sub in jieba_words or sub in lex_phrases:
                    sub_exp = expected_subword_reading(sub, len(sub) - 1)
                    if sub_exp is not None and sub_exp != pat_reading:
                        return f"{word}[{sub}={sub_exp}]"
    return None


def find_reading_overrides(
    pat: CompiledPattern,
    lex_phrases: dict[str, list[str]],
    base_literals: dict[tuple[str, int], set[str]],
    has_base_override: Callable[[str, int, str], bool],
    has_complementary_negation: Callable[[str, int, str], bool],
) -> dict | None:
    if is_pure_literal(pat.raw):
        return None
    left_lits: list[str] = []
    for it in pat.left:
        if it.kind == "char" and it.min_n == 1:
            left_lits.append(it.char)
        else:
            break
    right_lits: list[str] = []
    for it in pat.right:
        if it.kind == "char" and it.min_n == 1:
            right_lits.append(it.char)
        else:
            break
    core_lit = "".join(reversed(left_lits)) + pat.target + "".join(right_lits)
    core_pos = len(left_lits)
    if (
        len(core_lit) < 2
        or has_base_override(core_lit, core_pos, pat.reading)
        or has_complementary_negation(core_lit, core_pos, pat.reading)
    ):
        return None
    overrides: list[str] = []
    if core_lit in lex_phrases:
        lex_r = lex_phrases[core_lit][core_pos]
        if lex_r != pat.reading:
            overrides.append(f"lexicon:{core_lit}={lex_r}")
    for br in sorted(base_literals.get((core_lit, core_pos), set())):
        if br != pat.reading:
            overrides.append(f"polyphone_words:{core_lit}={br}")
    if not overrides:
        return None
    return {
        "kind": "reading_override",
        "char": pat.target,
        "reading": pat.reading,
        "pattern": pat.raw,
        "examples": overrides,
        "count": len(overrides),
    }


def find_cross_boundary_hazard(
    pat: CompiledPattern,
    poly_cands: dict[str, set[str]],
    jieba_words: dict[str, tuple[int, str]],
    suffix_word_count: Counter[str],
    prefix_word_count: Counter[str],
) -> dict | None:
    if not is_pure_literal(pat.raw) or has_explicit_boundary_guard(pat):
        return None
    surf = literal_surface(pat.raw)
    if len(surf) != 2 or pat.target not in poly_cands:
        return None
    jb_info = jieba_words.get(surf)
    jb_freq = jb_info[0] if jb_info else 0
    target_pos = len(pat.left)
    other_ch = surf[1 - target_pos]
    target_jb = jieba_words.get(pat.target, (0, ""))[0]
    other_jb = jieba_words.get(other_ch, (0, ""))[0]
    affix_cnt = suffix_word_count[other_ch] if target_pos == 1 else prefix_word_count[other_ch]
    if (
        jb_freq <= RARE_COMPOUND_MAX_FREQ
        and target_jb >= HIGH_FREQ_TARGET_MIN
        and (other_jb >= HIGH_FREQ_NEIGHBOR_MIN or affix_cnt >= PRODUCTIVE_AFFIX_MIN_WORDS)
    ):
        return {
            "kind": "cross_boundary_2char",
            "char": pat.target,
            "reading": pat.reading,
            "pattern": pat.raw,
            "examples": [
                f"jieba_freq({surf})={jb_freq}, target_freq({pat.target})={target_jb}, "
                f"other_freq({other_ch})={other_jb}, affix_words={affix_cnt}"
            ],
            "count": 1,
        }
    return None


def run_lint(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    data_dir = repo / "zh_frontend/data"
    jieba_words = load_jieba_dict(data_dir)
    char_defaults, lex_phrases = load_lexicon(data_dir)
    poly_cands = load_poly_cands(data_dir)

    base_pats = parse_polyphone_table(read_table_at_ref(repo, args.base))
    head_pats = parse_polyphone_table(read_table_at_ref(repo, args.head))

    base_set = {(p.target, p.reading, p.guess, p.raw) for p in base_pats}
    added_pats = [p for p in head_pats if (p.target, p.reading, p.guess, p.raw) not in base_set]

    head_by_char: dict[str, list[CompiledPattern]] = defaultdict(list)
    for p in head_pats:
        head_by_char[p.target].append(p)
    for lst in head_by_char.values():
        lst.sort(key=lambda x: x.weight, reverse=True)

    base_by_char: dict[str, list[CompiledPattern]] = defaultdict(list)
    base_literals: dict[tuple[str, int], set[str]] = defaultdict(set)
    for p in base_pats:
        base_by_char[p.target].append(p)
        if is_pure_literal(p.raw) and not p.guess:
            surf = literal_surface(p.raw)
            if len(surf) >= 2:
                base_literals[(surf, len(p.left))].add(p.reading)
    for lst in base_by_char.values():
        lst.sort(key=lambda x: x.weight, reverse=True)

    known_words_by_char: dict[str, list[str]] = defaultdict(list)
    for w in set(jieba_words.keys()) | set(lex_phrases.keys()):
        if len(w) < 2 or not all("\u4e00" <= c <= "\u9fff" for c in w):
            continue
        for c in set(w):
            known_words_by_char[c].append(w)

    suffix_word_count: Counter[str] = Counter()
    prefix_word_count: Counter[str] = Counter()
    for w, (freq, _pos) in jieba_words.items():
        if len(w) >= 2 and freq >= 20 and all("\u4e00" <= c <= "\u9fff" for c in w):
            suffix_word_count[w[-1]] += 1
            prefix_word_count[w[0]] += 1

    def expected_subword_reading(subword: str, pos: int) -> str | None:
        if subword in lex_phrases and pos < len(lex_phrases[subword]):
            return lex_phrases[subword][pos]
        for p in head_by_char.get(subword[pos], ()):
            if not p.guess and is_pure_literal(p.raw) and literal_surface(p.raw) == subword and len(p.left) == pos:
                return p.reading
        if subword in jieba_words:
            return char_defaults.get(subword[pos])
        return None

    def winning_head_reading(word: str, pos: int) -> tuple[str, str, int] | None:
        for p in head_by_char.get(word[pos], ()):
            if not p.guess and match_pattern(p, word, pos) is not None:
                return (p.reading, p.raw, p.weight)
        return None

    def has_base_override(core_lit: str, core_pos: int, reading: str) -> bool:
        return any(
            not p.guess and p.reading == reading and core_lit in p.raw
            for p in base_by_char.get(core_lit[core_pos], ())
        )

    def has_complementary_negation(core_lit: str, core_pos: int, reading: str) -> bool:
        return any(
            not p.guess and p.reading != reading and core_lit in p.raw and has_explicit_boundary_guard(p)
            for p in head_by_char.get(core_lit[core_pos], ())
        )

    findings: list[dict] = []
    seen_added: set[tuple[str, str, str]] = set()

    for pat in added_pats:
        if pat.guess:
            continue
        key = (pat.target, pat.reading, pat.raw)
        if key in seen_added:
            continue
        seen_added.add(key)

        for hit in (
            find_word_collisions(
                pat,
                known_words_by_char.get(pat.target, []),
                jieba_words,
                lex_phrases,
                expected_subword_reading,
                winning_head_reading,
            ),
            find_reading_overrides(
                pat,
                lex_phrases,
                base_literals,
                has_base_override,
                has_complementary_negation,
            ),
            find_cross_boundary_hazard(
                pat,
                poly_cands,
                jieba_words,
                suffix_word_count,
                prefix_word_count,
            ),
        ):
            if hit is not None:
                findings.append(hit)

    report = {
        "base": args.base,
        "head": args.head,
        "added_or_modified_patterns": len(seen_added),
        "finding_count": len(findings),
        "findings": findings,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"[lint] base={args.base} head={args.head} "
            f"added_or_modified={len(seen_added)} findings={len(findings)}"
        )
        for f in findings:
            ex = ", ".join(f["examples"][:6])
            print(
                f"  - [{f['kind']}] {f['char']} {f['reading']} `{f['pattern']}` "
                f"({f['count']}): {ex}"
            )
    return 1 if findings else 0


def norm_py(py: str) -> str:
    s = py.strip().lower().replace("ü", "u:")
    if s.startswith(("lv", "nv", "lve", "nve")):
        s = s[0] + "u:" + s[2:]
    return s


def base_syl(py: str) -> str:
    return py[:-1] if py and py[-1].isdigit() else py


def load_corpus(path: Path) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = []
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec["text"]
                pys = rec.get("aishell3_pinyin") or rec.get("pinyin")
                if not pys or len(text) != len(pys):
                    continue
                rows.append((text, [norm_py(p) for p in pys]))
    else:
        # AISHELL-3 content.txt format: `<utt_id>\tchar py char py ...`
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "\t" not in line:
                    continue
                _, body = line.split("\t", 1)
                toks = body.split()
                if len(toks) % 2 != 0:
                    continue
                chars = toks[0::2]
                pys = [norm_py(p) for p in toks[1::2]]
                text = "".join(chars)
                if len(text) == len(pys):
                    rows.append((text, pys))
    return rows


def run_batch_frontend(bin_path: Path, texts: list[str]) -> list[list[str]]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
    proc = subprocess.run(
        [str(bin_path), "--batch-jsonl"],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    out: list[list[str]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out.append([norm_py(p) for p in rec["pinyin"]])
    assert len(out) == len(texts), f"Expected {len(texts)} lines, got {len(out)}"
    return out


def run_diff(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    corpus_path = Path(args.corpus).resolve()
    base_bin = Path(args.base_bin).resolve()
    head_bin = Path(args.head_bin).resolve()

    rows = load_corpus(corpus_path)
    texts = [r[0] for r in rows]
    base_preds = run_batch_frontend(base_bin, texts)
    head_preds = run_batch_frontend(head_bin, texts)

    base_pats = parse_polyphone_table(read_table_at_ref(repo, args.base))
    head_pats = parse_polyphone_table(read_table_at_ref(repo, args.head))
    base_set = {(p.target, p.reading, p.guess, p.raw) for p in base_pats}
    added_by_char: dict[str, list[CompiledPattern]] = defaultdict(list)
    for p in head_pats:
        if (p.target, p.reading, p.guess, p.raw) not in base_set:
            added_by_char[p.target].append(p)
    for lst in added_by_char.values():
        lst.sort(key=lambda x: x.weight, reverse=True)

    def attribute(text: str, pos: int, head_py: str) -> str:
        ch = text[pos]
        for p in added_by_char.get(ch, ()):
            if p.reading == head_py and match_pattern(p, text, pos) is not None:
                return f"pw:{p.raw}->{p.reading}"
        for p in added_by_char.get(ch, ()):
            if match_pattern(p, text, pos) is not None:
                return f"pw:{p.raw}->{p.reading}"
        return "code/lexicon/removed_rule"

    aligned_sents = 0
    total_chars = 0
    fixed_all = 0
    broken_all = 0
    fixed_non_neutral = 0
    broken_non_neutral = 0

    broken_clusters_all: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    broken_clusters_nn: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    fixed_clusters_nn: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    broken_by_char_nn: Counter[str] = Counter()
    fixed_by_char_nn: Counter[str] = Counter()

    for (text, gold), bp, hp in zip(rows, base_preds, head_preds):
        if len(bp) != len(gold) or len(hp) != len(gold):
            continue
        aligned_sents += 1
        for i, (ch, g, b, h) in enumerate(zip(text, gold, bp, hp)):
            total_chars += 1
            if b == h:
                continue
            pure_neutral_same_base = (
                base_syl(b) == base_syl(h) == base_syl(g)
                and ("5" in (b[-1:], h[-1:], g[-1:]))
            )
            rule = attribute(text, i, h)
            lo = max(0, i - 6)
            hi = min(len(text), i + 7)
            snippet = f"{text[lo:i]}【{ch}】{text[i + 1 : hi]}"
            if b != g and h == g:
                fixed_all += 1
                if not pure_neutral_same_base:
                    fixed_non_neutral += 1
                    fixed_by_char_nn[ch] += 1
                    fixed_clusters_nn[(ch, g, b, h, rule)].append(snippet)
            elif b == g and h != g:
                broken_all += 1
                broken_clusters_all[(ch, g, b, h, rule)].append(snippet)
                if not pure_neutral_same_base:
                    broken_non_neutral += 1
                    broken_by_char_nn[ch] += 1
                    broken_clusters_nn[(ch, g, b, h, rule)].append(snippet)

    def summarize(clusters: dict[tuple[str, str, str, str, str], list[str]], limit: int) -> list[dict]:
        ranked = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        return [
            {
                "char": ch,
                "gold": g,
                "base": b,
                "head": h,
                "rule": rule,
                "count": len(sents),
                "examples": sents[:6],
            }
            for (ch, g, b, h, rule), sents in ranked[:limit]
        ]

    report = {
        "corpus": str(corpus_path),
        "sentences_loaded": len(rows),
        "sentences_aligned": aligned_sents,
        "chars_compared": total_chars,
        "all": {
            "fixed": fixed_all,
            "broken": broken_all,
            "net": fixed_all - broken_all,
        },
        "non_neutral_tone": {
            "fixed": fixed_non_neutral,
            "broken": broken_non_neutral,
            "net": fixed_non_neutral - broken_non_neutral,
        },
        "top_broken_all": summarize(broken_clusters_all, args.top),
        "top_broken_non_neutral": summarize(broken_clusters_nn, args.top),
        "top_fixed_non_neutral": summarize(fixed_clusters_nn, args.top),
        "broken_by_char_non_neutral": broken_by_char_nn.most_common(30),
        "fixed_by_char_non_neutral": fixed_by_char_nn.most_common(30),
    }

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[diff] corpus={corpus_path.name} aligned_sents={aligned_sents}/{len(rows)} chars={total_chars}"
    )
    print(f"  ALL             : +{fixed_all} fixed / -{broken_all} broken (net {fixed_all - broken_all:+d})")
    print(
        f"  NON-NEUTRAL-TONE: +{fixed_non_neutral} fixed / -{broken_non_neutral} broken "
        f"(net {fixed_non_neutral - broken_non_neutral:+d})"
    )
    print(f"\nTop -{args.top} BROKEN clusters (non-neutral-tone):")
    for c in report["top_broken_non_neutral"]:
        print(
            f"  -{c['count']:3d}  {c['char']}  gold={c['gold']} base={c['base']} -> head={c['head']}  "
            f"[{c['rule']}]  ex: {' | '.join(c['examples'][:4])}"
        )
    print(f"\nTop -{min(args.top, 20)} BROKEN clusters (ALL incl. neutral tone):")
    for c in report["top_broken_all"][:20]:
        print(
            f"  -{c['count']:3d}  {c['char']}  gold={c['gold']} base={c['base']} -> head={c['head']}  "
            f"[{c['rule']}]  ex: {' | '.join(c['examples'][:4])}"
        )
    return 0


def load_cedict(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#") or "[" not in line or "]" not in line:
                continue
            parts = line.split(" ", 2)
            if len(parts) < 2:
                continue
            simp = parts[1]
            py = line[line.index("[") + 1 : line.index("]")].lower().strip()
            out.setdefault(simp, []).append(py)
    return out


def run_dict_diff(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    data_dir = repo / "zh_frontend/data"
    base_bin = Path(args.base_bin).resolve()
    head_bin = Path(args.head_bin).resolve()

    jieba_words = load_jieba_dict(data_dir)
    char_defaults, lex_phrases, known_defaults = load_lexicon_with_kd(data_dir)
    cedict = load_cedict(Path(args.cedict).resolve()) if args.cedict else {}

    head_pats = parse_polyphone_table(read_table_at_ref(repo, args.head))
    head_by_char: dict[str, list[CompiledPattern]] = defaultdict(list)
    for p in head_pats:
        if not p.guess:
            head_by_char[p.target].append(p)
    for lst in head_by_char.values():
        lst.sort(key=lambda x: x.weight, reverse=True)

    word_set: set[str] = set()
    for src in (jieba_words.keys(), lex_phrases.keys(), known_defaults):
        for w in src:
            if args.min_len <= len(w) <= args.max_len and all("\u4e00" <= c <= "\u9fff" for c in w):
                word_set.add(w)
    words = sorted(word_set, key=lambda w: (-jieba_words.get(w, (0, ""))[0], w))

    base_preds = run_batch_frontend(base_bin, words)
    head_preds = run_batch_frontend(head_bin, words)

    changed: list[dict] = []
    kd_shadows: list[dict] = []
    source_counts: Counter[str] = Counter()

    for w, bp, hp in zip(words, base_preds, head_preds):
        if bp == hp:
            continue
        freq = jieba_words.get(w, (0, ""))[0]
        diffs = [
            f"{w[i] if len(w) == len(bp) else '?'}:{x}>{y}"
            for i, (x, y) in enumerate(zip(bp, hp))
            if x != y
        ]
        if w in known_defaults:
            src_kind = "known_default"
        elif w in lex_phrases:
            src_kind = "lexicon_phrase"
        else:
            src_kind = "rule_or_subphrase"
        source_counts[src_kind] += 1

        shadowed_pw: list[str] = []
        if w in known_defaults:
            for pos, ch in enumerate(w):
                cd = char_defaults.get(ch)
                for p in head_by_char.get(ch, ()):
                    if match_pattern(p, w, pos) is not None:
                        if p.reading != cd:
                            shadowed_pw.append(f"{ch}:{p.raw}->{p.reading}")
                        break

        rec = {
            "freq": freq,
            "word": w,
            "diffs": diffs,
            "base": bp,
            "head": hp,
            "source": src_kind,
            "shadowed_pw": shadowed_pw,
            "cedict": cedict.get(w, []),
        }
        changed.append(rec)
        if shadowed_pw:
            kd_shadows.append(rec)

    report = {
        "base_bin": str(base_bin),
        "head_bin": str(head_bin),
        "words_checked": len(words),
        "changed_count": len(changed),
        "source_counts": dict(source_counts),
        "kd_shadow_count": len(kd_shadows),
        "kd_shadows": kd_shadows,
        "changed": changed,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[dict-diff] words={len(words):,} changed={len(changed)} "
        f"(known_default={source_counts['known_default']}, "
        f"lexicon_phrase={source_counts['lexicon_phrase']}, "
        f"rule_or_subphrase={source_counts['rule_or_subphrase']}) "
        f"kd_shadows={len(kd_shadows)}"
    )
    shown = changed if args.limit <= 0 else changed[: args.limit]
    for rec in shown:
        tag = f"[{rec['source']}]"
        if rec["shadowed_pw"]:
            tag += f" SHADOW({','.join(rec['shadowed_pw'])})"
        ce = f" | {' / '.join(rec['cedict'])}" if rec["cedict"] else ""
        print(f"  {rec['freq']:6d} {rec['word']} {' '.join(rec['diffs'])} {tag}{ce}")
    if args.limit > 0 and len(changed) > args.limit:
        print(f"  ... ({len(changed) - args.limit} more; pass --limit 0 to print all)")

    if args.fail_on_shadow and kd_shadows:
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Shift-left polyphone diff auditor for zh_frontend")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint", help="Check added/modified polyphone_words.txt patterns for collisions")
    p_lint.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    p_lint.add_argument("--base", default="HEAD~1")
    p_lint.add_argument("--head", default="WORKTREE")
    p_lint.add_argument("--json", action="store_true")

    p_diff = sub.add_parser("diff", help="Grouped +fixed / -broken regression diff across a labeled corpus")
    p_diff.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    p_diff.add_argument("--base", default="HEAD~1")
    p_diff.add_argument("--head", default="WORKTREE")
    p_diff.add_argument("--base-bin", required=True)
    p_diff.add_argument("--head-bin", required=True)
    p_diff.add_argument("--corpus", required=True)
    p_diff.add_argument("--top", type=int, default=40)
    p_diff.add_argument("--out-json", default=None)

    p_dict = sub.add_parser(
        "dict-diff",
        help="Diff base vs head binaries across the full jieba+lexicon multi-char word dictionary",
    )
    p_dict.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    p_dict.add_argument("--head", default="WORKTREE")
    p_dict.add_argument("--base-bin", required=True)
    p_dict.add_argument("--head-bin", required=True)
    p_dict.add_argument("--min-len", type=int, default=2)
    p_dict.add_argument("--max-len", type=int, default=6)
    p_dict.add_argument("--cedict", default=None)
    p_dict.add_argument("--limit", type=int, default=100)
    p_dict.add_argument("--out-json", default=None)
    p_dict.add_argument(
        "--fail-on-shadow",
        action="store_true",
        help="Exit non-zero if any changed word in known_default shadows a non-guess polyphone_words.txt rule",
    )

    args = ap.parse_args()
    if args.cmd == "lint":
        return run_lint(args)
    if args.cmd == "dict-diff":
        return run_dict_diff(args)
    return run_diff(args)


if __name__ == "__main__":
    sys.exit(main())
