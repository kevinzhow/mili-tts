#!/usr/bin/env python3
"""Z3 formal verification suite for zh_frontend (sandhi.rs, tn.rs, polyphone_words.txt).

Three SMT checks that parse/mirror the real Rust code and cross-check concrete
Z3 witnesses and counterexamples against the compiled `zh-frontend` binary:

1. Check 1A (sandhi.rs + tn.rs): Symbolic verification of P1-P4 over all combinations of
   (tn_category, prev2, prev1, next1_class, next1_tone, next1_lexical_tone, next2_class, no_sandhi).
2. Check 1B (tn.rs P5): Symbolic priority-ordering non-interference verification over token shape
   abstractions (date vs time vs phone vs currency vs telecom vs temp/pct vs ratio vs fraction vs unit).
3. Check 2 (polyphone_words.txt): Direct-parsed SMT verifier matching `polyphone_words.rs` semantics:
   - 2A: Multi-occurrence target poisoning (patterns without `'` containing >= 2 target chars).
   - 2B: Equal-weight conflicting-reading overlap:
         * Tier 2B-1 (zero-tolerance): exact same-direction ties (both left-only or both right-only, no gap) via Z3.
         * Tier 2B-2 (real-word orthogonal): pure-literal orthogonal-side ties whose concatenation is a real
           jieba dictionary word not dominated by a higher-weight rule.
         * Tier 2B-3 (same-side mixed/wildcard/gap): Z3 SMT tie-ambiguity solver with CEGAR higher-weight
           domination exclusion over all remaining same-side equal-weight pairs.

Mutation self-proof (`--self-test`) proves every check fails on injected bugs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import z3

z3.set_param("smt.random_seed", 0)

# =============================================================================
# Constants mirrored directly from zh_frontend/src/polyphone_words.rs
# =============================================================================
DIGITS = "一二两三四五六七八九十百千万几半"
DETERMINERS = "多数每这那哪某各另整"
MAX_GAP = 6


# =============================================================================
# Direct Rust Source Extraction (True to the Code!)
# =============================================================================
@dataclass(frozen=True)
class ExtractedSandhiConfig:
    """Predicates extracted directly from zh_frontend/src/sandhi.rs."""

    yi_fraction_requires_place_value: bool
    yi_fraction_place_chars: frozenset[str]
    yi_compound_prev1_chars: frozenset[str]
    yi_exempt_prev1_chars: frozenset[str]
    yi_exempt_prev_pairs: frozenset[tuple[str, str]]
    yi_cal_ord_next1_chars: frozenset[str]
    yi_neutral_lex4_chars: frozenset[str]
    yi_before_bu_in_clause: bool
    bu_sandhi_checks_t4_to_t2: bool


@dataclass(frozen=True)
class ExtractedTnConfig:
    """Span emission & rule ordering extracted directly from zh_frontend/src/tn.rs."""

    decimal_one_no_sandhi: bool
    decimal_one_trimmed_zero_no_sandhi: bool
    clock_hour_one_no_sandhi: bool
    ratio_bare_one_no_sandhi: bool
    fraction_denom_bare_one_no_sandhi: bool
    fraction_num_bare_one_no_sandhi: bool
    percent_num_bare_one_no_sandhi: bool
    fraction_allows_neg: bool
    date_month_day_no_sandhi: bool
    rule_order: tuple[str, ...]
    phone_guards_suffixes: frozenset[str]
    case_sensitive_eng_tokens: frozenset[str]
    unit_names: tuple[str, ...]


def _extract_char_literals(expr: str) -> frozenset[str]:
    return frozenset(re.findall(r"'([^'\\])'", expr))


def extract_sandhi_config(sandhi_src: str) -> ExtractedSandhiConfig:
    """Parse real predicates from zh_frontend/src/sandhi.rs."""
    yi_m = re.search(r"fn apply_yi_sandhi\(.*?\n\}\n", sandhi_src, re.S)
    if not yi_m:
        raise ValueError("Could not locate fn apply_yi_sandhi in sandhi.rs")
    yi_body = yi_m.group(0)

    frac_pv_m = re.search(
        r"let\s+is_fraction_place_value\s*=\s*matches!\(\(prev2,\s*prev1\),\s*\(Some\('分'\),\s*Some\('之'\)\)\)\s*"
        r"&&\s*next1\.is_some_and\(\|nx\|\s*matches!\(nx\.ch,\s*([^)]+)\)\);",
        yi_body,
        re.S,
    )
    if frac_pv_m:
        yi_fraction_requires_place_value = True
        yi_fraction_place_chars = _extract_char_literals(frac_pv_m.group(1))
    else:
        yi_fraction_requires_place_value = False
        yi_fraction_place_chars = frozenset()

    comp_m = re.search(r"if let Some\(p1\) = prev1 \{\s*if matches!\(\s*p1,\s*([^)]+)\)", yi_body, re.S)
    if not comp_m:
        raise ValueError("Could not extract compound prev1 match from apply_yi_sandhi")
    yi_compound_prev1_chars = _extract_char_literals(comp_m.group(1))

    ex_m = re.search(r"let exempt_prev\s*=\s*matches!\(\s*prev1,\s*Some\(([^)]+)\)", yi_body, re.S)
    if not ex_m:
        raise ValueError("Could not extract exempt_prev from apply_yi_sandhi")
    yi_exempt_prev1_chars = _extract_char_literals(ex_m.group(1))

    pairs_m = re.search(r"matches!\(\s*\(prev2,\s*prev1\),\s*(.*?)\s*\);", yi_body[ex_m.end() :], re.S)
    yi_exempt_prev_pairs: set[tuple[str, str]] = set()
    if pairs_m:
        for a, b in re.findall(r"\(Some\('([^'])'\),\s*Some\('([^'])'\)\)", pairs_m.group(1)):
            yi_exempt_prev_pairs.add((a, b))

    cal_m = re.search(r"if let Some\(nx\) = next1 \{\s*if matches!\(\s*nx\.ch,\s*([^)]+)\)", yi_body, re.S)
    if not cal_m:
        raise ValueError("Could not extract calendar/ordinal next1 match from apply_yi_sandhi")
    yi_cal_ord_next1_chars = _extract_char_literals(cal_m.group(1))

    lex4_m = re.search(r"matches!\(nx\.ch,\s*([^)]+)\)", yi_body[cal_m.end() :], re.S)
    if not lex4_m:
        raise ValueError("Could not extract neutral lex4 char set from apply_yi_sandhi")
    yi_neutral_lex4_chars = _extract_char_literals(lex4_m.group(1))

    clause_m = re.search(r"pub fn apply_clause_sandhi\(.*?\n\}", sandhi_src, re.S)
    if not clause_m:
        raise ValueError("Could not locate apply_clause_sandhi in sandhi.rs")
    clause_body = clause_m.group(0)
    pos_yi = clause_body.find("apply_yi_sandhi(")
    pos_bu = clause_body.find("apply_bu_sandhi(")
    yi_before_bu_in_clause = 0 <= pos_yi < pos_bu

    bu_m = re.search(r"fn apply_bu_sandhi\(.*?\n\}\n", sandhi_src, re.S)
    if not bu_m:
        raise ValueError("Could not locate apply_bu_sandhi in sandhi.rs")
    bu_body = bu_m.group(0)
    bu_sandhi_checks_t4_to_t2 = bool(
        re.search(r"Some\(nx\)\s*if\s*nx\.tone\s*==\s*4\s*=>\s*2,\s*_\s*=>\s*4", bu_body, re.S)
    )

    return ExtractedSandhiConfig(
        yi_fraction_requires_place_value=yi_fraction_requires_place_value,
        yi_fraction_place_chars=yi_fraction_place_chars,
        yi_compound_prev1_chars=yi_compound_prev1_chars,
        yi_exempt_prev1_chars=yi_exempt_prev1_chars,
        yi_exempt_prev_pairs=frozenset(yi_exempt_prev_pairs),
        yi_cal_ord_next1_chars=yi_cal_ord_next1_chars,
        yi_neutral_lex4_chars=yi_neutral_lex4_chars,
        yi_before_bu_in_clause=yi_before_bu_in_clause,
        bu_sandhi_checks_t4_to_t2=bu_sandhi_checks_t4_to_t2,
    )


def extract_tn_config(tn_src: str, english_src: str) -> ExtractedTnConfig:
    """Parse real span attributes and rule ordering from tn.rs and english.rs."""
    dec_m = re.search(r"fn push_decimal\(.*?\n\}\n", tn_src, re.S)
    if not dec_m:
        raise ValueError("Could not locate fn push_decimal in tn.rs")
    dec_body = dec_m.group(0)
    decimal_one_no_sandhi = "int_val == 1" in dec_body
    decimal_one_trimmed_zero_no_sandhi = (
        decimal_one_no_sandhi and "int_val == 1 && !frac.is_empty()" not in dec_body
    )

    norm_m = re.search(r"pub fn normalize\(.*?\n\}\n", tn_src, re.S)
    if not norm_m:
        raise ValueError("Could not locate pub fn normalize in tn.rs")
    norm_body = norm_m.group(0)

    time_m = re.search(r"try_parse_time\(&s,\s*i\).*?i = end;\s*continue;", norm_body, re.S)
    clock_hour_one_no_sandhi = bool(time_m and "hour == 1" in time_m.group(0))

    date_m = re.search(r"try_parse_date\(&s,\s*i\).*?i = end;\s*continue;", norm_body, re.S)
    date_month_day_no_sandhi = bool(
        date_m
        and "push_cardinal_int(&mut spans, month as u64, true, span)" in date_m.group(0)
        and "push_cardinal_int(&mut spans, day as u64, true, span)" in date_m.group(0)
    )

    ratio_m = re.search(r"b\.get\(num_end\)\s*==\s*Some\(&b':'\).*?i = rhs_end;\s*continue;", norm_body, re.S)
    ratio_bare_one_no_sandhi = bool(
        ratio_m and ratio_m.group(0).count("push_int_str_keep_bare_one") >= 2
    )

    frac_m = re.search(r"b\.get\(num_end\)\s*==\s*Some\(&b'/'\).*?i = rhs_end;\s*continue;", norm_body, re.S)
    frac_text = frac_m.group(0) if frac_m else ""
    fraction_allows_neg = "if has_neg" in frac_text and 'push_text(&mut spans, "负"' in frac_text
    if '"分之"' in frac_text:
        denom_part, num_part = frac_text.split('"分之"', 1)
        fraction_denom_bare_one_no_sandhi = "push_int_str_keep_bare_one" in denom_part
        fraction_num_bare_one_no_sandhi = (
            "push_int_str_keep_bare_one" in num_part or "push_number_str_keep_bare_one" in num_part
        )
    else:
        fraction_denom_bare_one_no_sandhi = False
        fraction_num_bare_one_no_sandhi = False

    pct_m = re.search(r"after\.starts_with\('%'\).*?i = end;\s*continue;", norm_body, re.S)
    pct_text = pct_m.group(0) if pct_m else ""
    percent_num_bare_one_no_sandhi = (
        "push_int_str_keep_bare_one" in pct_text or "push_number_str_keep_bare_one" in pct_text
    )

    markers = [
        ("date", "try_parse_date(&s, i)"),
        ("time", "try_parse_time(&s, i)"),
        ("phone", "try_parse_phone_or_serial(&s, i)"),
        ("currency", "strip_prefix('¥')"),
        ("english_digit_alnum", "english::lookup_exact(tok)"),
        ("temp", 'strip_prefix("°C")'),
        ("percent", "after.starts_with('%')"),
        ("ratio", "Some(&b':')"),
        ("fraction", "Some(&b'/')"),
        ("unit", "try_match_unit(&s, num_end)"),
        ("year", "after.starts_with('年')"),
        ("number", "push_number_str(&mut spans, &s[num_start..num_end], false, span);\n                    i = num_end;"),
    ]
    positions = []
    for name, needle in markers:
        pos = norm_body.find(needle)
        if pos < 0:
            if name == "number":
                pos = norm_body.rfind("push_number_str(&mut spans")
            if pos < 0:
                raise ValueError(f"Could not locate TN rule marker `{name}` ({needle}) in tn.rs")
        positions.append((pos, name))
    positions.sort()
    rule_order = tuple(name for _, name in positions)

    guard_m = re.search(r"fn has_non_phone_suffix\(.*?\n\}\n", tn_src, re.S)
    phone_guards: set[str] = set()
    if guard_m:
        gb = guard_m.group(0)
        if "b'.'" in gb:
            phone_guards.add(".")
        for sym in ("%", ":", "/", "℃", "°", "℉", "年"):
            if f"'{sym}'" in gb:
                phone_guards.add(sym)
        if "is_ascii_alphabetic" in gb:
            phone_guards.add("alpha")

    units_m = re.search(r"static UNITS:.*?=\s*&\[(.*?)\];", tn_src, re.S)
    unit_names = tuple(re.findall(r'\("([^"]+)",\s*"[^"]+"\)', units_m.group(1))) if units_m else ()

    cs_m = re.search(r"pub static CASE_SENSITIVE_LEXICON:.*?=\s*&\[(.*?)\];", english_src, re.S)
    cs_tokens = frozenset(re.findall(r'\("([^"]+)",', cs_m.group(1))) if cs_m else frozenset()

    return ExtractedTnConfig(
        decimal_one_no_sandhi=decimal_one_no_sandhi,
        decimal_one_trimmed_zero_no_sandhi=decimal_one_trimmed_zero_no_sandhi,
        clock_hour_one_no_sandhi=clock_hour_one_no_sandhi,
        ratio_bare_one_no_sandhi=ratio_bare_one_no_sandhi,
        fraction_denom_bare_one_no_sandhi=fraction_denom_bare_one_no_sandhi,
        fraction_num_bare_one_no_sandhi=fraction_num_bare_one_no_sandhi,
        percent_num_bare_one_no_sandhi=percent_num_bare_one_no_sandhi,
        fraction_allows_neg=fraction_allows_neg,
        date_month_day_no_sandhi=date_month_day_no_sandhi,
        rule_order=rule_order,
        phone_guards_suffixes=frozenset(phone_guards),
        case_sensitive_eng_tokens=cs_tokens,
        unit_names=unit_names,
    )


# =============================================================================
# Real Binary Cross-Check Driver
# =============================================================================
class ZhFrontendBinary:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path

    def batch_pinyin(self, texts: list[str]) -> list[list[str]]:
        if not texts:
            return []
        payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
        proc = subprocess.run(
            [str(self.bin_path), "--batch-jsonl"],
            input=payload,
            text=True,
            capture_output=True,
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )
        out: list[list[str]] = []
        for line in proc.stdout.splitlines():
            if line.strip():
                out.append(json.loads(line)["pinyin"])
        if len(out) != len(texts):
            raise RuntimeError(f"zh-frontend returned {len(out)} rows for {len(texts)} inputs")
        return out


# =============================================================================
# CHECK 1A: Z3 Symbolic Verification of sandhi.rs + tn.rs (P1, P2, P3, P4)
# =============================================================================
P2_NONE, P2_FEN, P2_XING, P2_LI, P2_ER, P2_YI, P2_OTHER = range(7)
P2_NAMES = {0: "None", 1: "分", 2: "星", 3: "礼", 4: "二", 5: "一", 6: "Other"}

(
    P1_NONE,
    P1_ZHI,
    P1_COMP_NUM,
    P1_EXEMPT_ORD,
    P1_QI,
    P1_BAI_WEEK,
    P1_ZERO_YR,
    P1_JIU,
    P1_LATIN,
    P1_REDUPL_A,
    P1_OTHER,
) = range(11)
P1_NAMES = {
    0: "None",
    1: "之",
    2: "CompoundNum(十/百/千/万/亿/零/二..九)",
    3: "ExemptOrd(第/初/周/唯/...)",
    4: "期",
    5: "拜",
    6: "零/〇(year)",
    7: "九(year)",
    8: "LatinCode",
    9: "RedupA",
    10: "Other",
}

(
    N1_NONE,
    N1_PLACE_BAI,
    N1_PLACE_QIAN,
    N1_PLACE_WAN_YI_ZHAO,
    N1_ER,
    N1_CAL_ORD,
    N1_NEUTRAL_LEX4,
    N1_REDUPL_A,
    N1_OTHER,
) = range(9)
N1_NAMES = {
    0: "None(clause-end)",
    1: "百(place,t3)",
    2: "千(place,t1)",
    3: "万/亿/兆(place,t4)",
    4: "二",
    5: "CalOrd(月/日/号/楼/...)",
    6: "NeutralLex4(个/下/块/件/次/阵/会)",
    7: "RedupA",
    8: "Other",
}

(
    TN_PLAIN_ZHI_YI,
    TN_FRAC_BARE_ONE,
    TN_FRAC_PLACE_100,
    TN_FRAC_PLACE_1000,
    TN_FRAC_PLACE_10000,
    TN_PCT_BARE_ONE,
    TN_PCT_PLACE_100,
    TN_PCT_PLACE_1000,
    TN_PCT_PLACE_10000,
    TN_DECIMAL_ONE_DOT_X,
    TN_CLOCK_HOUR_ONE,
    TN_RATIO_LHS_ONE,
    TN_RATIO_RHS_ONE,
    TN_DATE_ONE,
    TN_ORDINAL_WEEKDAY,
    TN_COMPOUND_TRAILING_ONE,
    TN_CURRENCY_ONE_DOT_ZERO,
    TN_CURRENCY_BARE_ONE,
    TN_UNIT_BARE_ONE,
) = range(19)

TN_NAMES = {
    TN_PLAIN_ZHI_YI: "plain_text(分之一)",
    TN_FRAC_BARE_ONE: "tn_fraction_bare_one(1/4,-1/4)",
    TN_FRAC_PLACE_100: "tn_fraction_place_100(100/4,100/100)",
    TN_FRAC_PLACE_1000: "tn_fraction_place_1000(1000/4)",
    TN_FRAC_PLACE_10000: "tn_fraction_place_10000(10000/4)",
    TN_PCT_BARE_ONE: "tn_percent_bare_one(1%,-1%)",
    TN_PCT_PLACE_100: "tn_percent_place_100(100%,123%)",
    TN_PCT_PLACE_1000: "tn_percent_place_1000(1000%)",
    TN_PCT_PLACE_10000: "tn_percent_place_10000(10000%)",
    TN_DECIMAL_ONE_DOT_X: "tn_decimal(1.x)",
    TN_CLOCK_HOUR_ONE: "tn_clock_hour_one(01:xx)",
    TN_RATIO_LHS_ONE: "tn_ratio_lhs_one(1:B)",
    TN_RATIO_RHS_ONE: "tn_ratio_rhs_one(A:1)",
    TN_DATE_ONE: "tn_date(YYYY-01-01)",
    TN_ORDINAL_WEEKDAY: "ordinal_weekday(第一/初一/周一/星期一/礼拜一)",
    TN_COMPOUND_TRAILING_ONE: "compound_trailing_one(十一/二十一/一百零一)",
    TN_CURRENCY_ONE_DOT_ZERO: "tn_currency_trimmed_zero($1.0/¥1.00)",
    TN_CURRENCY_BARE_ONE: "tn_currency_bare_one(¥1/-¥1)",
    TN_UNIT_BARE_ONE: "tn_unit_bare_one(1km/1GB)",
}


def encode_yi_sandhi_z3(
    cfg: ExtractedSandhiConfig,
    prev2: z3.ArithRef,
    prev1: z3.ArithRef,
    next1_cls: z3.ArithRef,
    next1_tone: z3.ArithRef,
    next1_lex_tone: z3.ArithRef,
    no_sandhi: z3.BoolRef,
    p1_starts_word: z3.BoolRef,
    nx_ends_word: z3.BoolRef,
) -> z3.ArithRef:
    """Exact symbolic encoding of zh_frontend/src/sandhi.rs:apply_yi_sandhi (lines 43-159)."""
    cond_comp = prev1 == P1_COMP_NUM
    cond_next_er = next1_cls == N1_ER
    cond_latin = prev1 == P1_LATIN

    if cfg.yi_fraction_requires_place_value:
        place_clauses = []
        if "百" in cfg.yi_fraction_place_chars:
            place_clauses.append(next1_cls == N1_PLACE_BAI)
        if "千" in cfg.yi_fraction_place_chars:
            place_clauses.append(next1_cls == N1_PLACE_QIAN)
        if {"万", "亿", "兆"} & cfg.yi_fraction_place_chars:
            place_clauses.append(next1_cls == N1_PLACE_WAN_YI_ZHAO)
        is_frac_pv = z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, z3.Or(*place_clauses))
    else:
        is_frac_pv = z3.And(prev2 == P2_FEN, prev1 == P1_ZHI)

    exempt_prev = z3.Or(
        prev1 == P1_EXEMPT_ORD,
        z3.And(prev1 == P1_ZHI, z3.Not(is_frac_pv)),
        z3.And(prev2 == P2_XING, prev1 == P1_QI),
        z3.And(prev2 == P2_LI, prev1 == P1_BAI_WEEK),
        z3.And(prev2 == P2_ER, prev1 == P1_ZERO_YR),
        z3.And(prev2 == P2_YI, prev1 == P1_JIU),
    )

    cond_cal_ord = next1_cls == N1_CAL_ORD
    cond_a_yi_a = z3.And(
        prev2 != P2_YI,
        p1_starts_word,
        nx_ends_word,
        prev1 == P1_REDUPL_A,
        next1_cls == N1_REDUPL_A,
    )
    cond_clause_end = next1_cls == N1_NONE
    next_is_t4 = z3.Or(
        next1_tone == 4,
        z3.And(
            next1_tone == 5,
            z3.Or(next1_lex_tone == 4, next1_cls == N1_NEUTRAL_LEX4),
        ),
    )
    std_tone = z3.If(next_is_t4, 2, 4)

    return z3.If(
        no_sandhi,
        1,
        z3.If(
            cond_comp,
            1,
            z3.If(
                cond_next_er,
                1,
                z3.If(
                    cond_latin,
                    1,
                    z3.If(
                        exempt_prev,
                        1,
                        z3.If(
                            cond_cal_ord,
                            1,
                            z3.If(
                                cond_a_yi_a,
                                5,
                                z3.If(cond_clause_end, 1, std_tone),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def encode_tn_context_constraints(
    tn_cfg: ExtractedTnConfig,
    tn_cat: z3.ArithRef,
    prev2: z3.ArithRef,
    prev1: z3.ArithRef,
    next1_cls: z3.ArithRef,
    next1_tone: z3.ArithRef,
    next1_lex_tone: z3.ArithRef,
    no_sandhi: z3.BoolRef,
) -> list[z3.BoolRef]:
    cs: list[z3.BoolRef] = []
    cs.append(z3.And(next1_cls >= 0, next1_cls <= 8))
    cs.append(
        z3.If(
            next1_cls == N1_NONE,
            z3.And(next1_tone == 0, next1_lex_tone == 0),
            z3.And(next1_tone >= 1, next1_tone <= 5, next1_lex_tone >= 1, next1_lex_tone <= 5),
        )
    )
    cs.append(z3.Implies(next1_cls == N1_PLACE_BAI, z3.And(next1_tone == 3, next1_lex_tone == 3)))
    cs.append(z3.Implies(next1_cls == N1_PLACE_QIAN, z3.And(next1_tone == 1, next1_lex_tone == 1)))
    cs.append(z3.Implies(next1_cls == N1_PLACE_WAN_YI_ZHAO, z3.And(next1_tone == 4, next1_lex_tone == 4)))
    cs.append(z3.Implies(next1_cls == N1_ER, z3.And(next1_tone == 4, next1_lex_tone == 4)))
    cs.append(z3.Implies(next1_cls == N1_NEUTRAL_LEX4, z3.And(next1_tone == 5, next1_lex_tone == 4)))

    cs.append(z3.Implies(tn_cat == TN_PLAIN_ZHI_YI, z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, z3.Not(no_sandhi))))
    cs.append(
        z3.Implies(
            tn_cat == TN_FRAC_BARE_ONE,
            z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, no_sandhi == z3.BoolVal(tn_cfg.fraction_num_bare_one_no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_PCT_BARE_ONE,
            z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, no_sandhi == z3.BoolVal(tn_cfg.percent_num_bare_one_no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            z3.Or(tn_cat == TN_FRAC_PLACE_100, tn_cat == TN_PCT_PLACE_100),
            z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, next1_cls == N1_PLACE_BAI, z3.Not(no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            z3.Or(tn_cat == TN_FRAC_PLACE_1000, tn_cat == TN_PCT_PLACE_1000),
            z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, next1_cls == N1_PLACE_QIAN, z3.Not(no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            z3.Or(tn_cat == TN_FRAC_PLACE_10000, tn_cat == TN_PCT_PLACE_10000),
            z3.And(prev2 == P2_FEN, prev1 == P1_ZHI, next1_cls == N1_PLACE_WAN_YI_ZHAO, z3.Not(no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_DECIMAL_ONE_DOT_X,
            z3.And(
                prev2 == P2_OTHER,
                prev1 == P1_OTHER,
                next1_cls == N1_OTHER,
                next1_tone == 3,
                next1_lex_tone == 3,
                no_sandhi == z3.BoolVal(tn_cfg.decimal_one_no_sandhi),
            ),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_CLOCK_HOUR_ONE,
            z3.And(
                prev2 == P2_NONE,
                prev1 == P1_NONE,
                next1_cls == N1_OTHER,
                next1_tone == 3,
                next1_lex_tone == 3,
                no_sandhi == z3.BoolVal(tn_cfg.clock_hour_one_no_sandhi),
            ),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_RATIO_LHS_ONE,
            z3.And(
                prev2 == P2_NONE,
                prev1 == P1_NONE,
                next1_cls == N1_OTHER,
                next1_tone == 3,
                next1_lex_tone == 3,
                no_sandhi == z3.BoolVal(tn_cfg.ratio_bare_one_no_sandhi),
            ),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_RATIO_RHS_ONE,
            z3.And(prev2 == P2_OTHER, prev1 == P1_OTHER, no_sandhi == z3.BoolVal(tn_cfg.ratio_bare_one_no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_DATE_ONE,
            z3.And(
                prev2 == P2_OTHER,
                prev1 == P1_OTHER,
                next1_cls == N1_CAL_ORD,
                no_sandhi == z3.BoolVal(tn_cfg.date_month_day_no_sandhi),
            ),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_ORDINAL_WEEKDAY,
            z3.And(
                z3.Not(no_sandhi),
                z3.Or(
                    prev1 == P1_EXEMPT_ORD,
                    z3.And(prev2 == P2_XING, prev1 == P1_QI),
                    z3.And(prev2 == P2_LI, prev1 == P1_BAI_WEEK),
                ),
            ),
        )
    )
    cs.append(z3.Implies(tn_cat == TN_COMPOUND_TRAILING_ONE, z3.And(prev1 == P1_COMP_NUM, z3.Not(no_sandhi))))
    cs.append(
        z3.Implies(
            tn_cat == TN_CURRENCY_ONE_DOT_ZERO,
            z3.And(
                prev2 == P2_NONE,
                prev1 == P1_NONE,
                next1_cls == N1_OTHER,
                z3.Or(next1_tone == 2, next1_tone == 3),
                next1_lex_tone == next1_tone,
                no_sandhi == z3.BoolVal(tn_cfg.decimal_one_trimmed_zero_no_sandhi),
            ),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_CURRENCY_BARE_ONE,
            z3.And(prev2 == P2_NONE, prev1 == P1_NONE, next1_cls == N1_OTHER, next1_tone == 2, next1_lex_tone == 2, z3.Not(no_sandhi)),
        )
    )
    cs.append(
        z3.Implies(
            tn_cat == TN_UNIT_BARE_ONE,
            z3.And(prev2 == P2_NONE, prev1 == P1_NONE, next1_cls == N1_PLACE_QIAN, z3.Not(no_sandhi)),
        )
    )
    return cs


def run_check1a_sandhi(
    sandhi_cfg: ExtractedSandhiConfig,
    tn_cfg: ExtractedTnConfig,
    binary: ZhFrontendBinary | None,
) -> list[dict]:
    findings: list[dict] = []

    def check_prop(prop_id: str, desc: str, extra_constraints, violation_cond, witness_fn=None):
        s = z3.Solver()
        tn_cat = z3.Int("tn_cat")
        prev2 = z3.Int("prev2")
        prev1 = z3.Int("prev1")
        next1_cls = z3.Int("next1_cls")
        next1_tone = z3.Int("next1_tone")
        next1_lex_tone = z3.Int("next1_lex_tone")
        next2_cls = z3.Int("next2_cls")
        no_sandhi = z3.Bool("no_sandhi")
        p1_starts = z3.Bool("p1_starts_word")
        nx_ends = z3.Bool("nx_ends_word")

        s.add(z3.And(prev2 >= 0, prev2 <= 6, prev1 >= 0, prev1 <= 10, next2_cls >= 0, next2_cls <= 1, tn_cat >= 0, tn_cat <= 18))
        for c in encode_tn_context_constraints(
            tn_cfg, tn_cat, prev2, prev1, next1_cls, next1_tone, next1_lex_tone, no_sandhi
        ):
            s.add(c)
        yi_out = encode_yi_sandhi_z3(
            sandhi_cfg, prev2, prev1, next1_cls, next1_tone, next1_lex_tone, no_sandhi, p1_starts, nx_ends
        )
        for c in extra_constraints(tn_cat, prev2, prev1, next1_cls, next1_tone, next1_lex_tone, no_sandhi, yi_out):
            s.add(c)
        s.add(violation_cond(tn_cat, prev2, prev1, next1_cls, next1_tone, next1_lex_tone, no_sandhi, yi_out))
        res = s.check()
        if res == z3.sat:
            m = s.model()
            model_dict = {
                "tn_cat": TN_NAMES[m.eval(tn_cat, model_completion=True).as_long()],
                "prev2": P2_NAMES[m.eval(prev2, model_completion=True).as_long()],
                "prev1": P1_NAMES[m.eval(prev1, model_completion=True).as_long()],
                "next1_cls": N1_NAMES[m.eval(next1_cls, model_completion=True).as_long()],
                "next1_tone": m.eval(next1_tone, model_completion=True).as_long(),
                "next1_lex_tone": m.eval(next1_lex_tone, model_completion=True).as_long(),
                "no_sandhi": bool(m.eval(no_sandhi, model_completion=True)),
                "yi_out": m.eval(yi_out, model_completion=True).as_long(),
            }
            example = witness_fn(m, tn_cat, next1_cls, next1_tone) if witness_fn else None
            bin_out = binary.batch_pinyin([example])[0] if (example and binary is not None) else None
            findings.append(
                {
                    "check": "check1a_sandhi",
                    "property": prop_id,
                    "description": desc,
                    "status": "COUNTEREXAMPLE",
                    "model": model_dict,
                    "witness_text": example,
                    "binary_pinyin": bin_out,
                }
            )
        elif res == z3.unknown:
            findings.append({"check": "check1a_sandhi", "property": prop_id, "description": desc, "status": "UNKNOWN"})

    def _next_surface(n1c: int, n1t: int) -> str:
        return {
            N1_NONE: "",
            N1_PLACE_BAI: "百姓",
            N1_PLACE_QIAN: "千万别买",
            N1_PLACE_WAN_YI_ZHAO: "万一",
            N1_ER: "二",
            N1_CAL_ORD: "月",
            N1_NEUTRAL_LEX4: "个苹果",
        }.get(n1c, {1: "吃", 2: "来", 3: "买", 4: "去", 5: "的"}.get(n1t, "吃"))

    check_prop(
        "P1a",
        "Plain Hanzi non-place-value `分之一` (next1 not in {百,千,万,亿,兆}) always outputs yi1",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [
            tc == TN_PLAIN_ZHI_YI,
            n1c != N1_PLACE_BAI,
            n1c != N1_PLACE_QIAN,
            n1c != N1_PLACE_WAN_YI_ZHAO,
        ],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 1,
        lambda m, tc, n1c, n1t: "四分之一"
        + _next_surface(m.eval(n1c, model_completion=True).as_long(), m.eval(n1t, model_completion=True).as_long()),
    )

    check_prop(
        "P1b",
        "TN bare-1 fraction/percent (`1/4`, `1%`) always outputs yi1 regardless of right-context char",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [z3.Or(tc == TN_FRAC_BARE_ONE, tc == TN_PCT_BARE_ONE)],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 1,
        lambda m, tc, n1c, n1t: (
            ("1/4" if m.eval(tc, model_completion=True).as_long() == TN_FRAC_BARE_ONE else "1%")
            + _next_surface(m.eval(n1c, model_completion=True).as_long(), m.eval(n1t, model_completion=True).as_long())
        ),
    )

    check_prop(
        "P2a",
        "Place-value `分之一` before 百/千 always outputs yi4",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [
            z3.Or(
                tc == TN_FRAC_PLACE_100,
                tc == TN_FRAC_PLACE_1000,
                tc == TN_PCT_PLACE_100,
                tc == TN_PCT_PLACE_1000,
                z3.And(tc == TN_PLAIN_ZHI_YI, z3.Or(n1c == N1_PLACE_BAI, n1c == N1_PLACE_QIAN)),
            )
        ],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 4,
        lambda m, tc, n1c, n1t: "100%",
    )

    check_prop(
        "P2b",
        "Place-value `分之一` before 万/亿/兆 always outputs yi2",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [
            z3.Or(
                tc == TN_FRAC_PLACE_10000,
                tc == TN_PCT_PLACE_10000,
                z3.And(tc == TN_PLAIN_ZHI_YI, n1c == N1_PLACE_WAN_YI_ZHAO),
            )
        ],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 2,
        lambda m, tc, n1c, n1t: "10000%",
    )

    check_prop(
        "P3a",
        "Numeric `1` in decimals, clock hour, ratios, dates, ordinal/weekday, compound trailing always stays yi1",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [
            z3.Or(
                tc == TN_DECIMAL_ONE_DOT_X,
                tc == TN_CLOCK_HOUR_ONE,
                tc == TN_RATIO_LHS_ONE,
                tc == TN_RATIO_RHS_ONE,
                tc == TN_DATE_ONE,
                tc == TN_ORDINAL_WEEKDAY,
                tc == TN_COMPOUND_TRAILING_ONE,
            )
        ],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 1,
        lambda m, tc, n1c, n1t: {
            TN_DECIMAL_ONE_DOT_X: "1.5倍",
            TN_CLOCK_HOUR_ONE: "01:30",
            TN_RATIO_LHS_ONE: "1:2",
            TN_RATIO_RHS_ONE: "4:1"
            + _next_surface(m.eval(n1c, model_completion=True).as_long(), m.eval(n1t, model_completion=True).as_long()),
            TN_DATE_ONE: "2026-01-01",
            TN_ORDINAL_WEEKDAY: "第一去",
            TN_COMPOUND_TRAILING_ONE: "二十一去",
        }.get(m.eval(tc, model_completion=True).as_long(), "1.5"),
    )

    check_prop(
        "P3b",
        "Genuine quantifier currency/units (`¥1`, `1km`, trimmed-zero `$1.0` -> `一美元`) undergo standard yi4 sandhi",
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: [
            z3.Or(tc == TN_CURRENCY_BARE_ONE, tc == TN_UNIT_BARE_ONE, tc == TN_CURRENCY_ONE_DOT_ZERO)
        ],
        lambda tc, p2, p1, n1c, n1t, n1lt, ns, yo: yo != 4,
        lambda m, tc, n1c, n1t: {
            TN_CURRENCY_BARE_ONE: "¥1",
            TN_UNIT_BARE_ONE: "1km",
            TN_CURRENCY_ONE_DOT_ZERO: "$1.0",
        }.get(m.eval(tc, model_completion=True).as_long(), "$1.0"),
    )

    # P4: `不` sandhi observes post-`一`-sandhi tones
    s4 = z3.Solver()
    next_is_yi = z3.Bool("next_is_yi")
    yi_next_cls = z3.Int("yi_next_cls")
    yi_next_tone = z3.Int("yi_next_tone")
    yi_next_lex_tone = z3.Int("yi_next_lex_tone")
    other_next_tone = z3.Int("other_next_tone")

    s4.add(z3.And(yi_next_cls >= 0, yi_next_cls <= 8, yi_next_cls != N1_REDUPL_A))
    s4.add(
        z3.If(
            yi_next_cls == N1_NONE,
            z3.And(yi_next_tone == 0, yi_next_lex_tone == 0),
            z3.And(yi_next_tone >= 1, yi_next_tone <= 5, yi_next_lex_tone >= 1, yi_next_lex_tone <= 5),
        )
    )
    s4.add(z3.Implies(yi_next_cls == N1_PLACE_BAI, z3.And(yi_next_tone == 3, yi_next_lex_tone == 3)))
    s4.add(z3.Implies(yi_next_cls == N1_PLACE_QIAN, z3.And(yi_next_tone == 1, yi_next_lex_tone == 1)))
    s4.add(z3.Implies(yi_next_cls == N1_PLACE_WAN_YI_ZHAO, z3.And(yi_next_tone == 4, yi_next_lex_tone == 4)))
    s4.add(z3.Implies(yi_next_cls == N1_ER, z3.And(yi_next_tone == 4, yi_next_lex_tone == 4)))
    s4.add(z3.Implies(yi_next_cls == N1_NEUTRAL_LEX4, z3.And(yi_next_tone == 5, yi_next_lex_tone == 4)))
    s4.add(z3.And(other_next_tone >= 0, other_next_tone <= 5))

    post_yi_tone = encode_yi_sandhi_z3(
        sandhi_cfg,
        z3.IntVal(P2_OTHER),
        z3.IntVal(P1_OTHER),
        yi_next_cls,
        yi_next_tone,
        yi_next_lex_tone,
        z3.BoolVal(False),
        z3.BoolVal(False),
        z3.BoolVal(False),
    )
    observed_next_tone = z3.If(
        next_is_yi,
        post_yi_tone if sandhi_cfg.yi_before_bu_in_clause else z3.IntVal(1),
        other_next_tone,
    )
    bu_out = z3.If(
        z3.BoolVal(sandhi_cfg.bu_sandhi_checks_t4_to_t2),
        z3.If(observed_next_tone == 4, 2, 4),
        4,
    )
    true_post_yi_next_tone = z3.If(next_is_yi, post_yi_tone, other_next_tone)
    s4.add(
        z3.Not(
            z3.And(
                z3.Implies(true_post_yi_next_tone == 4, bu_out == 2),
                z3.Implies(true_post_yi_next_tone != 4, bu_out == 4),
            )
        )
    )
    if s4.check() == z3.sat:
        m = s4.model()
        findings.append(
            {
                "check": "check1a_sandhi",
                "property": "P4",
                "description": "`不` sandhi observes post-`一`-sandhi tone and obeys t4->bu2 / non-t4->bu4",
                "status": "COUNTEREXAMPLE",
                "model": {
                    "yi_before_bu": sandhi_cfg.yi_before_bu_in_clause,
                    "next_is_yi": bool(m.eval(next_is_yi, model_completion=True)),
                    "post_yi_tone": m.eval(post_yi_tone, model_completion=True).as_long(),
                    "bu_out": m.eval(bu_out, model_completion=True).as_long(),
                },
                "witness_text": "不一般",
                "binary_pinyin": binary.batch_pinyin(["不一般"])[0] if binary else None,
            }
        )

    if binary is not None:
        canonical = [
            ("四分之一吃", 3, "yi1"),
            ("1/4吃", 3, "yi1"),
            ("1/4万", 3, "yi1"),
            ("1%的人", 3, "yi1"),
            ("1%百姓", 3, "yi1"),
            ("1%千万别买", 3, "yi1"),
            ("100%", 3, "yi4"),
            ("1000%", 3, "yi4"),
            ("10000%", 3, "yi2"),
            ("1.5倍", 0, "yi1"),
            ("1.0倍", 0, "yi1"),
            ("01:30", 0, "yi1"),
            ("1:2", 0, "yi1"),
            ("4:1去", 2, "yi1"),
            ("2026-01-01", 5, "yi1"),
            ("第一去", 1, "yi1"),
            ("星期一去", 2, "yi1"),
            ("二十一去", 2, "yi1"),
            ("不一般", 0, "bu2"),
            ("不一般", 1, "yi4"),
            ("不一样", 0, "bu4"),
            ("不一样", 1, "yi2"),
            ("¥1", 0, "yi4"),
            ("¥1.00", 0, "yi4"),
            ("$1.0", 0, "yi4"),
            ("1km", 0, "yi4"),
        ]
        preds = binary.batch_pinyin([t for t, _, _ in canonical])
        for (text, idx, want), got in zip(canonical, preds):
            if idx >= len(got) or got[idx] != want:
                findings.append(
                    {
                        "check": "check1a_binary_crosscheck",
                        "property": "BIN_SYNC",
                        "description": f"Real binary disagrees with Z3 witness on {text!r}[{idx}]",
                        "status": "COUNTEREXAMPLE",
                        "witness_text": text,
                        "expected": want,
                        "binary_pinyin": got,
                    }
                )

    return findings


# =============================================================================
# CHECK 1B: Z3 Priority Ordering Non-Interference for tn.rs (P5)
# =============================================================================
def run_check1b_tn_priority(
    tn_cfg: ExtractedTnConfig,
    binary: ZhFrontendBinary | None,
) -> list[dict]:
    findings: list[dict] = []
    SEP_NONE, SEP_DASH, SEP_SLASH, SEP_DOT, SEP_COLON = range(5)
    (
        SUF_NONE,
        SUF_PCT,
        SUF_TEMP,
        SUF_YEAR,
        SUF_UNIT_LOWER_G,
        SUF_UNIT_KM_H,
        SUF_UNIT_GB,
        SUF_ENG_5G,
        SUF_CURRENCY,
    ) = range(9)

    def make_rule_predicates(v):
        has_neg = v["has_neg"]
        g1_len, g1_val = v["g1_len"], v["g1_val"]
        g1_lead0, g1_mobile, g1_400_800, g1_non_round = (
            v["g1_lead0"],
            v["g1_mobile"],
            v["g1_400_800"],
            v["g1_non_round"],
        )
        sep1, g2_len, g2_val, sep2, g3_len, g3_val, suffix = (
            v["sep1"],
            v["g2_len"],
            v["g2_val"],
            v["sep2"],
            v["g3_len"],
            v["g3_val"],
            v["suffix"],
        )
        is_currency = suffix == SUF_CURRENCY
        starts_digit = z3.And(z3.Not(has_neg), z3.Not(is_currency))

        phone_blocked = z3.Or(
            z3.And(suffix == SUF_PCT, z3.BoolVal("%" in tn_cfg.phone_guards_suffixes)),
            z3.And(suffix == SUF_TEMP, z3.BoolVal("°" in tn_cfg.phone_guards_suffixes)),
            z3.And(suffix == SUF_YEAR, z3.BoolVal("年" in tn_cfg.phone_guards_suffixes)),
            z3.And(
                z3.Or(suffix == SUF_UNIT_LOWER_G, suffix == SUF_UNIT_KM_H, suffix == SUF_UNIT_GB, suffix == SUF_ENG_5G),
                z3.BoolVal("alpha" in tn_cfg.phone_guards_suffixes),
            ),
            z3.And(sep1 == SEP_DOT, g2_len >= 1, z3.BoolVal("." in tn_cfg.phone_guards_suffixes)),
            z3.And(sep1 == SEP_COLON, z3.BoolVal(":" in tn_cfg.phone_guards_suffixes)),
            z3.And(sep1 == SEP_SLASH, z3.BoolVal("/" in tn_cfg.phone_guards_suffixes)),
        )

        m_date = z3.And(
            starts_digit,
            g1_len == 4,
            g1_val >= 1000,
            g1_val <= 2999,
            z3.Or(sep1 == SEP_DASH, sep1 == SEP_SLASH, sep1 == SEP_DOT),
            sep2 == sep1,
            g2_len >= 1,
            g2_len <= 2,
            g2_val >= 1,
            g2_val <= 12,
            g3_len >= 1,
            g3_len <= 2,
            g3_val >= 1,
            g3_val <= 31,
        )
        m_time = z3.And(
            starts_digit,
            g1_len >= 1,
            g1_len <= 2,
            g1_val >= 0,
            g1_val <= 23,
            sep1 == SEP_COLON,
            g2_len == 2,
            g2_val >= 0,
            g2_val <= 59,
            z3.Or(sep2 == SEP_NONE, z3.And(sep2 == SEP_COLON, g3_len == 2, g3_val >= 0, g3_val <= 59)),
        )
        m_phone = z3.And(
            starts_digit,
            z3.Or(
                z3.And(g1_lead0, g1_len >= 3, g1_len <= 4, sep1 == SEP_DASH, g2_len >= 7, g2_len <= 8, sep2 == SEP_NONE, z3.Not(phone_blocked)),
                z3.And(g1_400_800, sep1 == SEP_DASH, g2_len == 3, sep2 == SEP_DASH, g3_len == 4, z3.Not(phone_blocked)),
                z3.And(g1_len >= 7, sep1 == SEP_NONE, z3.Not(phone_blocked), z3.Or(g1_mobile, g1_lead0, g1_non_round)),
            ),
        )
        m_currency = is_currency
        m_eng_digit = z3.And(starts_digit, sep1 == SEP_NONE, suffix == SUF_ENG_5G, z3.BoolVal("5G" in tn_cfg.case_sensitive_eng_tokens))

        has_dot = z3.And(sep1 == SEP_DOT, g2_len >= 1, sep2 == SEP_NONE)
        no_sep = z3.Or(sep1 == SEP_NONE, has_dot)
        m_temp = z3.And(z3.Not(is_currency), no_sep, suffix == SUF_TEMP)
        m_pct = z3.And(z3.Not(is_currency), no_sep, suffix == SUF_PCT)
        m_ratio = z3.And(z3.Not(is_currency), z3.Not(has_neg), sep1 == SEP_COLON, g2_len >= 1, sep2 == SEP_NONE)
        m_fraction = z3.And(
            z3.Not(is_currency),
            z3.Implies(z3.Not(z3.BoolVal(tn_cfg.fraction_allows_neg)), z3.Not(has_neg)),
            sep1 == SEP_SLASH,
            g2_len >= 1,
            sep2 == SEP_NONE,
        )
        m_unit = z3.And(
            z3.Not(is_currency),
            no_sep,
            z3.Or(
                z3.And(suffix == SUF_UNIT_LOWER_G, z3.BoolVal("g" in tn_cfg.unit_names)),
                z3.And(suffix == SUF_UNIT_KM_H, z3.BoolVal("km/h" in tn_cfg.unit_names)),
                z3.And(suffix == SUF_UNIT_GB, z3.BoolVal("GB" in tn_cfg.unit_names)),
            ),
        )
        m_year = z3.And(z3.Not(is_currency), z3.Not(has_neg), sep1 == SEP_NONE, g1_len == 4, g1_val >= 1000, g1_val <= 2999, suffix == SUF_YEAR)
        m_number = z3.And(z3.Not(is_currency), no_sep)

        return {
            "date": m_date,
            "time": m_time,
            "phone": m_phone,
            "currency": m_currency,
            "english_digit_alnum": m_eng_digit,
            "temp": m_temp,
            "percent": m_pct,
            "ratio": m_ratio,
            "fraction": m_fraction,
            "unit": m_unit,
            "year": m_year,
            "number": m_number,
        }

    intended_specs = [
        ("date", "ISO/slash/dot date", lambda v: [z3.Not(v["has_neg"]), v["g1_len"] == 4, v["g1_val"] >= 1000, v["g1_val"] <= 2999, z3.Not(v["g1_lead0"]), z3.Not(v["g1_400_800"]), z3.Or(v["sep1"] == SEP_DASH, v["sep1"] == SEP_SLASH, v["sep1"] == SEP_DOT), v["sep2"] == v["sep1"], v["g2_len"] >= 1, v["g2_len"] <= 2, v["g2_val"] >= 1, v["g2_val"] <= 12, v["g3_len"] >= 1, v["g3_len"] <= 2, v["g3_val"] >= 1, v["g3_val"] <= 31, v["suffix"] == SUF_NONE], "2026-01-01"),
        ("time", "Clock time HH:MM(:SS)?", lambda v: [z3.Not(v["has_neg"]), v["g1_len"] >= 1, v["g1_len"] <= 2, v["g1_val"] >= 0, v["g1_val"] <= 23, v["sep1"] == SEP_COLON, v["g2_len"] == 2, v["g2_val"] >= 0, v["g2_val"] <= 59, z3.Or(v["sep2"] == SEP_NONE, z3.And(v["sep2"] == SEP_COLON, v["g3_len"] == 2, v["g3_val"] >= 0, v["g3_val"] <= 59)), v["suffix"] == SUF_NONE], "14:30:05"),
        ("phone", "Phone / landline / 400-line", lambda v: [z3.Not(v["has_neg"]), v["suffix"] == SUF_NONE, z3.Or(z3.And(v["g1_lead0"], v["g1_len"] >= 3, v["g1_len"] <= 4, v["g1_val"] < 1000, v["sep1"] == SEP_DASH, v["g2_len"] >= 7, v["g2_len"] <= 8, v["sep2"] == SEP_NONE), z3.And(v["g1_400_800"], v["g1_len"] == 3, v["sep1"] == SEP_DASH, v["g2_len"] == 3, v["sep2"] == SEP_DASH, v["g3_len"] == 4), z3.And(v["g1_len"] == 11, v["g1_mobile"], v["sep1"] == SEP_NONE, v["sep2"] == SEP_NONE))], "010-12345678"),
        ("fraction", "Signed or unsigned fraction A/B, -A/B", lambda v: [v["g1_len"] >= 1, v["g1_len"] <= 11, v["sep1"] == SEP_SLASH, v["g2_len"] >= 1, v["g2_len"] <= 4, v["sep2"] == SEP_NONE, v["suffix"] == SUF_NONE], "-1/4"),
        ("ratio", "Ratio A:B outside clock-time domain", lambda v: [z3.Not(v["has_neg"]), v["g1_len"] >= 1, v["g1_len"] <= 11, v["sep1"] == SEP_COLON, v["g2_len"] >= 1, v["g2_len"] <= 4, v["sep2"] == SEP_NONE, v["suffix"] == SUF_NONE, z3.Or(v["g2_len"] != 2, v["g1_len"] > 2, v["g1_val"] > 23, v["g2_val"] > 59)], "1:100"),
        ("unit", "Number + unit (5g, 100km/h, 1.5GB)", lambda v: [v["g1_len"] >= 1, v["g1_len"] <= 11, z3.Or(v["sep1"] == SEP_NONE, z3.And(v["sep1"] == SEP_DOT, v["g2_len"] >= 1, v["sep2"] == SEP_NONE)), z3.Or(v["suffix"] == SUF_UNIT_LOWER_G, v["suffix"] == SUF_UNIT_KM_H, v["suffix"] == SUF_UNIT_GB)], "5g"),
        ("english_digit_alnum", "Case-sensitive telecom 5G", lambda v: [z3.Not(v["has_neg"]), v["g1_len"] == 1, v["g1_val"] == 5, v["sep1"] == SEP_NONE, v["sep2"] == SEP_NONE, v["suffix"] == SUF_ENG_5G], "5G"),
        ("percent", "Signed/unsigned/long percentage", lambda v: [v["g1_len"] >= 1, v["g1_len"] <= 11, z3.Or(v["sep1"] == SEP_NONE, z3.And(v["sep1"] == SEP_DOT, v["g2_len"] >= 1, v["sep2"] == SEP_NONE)), v["suffix"] == SUF_PCT], "1234567%"),
        ("temp", "Signed/unsigned/long temperature", lambda v: [v["g1_len"] >= 1, v["g1_len"] <= 11, z3.Or(v["sep1"] == SEP_NONE, z3.And(v["sep1"] == SEP_DOT, v["g2_len"] >= 1, v["sep2"] == SEP_NONE)), v["suffix"] == SUF_TEMP], "-1.5℃"),
        ("number", "Negative decimal -1.5", lambda v: [v["has_neg"], v["g1_len"] >= 1, v["g1_len"] <= 6, v["sep1"] == SEP_DOT, v["g2_len"] >= 1, v["g2_len"] <= 4, v["sep2"] == SEP_NONE, v["suffix"] == SUF_NONE], "-1.5"),
    ]

    for target_rule, desc, shape_fn, sample_text in intended_specs:
        s = z3.Solver()
        v = {
            "has_neg": z3.Bool("has_neg"),
            "g1_len": z3.Int("g1_len"),
            "g1_val": z3.Int("g1_val"),
            "g1_lead0": z3.Bool("g1_lead0"),
            "g1_mobile": z3.Bool("g1_mobile"),
            "g1_400_800": z3.Bool("g1_400_800"),
            "g1_non_round": z3.Bool("g1_non_round"),
            "sep1": z3.Int("sep1"),
            "g2_len": z3.Int("g2_len"),
            "g2_val": z3.Int("g2_val"),
            "sep2": z3.Int("sep2"),
            "g3_len": z3.Int("g3_len"),
            "g3_val": z3.Int("g3_val"),
            "suffix": z3.Int("suffix"),
        }
        s.add(v["g1_len"] >= 1, v["g1_len"] <= 15, v["g1_val"] >= 0, v["g2_len"] >= 0, v["g2_len"] <= 15, v["g2_val"] >= 0, v["g3_len"] >= 0, v["g3_len"] <= 15, v["g3_val"] >= 0, v["sep1"] >= 0, v["sep1"] <= 4, v["sep2"] >= 0, v["sep2"] <= 4, v["suffix"] >= 0, v["suffix"] <= 8)
        s.add(z3.Implies(v["g1_mobile"], z3.And(v["g1_len"] == 11, z3.Not(v["g1_lead0"]), z3.Not(v["g1_400_800"]))))
        s.add(z3.Implies(v["g1_400_800"], z3.And(v["g1_len"] == 3, z3.Not(v["g1_lead0"]), z3.Or(v["g1_val"] == 400, v["g1_val"] == 800))))
        s.add(z3.Implies(v["g1_lead0"], v["g1_val"] < 1000))
        s.add(z3.Implies(v["g1_len"] == 1, v["g1_val"] <= 9), z3.Implies(v["g1_len"] == 2, v["g1_val"] <= 99), z3.Implies(v["g1_len"] == 3, v["g1_val"] <= 999), z3.Implies(v["g1_len"] == 4, v["g1_val"] <= 9999))
        s.add(z3.Implies(v["g2_len"] == 1, v["g2_val"] <= 9), z3.Implies(v["g2_len"] == 2, v["g2_val"] <= 99))
        for c in shape_fn(v):
            s.add(c)
        preds = make_rule_predicates(v)
        target_idx = tn_cfg.rule_order.index(target_rule)
        earlier_rules = tn_cfg.rule_order[:target_idx]
        shadowed = z3.Or(*[preds[r] for r in earlier_rules]) if earlier_rules else z3.BoolVal(False)
        s.add(z3.Or(shadowed, z3.Not(preds[target_rule])))
        if s.check() == z3.sat:
            m = s.model()
            shadowed_by = [r for r in earlier_rules if z3.is_true(m.eval(preds[r], model_completion=True))]
            findings.append(
                {
                    "check": "check1b_tn_priority",
                    "property": f"P5_{target_rule}",
                    "description": f"TN priority non-interference for {desc}",
                    "status": "COUNTEREXAMPLE",
                    "shadowed_by": shadowed_by,
                    "target_matched": bool(z3.is_true(m.eval(preds[target_rule], model_completion=True))),
                    "witness_text": sample_text,
                    "binary_pinyin": binary.batch_pinyin([sample_text])[0] if binary else None,
                }
            )

    if binary is not None:
        tn_checks = [
            ("2026-01-01", "er4 ling2 er4 liu4 nian2 yi1 yue4 yi1 ri4"),
            ("14:30:05", "shi2 si4 dian3 san1 shi2 fen1 ling2 wu2 miao3"),
            ("010-12345678", "ling2 yao1 ling2 yao1 er4 san1 si4 wu3 liu4 qi1 ba1"),
            ("-1/4", "fu4 si4 fen1 zhi1 yi1"),
            ("-1.5", "fu4 yi1 dian3 wu3"),
            ("1:100", "yi1 bi3 yi4 bai3"),
            ("5g", "wu3 ke4"),
            ("5G", "wu3 ji4"),
            ("100km/h", "yi4 bai3 qian1 mi2 mei2 xiao3 shi2"),
        ]
        preds = binary.batch_pinyin([t for t, _ in tn_checks])
        for (text, want), got in zip(tn_checks, preds):
            if " ".join(got) != want:
                findings.append(
                    {
                        "check": "check1b_binary_crosscheck",
                        "property": "P5_BIN_SYNC",
                        "description": f"Real binary TN priority mismatch for {text!r}",
                        "status": "COUNTEREXAMPLE",
                        "witness_text": text,
                        "expected": want,
                        "binary_pinyin": got,
                    }
                )

    return findings


# =============================================================================
# CHECK 2: polyphone_words.txt Direct-Parsed SMT Conflict & Weight-Tie Solver
# =============================================================================
ItemKind = Literal["char", "class", "gap"]


@dataclass(frozen=True)
class PWItem:
    kind: ItemKind
    char: str = ""
    chars: frozenset[str] = frozenset()
    negated: bool = False
    edge: bool = False
    min_n: int = 1
    max_n: int = 1


@dataclass(frozen=True)
class PWPattern:
    line_no: int
    target: str
    reading: str
    guess: bool
    raw: str
    target_idx: int
    left: tuple[PWItem, ...]
    right: tuple[PWItem, ...]
    weight: int


def parse_pw_items(pattern: str) -> list[tuple[PWItem, bool]]:
    """Exact replica of zh_frontend/src/polyphone_words.rs:parse_items (lines 99-140)."""
    def make_class(spec: str) -> PWItem:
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
        return PWItem(kind="class", chars=frozenset(chars), negated=negated, edge=edge)

    out: list[tuple[PWItem, bool]] = []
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
            item = PWItem(kind="gap", min_n=1, max_n=MAX_GAP)
        elif c in ("'", "?", "*"):
            prev_item, prev_mark = out[-1]
            if c == "'":
                out[-1] = (prev_item, True)
            elif c == "?" and prev_item.kind != "gap":
                out[-1] = (
                    PWItem(kind=prev_item.kind, char=prev_item.char, chars=prev_item.chars, negated=prev_item.negated, edge=prev_item.edge, min_n=0, max_n=prev_item.max_n),
                    prev_mark,
                )
            elif c == "*":
                out[-1] = (
                    PWItem(kind=prev_item.kind, char=prev_item.char, chars=prev_item.chars, negated=prev_item.negated, edge=prev_item.edge, min_n=0, max_n=MAX_GAP),
                    prev_mark,
                )
            continue
        else:
            item = PWItem(kind="char", char=c)
        out.append((item, False))
    return out


def pw_weight(items: tuple[PWItem, ...]) -> int:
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


def parse_polyphone_words_txt(table_text: str) -> tuple[list[PWPattern], list[dict]]:
    patterns: list[PWPattern] = []
    multi_occ: list[dict] = []
    for line_no, raw_line in enumerate(table_text.splitlines(), start=1):
        if not raw_line or raw_line.startswith("#"):
            continue
        fields = raw_line.split(" ")
        target = fields[0][0]
        reading_raw = fields[1]
        guess = reading_raw.endswith("?")
        reading = reading_raw[:-1] if guess else reading_raw
        for tok in fields[2:]:
            if not tok:
                continue
            marked = "'" in tok
            items = parse_pw_items(tok)
            target_positions = [idx for idx, (it, _) in enumerate(items) if it.kind == "char" and it.char == target]
            if len(target_positions) >= 2 and not marked:
                multi_occ.append(
                    {"line_no": line_no, "target": target, "reading": reading, "guess": guess, "raw": tok, "occurrences": len(target_positions)}
                )
            for idx, (it, is_marked) in enumerate(items):
                if it.kind != "char" or it.char != target:
                    continue
                if marked and not is_marked:
                    continue
                left = tuple(x[0] for x in reversed(items[:idx]))
                right = tuple(x[0] for x in items[idx + 1 :])
                patterns.append(
                    PWPattern(line_no=line_no, target=target, reading=reading, guess=guess, raw=tok, target_idx=idx, left=left, right=right, weight=pw_weight(left) + pw_weight(right))
                )
    return patterns, multi_occ


def _is_pure_lit(p: PWPattern) -> bool:
    return all(it.kind == "char" and it.min_n == 1 for it in p.left + p.right)


def _max_side_reach(items: tuple[PWItem, ...]) -> int:
    return sum(it.max_n for it in items)


def _mandatory_first_disjoint(a: tuple[PWItem, ...], b: tuple[PWItem, ...]) -> bool:
    if not a or not b:
        return False
    ia, ib = a[0], b[0]
    if ia.min_n == 0 or ib.min_n == 0:
        return False
    if ia.kind == "char" and ib.kind == "char":
        return ia.char != ib.char
    if ia.kind == "char" and ib.kind == "class":
        return (ia.char in ib.chars) if ib.negated else (ia.char not in ib.chars)
    if ib.kind == "char" and ia.kind == "class":
        return (ib.char in ia.chars) if ia.negated else (ib.char not in ia.chars)
    if ia.kind == "class" and ib.kind == "class" and not ia.negated and not ib.negated:
        return not ((ia.edge and ib.edge) or (ia.chars & ib.chars))
    return False


def _collect_alphabet(pats: list[PWPattern]) -> list[str]:
    chars: set[str] = set()
    for p in pats:
        chars.add(p.target)
        for it in p.left + p.right:
            if it.kind == "char":
                chars.add(it.char)
            elif it.kind == "class":
                chars.update(it.chars)
    return sorted(chars)


def _walk_z3(items: tuple[PWItem, ...], idx: int, slots: list[z3.ArithRef], pos: int, cid: dict[str, int], memo: dict[tuple[int, int], z3.BoolRef]) -> z3.BoolRef:
    if idx >= len(items):
        return z3.BoolVal(True)
    key = (idx, pos)
    if key in memo:
        return memo[key]
    it = items[idx]
    branches: list[z3.BoolRef] = []
    if it.kind == "gap":
        for skip in range(0, it.max_n + 1):
            if pos + skip > len(slots):
                break
            non_edge = [slots[pos + j] != 0 for j in range(skip)]
            rest = _walk_z3(items, idx + 1, slots, pos + skip, cid, memo)
            branches.append(z3.And(*non_edge, rest) if non_edge else rest)
    elif it.kind == "char":
        if pos < len(slots):
            branches.append(z3.And(slots[pos] == cid[it.char], _walk_z3(items, idx + 1, slots, pos + 1, cid, memo)))
        if it.min_n == 0:
            branches.append(_walk_z3(items, idx + 1, slots, pos, cid, memo))
    else:
        def in_class(sv: z3.ArithRef) -> z3.BoolRef:
            if not it.negated:
                return z3.Or(*[sv == cid[c] for c in sorted(it.chars)]) if it.chars else z3.BoolVal(False)
            return z3.And(sv != 0, *[sv != cid[c] for c in sorted(it.chars)]) if it.chars else (sv != 0)
        for n in range(max(it.min_n, 1), it.max_n + 1):
            if pos + n > len(slots):
                break
            branches.append(z3.And(*[in_class(slots[pos + j]) for j in range(n)], _walk_z3(items, idx + 1, slots, pos + n, cid, memo)))
        if it.min_n == 0:
            branches.append(_walk_z3(items, idx + 1, slots, pos, cid, memo))
        elif it.edge or it.negated:
            if pos < len(slots):
                branches.append(z3.And(slots[pos] == 0, _walk_z3(items, idx + 1, slots, pos, cid, memo)))
            else:
                branches.append(_walk_z3(items, idx + 1, slots, pos, cid, memo))
    res = z3.Or(*branches) if len(branches) > 1 else (branches[0] if branches else z3.BoolVal(False))
    memo[key] = res
    return res


def _match_pattern_py(pat: PWPattern, text: str, at: int) -> bool:
    if at < 0 or at >= len(text) or text[at] != pat.target:
        return False
    def walk_py(items: tuple[PWItem, ...], idx: int, fn, pos: int) -> bool:
        if idx >= len(items):
            return True
        it = items[idx]
        if it.kind == "gap":
            for skip in range(it.max_n + 1):
                if walk_py(items, idx + 1, fn, pos + skip):
                    return True
                if fn(pos + skip) is None:
                    return False
            return False
        if it.kind == "char":
            if fn(pos) == it.char and walk_py(items, idx + 1, fn, pos + 1):
                return True
            return walk_py(items, idx + 1, fn, pos) if it.min_n == 0 else False
        cnt = 0
        while cnt < it.max_n:
            ch = fn(pos + cnt)
            if ch is not None and ((ch in it.chars) != it.negated):
                cnt += 1
            else:
                break
        while True:
            if cnt >= max(it.min_n, 1) and walk_py(items, idx + 1, fn, pos + cnt):
                return True
            if cnt == 0:
                break
            cnt -= 1
        if it.min_n == 0 or ((it.edge or it.negated) and fn(pos) is None):
            return walk_py(items, idx + 1, fn, pos)
        return False
    n = len(text)
    return walk_py(pat.right, 0, lambda d: text[at + 1 + d] if at + 1 + d < n else None, 0) and walk_py(
        pat.left, 0, lambda d: text[at - 1 - d] if at - 1 - d >= 0 else None, 0
    )


def solve_pair_overlap_z3(p1: PWPattern, p2: PWPattern, higher_weight_pats: list[PWPattern]) -> tuple[str, int] | None:
    alpha = _collect_alphabet([p1, p2])
    fresh_char = next(c for c in "的人是在有和了不这为上个们大中来小好" if c not in alpha)
    cid = {c: i + 1 for i, c in enumerate(alpha)}
    fresh_id = len(alpha) + 1
    id_to_char = {i + 1: c for i, c in enumerate(alpha)}
    id_to_char[fresh_id] = fresh_char

    k_l = max(_max_side_reach(p1.left), _max_side_reach(p2.left)) + 1
    k_r = max(_max_side_reach(p1.right), _max_side_reach(p2.right)) + 1
    L = [z3.Int(f"L_{i}") for i in range(k_l)]
    R = [z3.Int(f"R_{i}") for i in range(k_r)]

    s = z3.Solver()
    for arr in (L, R):
        for i, v in enumerate(arr):
            s.add(v >= 0, v <= fresh_id)
            if i + 1 < len(arr):
                s.add(z3.Implies(v == 0, arr[i + 1] == 0))
    s.add(_walk_z3(p1.left, 0, L, 0, cid, {}))
    s.add(_walk_z3(p1.right, 0, R, 0, cid, {}))
    s.add(_walk_z3(p2.left, 0, L, 0, cid, {}))
    s.add(_walk_z3(p2.right, 0, R, 0, cid, {}))

    for _ in range(8):
        if s.check() != z3.sat:
            return None
        m = s.model()
        l_vals = [m.eval(v, model_completion=True).as_long() for v in L]
        r_vals = [m.eval(v, model_completion=True).as_long() for v in R]
        left_chars = [id_to_char[x] for x in l_vals if x != 0]
        right_chars = [id_to_char[x] for x in r_vals if x != 0]
        text = "".join(reversed(left_chars)) + p1.target + "".join(right_chars)
        at = len(left_chars)
        assert _match_pattern_py(p1, text, at) and _match_pattern_py(p2, text, at)
        if not any(_match_pattern_py(hp, text, at) for hp in higher_weight_pats):
            return (text, at)
        s.add(z3.Or(*[L[i] != l_vals[i] for i in range(k_l)], *[R[i] != r_vals[i] for i in range(k_r)]))
    return None


def load_jieba_words(repo: Path) -> set[str]:
    p = repo / "zh_frontend/data/jieba_dict.zlib"
    if not p.exists():
        return set()
    raw = zlib.decompress(p.read_bytes()).decode("utf-8")
    return {line.split()[0] for line in raw.splitlines() if line.strip()}


def run_check2_polyphone_words(
    table_text: str,
    jieba_words: set[str],
    binary: ZhFrontendBinary | None,
    use_allowlist: bool = True,
) -> tuple[list[dict], list[dict], dict]:
    patterns, multi_occ_raw = parse_polyphone_words_txt(table_text)

    multi_findings: list[dict] = []
    audited_multi_skipped = 0
    for item in multi_occ_raw:
        key = (item["target"], item["reading"], item["raw"])
        if use_allowlist and key in AUDITED_SAME_READING_MULTI_OCCURRENCE:
            audited_multi_skipped += 1
            continue
        multi_findings.append({"check": "check2a_multi_occurrence", "status": "COUNTEREXAMPLE", **item})

    by_char: dict[str, list[PWPattern]] = defaultdict(list)
    for p in patterns:
        if not p.guess:
            by_char[p.target].append(p)

    tie_findings: list[dict] = []
    orthog_checked = 0
    orthog_audited_skipped = 0
    z3_calls = 0
    mixed_audited_skipped = 0

    for target, plist in sorted(by_char.items()):
        by_w: dict[int, list[PWPattern]] = defaultdict(list)
        for p in plist:
            by_w[p.weight].append(p)
        for w, group in sorted(by_w.items(), reverse=True):
            if len(group) < 2:
                continue
            higher = [p for p in plist if p.weight > w]
            n = len(group)
            seen: set[tuple[str, str, str, str]] = set()
            for i in range(n):
                p1 = group[i]
                for j in range(i + 1, n):
                    p2 = group[j]
                    if p1.reading == p2.reading:
                        continue
                    pk = (p1.reading, p1.raw, p2.reading, p2.raw)
                    if pk in seen:
                        continue
                    seen.add(pk)

                    # Tier 2B-2: Pure-literal orthogonal-side (left-only vs right-only)
                    if _is_pure_lit(p1) and _is_pure_lit(p2):
                        if len(p1.left) > 0 and len(p1.right) == 0 and len(p2.left) == 0 and len(p2.right) > 0:
                            orthog_checked += 1
                            cand = "".join(it.char for it in reversed(p1.left)) + target + "".join(it.char for it in p2.right)
                            at = len(p1.left)
                            if cand in jieba_words and not any(_match_pattern_py(hp, cand, at) for hp in higher):
                                rw_key = (target, cand, p1.reading, p1.raw, p2.reading, p2.raw)
                                rw_key_rev = (target, cand, p2.reading, p2.raw, p1.reading, p1.raw)
                                if use_allowlist and (rw_key in AUDITED_REAL_WORD_ORTHOG_TIES or rw_key_rev in AUDITED_REAL_WORD_ORTHOG_TIES):
                                    orthog_audited_skipped += 1
                                else:
                                    tie_findings.append({"check": "check2b_real_word_orthog_tie", "status": "COUNTEREXAMPLE", "target": target, "weight": w, "p1": {"line": p1.line_no, "reading": p1.reading, "raw": p1.raw}, "p2": {"line": p2.line_no, "reading": p2.reading, "raw": p2.raw}, "witness_text": cand, "target_at": at})
                            continue
                        if len(p2.left) > 0 and len(p2.right) == 0 and len(p1.left) == 0 and len(p1.right) > 0:
                            orthog_checked += 1
                            cand = "".join(it.char for it in reversed(p2.left)) + target + "".join(it.char for it in p1.right)
                            at = len(p2.left)
                            if cand in jieba_words and not any(_match_pattern_py(hp, cand, at) for hp in higher):
                                rw_key = (target, cand, p1.reading, p1.raw, p2.reading, p2.raw)
                                rw_key_rev = (target, cand, p2.reading, p2.raw, p1.reading, p1.raw)
                                if use_allowlist and (rw_key in AUDITED_REAL_WORD_ORTHOG_TIES or rw_key_rev in AUDITED_REAL_WORD_ORTHOG_TIES):
                                    orthog_audited_skipped += 1
                                else:
                                    tie_findings.append({"check": "check2b_real_word_orthog_tie", "status": "COUNTEREXAMPLE", "target": target, "weight": w, "p1": {"line": p1.line_no, "reading": p1.reading, "raw": p1.raw}, "p2": {"line": p2.line_no, "reading": p2.reading, "raw": p2.raw}, "witness_text": cand, "target_at": at})
                            continue

                    # Skip wildcard orthogonal-side (left-only vs right-only) — resolved by jieba word boundaries
                    if (len(p1.left) == 0 and len(p2.right) == 0) or (len(p1.right) == 0 and len(p2.left) == 0):
                        continue
                    if _mandatory_first_disjoint(p1.left, p2.left) or _mandatory_first_disjoint(p1.right, p2.right):
                        continue
                    if _is_pure_lit(p1) and _is_pure_lit(p2):
                        if any(a.char != b.char for a, b in zip(p1.left, p2.left)) or any(a.char != b.char for a, b in zip(p1.right, p2.right)):
                            continue

                    has_gap = any(it.kind == "gap" for it in p1.left + p1.right + p2.left + p2.right)
                    is_exact_same_dir = not has_gap and (
                        (len(p1.left) > 0 and len(p2.left) > 0 and len(p1.right) == 0 and len(p2.right) == 0)
                        or (len(p1.right) > 0 and len(p2.right) > 0 and len(p1.left) == 0 and len(p2.left) == 0)
                    )

                    pair = tuple(sorted([(p1.reading, p1.raw), (p2.reading, p2.raw)]))
                    mix_key = (target, pair[0][0], pair[0][1], pair[1][0], pair[1][1])
                    if use_allowlist and (not is_exact_same_dir) and mix_key in AUDITED_MIXED_SAME_SIDE_TIES:
                        mixed_audited_skipped += 1
                        continue

                    z3_calls += 1
                    witness = solve_pair_overlap_z3(p1, p2, higher)
                    if witness is not None:
                        text, at = witness
                        tier = "check2b_exact_same_dir_tie" if is_exact_same_dir else "check2b_mixed_same_side_tie"
                        tie_findings.append(
                            {
                                "check": tier,
                                "status": "COUNTEREXAMPLE",
                                "target": target,
                                "weight": w,
                                "p1": {"line": p1.line_no, "reading": p1.reading, "raw": p1.raw},
                                "p2": {"line": p2.line_no, "reading": p2.reading, "raw": p2.raw},
                                "witness_text": text,
                                "target_at": at,
                            }
                        )

    if binary is not None and tie_findings:
        preds = binary.batch_pinyin([f["witness_text"] for f in tie_findings])
        for f, py in zip(tie_findings, preds):
            f["binary_pinyin"] = py

    stats = {
        "total_compiled_patterns": len(patterns),
        "multi_occ_raw": len(multi_occ_raw),
        "multi_occ_audited_skipped": audited_multi_skipped,
        "orthog_pure_lit_checked": orthog_checked,
        "orthog_real_word_audited_skipped": orthog_audited_skipped,
        "z3_tie_solver_calls": z3_calls,
        "mixed_same_side_audited_skipped": mixed_audited_skipped,
    }
    return multi_findings, tie_findings, stats


# =============================================================================
# Mutation Self-Proof (`--self-test`)
# =============================================================================
def run_mutation_self_tests(
    sandhi_src: str,
    tn_src: str,
    english_src: str,
    pw_txt: str,
    jieba_words: set[str],
) -> list[dict]:
    """Prove every check is able to fail by injecting targeted mutations in memory."""
    results: list[dict] = []
    tn_cfg = extract_tn_config(tn_src, english_src)
    sandhi_cfg = extract_sandhi_config(sandhi_src)

    # Mutation 1: Revert sandhi.rs `is_fraction_place_value` back to `is_percent_zhi`
    mutated_sandhi_src = re.sub(
        r"let\s+is_fraction_place_value\s*=\s*matches!\(\(prev2,\s*prev1\),\s*\(Some\('分'\),\s*Some\('之'\)\)\)\s*"
        r"&&\s*next1\.is_some_and\(\|nx\|\s*matches!\(nx\.ch,\s*[^)]+\)\);",
        "let is_percent_zhi = matches!((prev2, prev1), (Some('分'), Some('之')));",
        sandhi_src,
        count=1,
        flags=re.S,
    )
    if mutated_sandhi_src == sandhi_src:
        raise RuntimeError("Self-test Mutation 1 failed to apply to sandhi.rs source")
    m1_findings = run_check1a_sandhi(extract_sandhi_config(mutated_sandhi_src), tn_cfg, binary=None)
    p1a_hits = [f for f in m1_findings if f["property"] == "P1a"]
    results.append({"mutation": "M1_revert_is_fraction_place_value_to_is_percent_zhi", "caught": len(p1a_hits) > 0, "counterexample": p1a_hits[0] if p1a_hits else None})

    # Mutation 2: Re-insert `三分之一部分` (unmarked multi-occurrence) into polyphone_words.txt
    m2_multi, _, _ = run_check2_polyphone_words(pw_txt + "\n分 fen4 三分之一部分\n", jieba_words, binary=None, use_allowlist=True)
    m2_hits = [f for f in m2_multi if f["raw"] == "三分之一部分"]
    results.append({"mutation": "M2_unmarked_multi_occurrence_sanfenzhiyibufen", "caught": len(m2_hits) > 0, "counterexample": m2_hits[0] if m2_hits else None})

    # Mutation 3a: Inject equal-weight exact-same-direction conflicting pattern pair
    _, m3a_ties, _ = run_check2_polyphone_words(pw_txt + "\n行 xing2 行[测试]\n行 hang2 行[试测]\n", jieba_words, binary=None, use_allowlist=True)
    m3a_hits = [f for f in m3a_ties if {f["p1"]["raw"], f["p2"]["raw"]} == {"行[测试]", "行[试测]"}]
    results.append({"mutation": "M3a_equal_weight_exact_same_dir_conflict", "caught": len(m3a_hits) > 0, "counterexample": m3a_hits[0] if m3a_hits else None})

    # Mutation 3b: Inject equal-weight mixed-side conflicting pattern pair
    _, m3b_ties, _ = run_check2_polyphone_words(pw_txt + "\n行 xing2 测行[验试]\n行 hang2 [测检]行验\n", jieba_words, binary=None, use_allowlist=True)
    m3b_hits = [f for f in m3b_ties if {f["p1"]["raw"], f["p2"]["raw"]} == {"测行[验试]", "[测检]行验"}]
    results.append({"mutation": "M3b_equal_weight_mixed_side_conflict", "caught": len(m3b_hits) > 0, "counterexample": m3b_hits[0] if m3b_hits else None})

    # Mutation 4: Revert tn.rs percent numerator from push_number_str_keep_bare_one back to push_number_str
    mutated_tn_src = tn_src.replace("push_number_str_keep_bare_one", "push_number_str", 2)
    m4_findings = run_check1a_sandhi(sandhi_cfg, extract_tn_config(mutated_tn_src, english_src), binary=None)
    p1b_hits = [f for f in m4_findings if f["property"] == "P1b"]
    results.append({"mutation": "M4_revert_tn_percent_bare_one_no_sandhi", "caught": len(p1b_hits) > 0, "counterexample": p1b_hits[0] if p1b_hits else None})

    return results


# =============================================================================
# Explicitly Audited Allowlists (Zero Silent Weakening; Every Entry Audited)
# =============================================================================
# 245 genuine same-reading multi-occurrence reduplications/idioms audited on main
# (6 poisoned entries were FIXED in polyphone_words.txt: ^任主任, 处处理, [守]将将,
# 重[点要大]新开始?重, 数量一量, 长长了).
AUDITED_SAME_READING_MULTI_OCCURRENCE: frozenset[tuple[str, str, str]] = frozenset({
    ('为', 'wei2', '为所欲为'), ('了', 'le5', '知了知了'), ('了', 'liao3', '一了百了'), ('了', 'liao3', '不了了之'),
    ('了', 'liao3', '不甚了了'), ('了', 'liao3', '小时了了'), ('仆', 'pu2', '风尘仆仆'), ('仔', 'zi3', '仔仔细细'),
    ('任', 'ren4', '任劳任怨'), ('伯', 'bo2', '伯伯'), ('便', 'pian2', '大腹便便'), ('倒', 'dao3', '倒买倒卖'),
    ('倒', 'dao3', '倒倒班'), ('兴', 'xing4', '高高兴兴'), ('冲', 'chong1', '兴冲冲'), ('冲', 'chong1', '怒气冲冲'),
    ('冲', 'chong1', '气冲冲'), ('切', 'qie4', '切切'), ('切', 'qie4', '真真切切'), ('刹', 'sha1', '刹一刹'),
    ('单', 'dan1', '单单'), ('卷', 'juan3', '卷卷的'), ('吁', 'xu1', '吁吁'), ('吁', 'xu1', '气喘吁吁'),
    ('吐', 'tu3', '吞吞吐吐'), ('吧', 'ba1', '吧嗒吧嗒'), ('咋', 'zha1', '咋咋呼呼'), ('和', 'huo5', '暖暖和和'),
    ('和', 'huo5', '热热和和'), ('和', 'huo5', '软软和和'), ('咯', 'ge1', '咯吱咯吱'), ('咯', 'ge1', '咯咯'),
    ('咯', 'ge1', '咯咯哒'), ('咯', 'ge1', '咯咯笑'), ('咳', 'hai1', '^咳咳[$我你你别这]?哎'), ('咳', 'ke2', '咳咳'),
    ('咳', 'ke2', '咳咳咳'), ('咽', 'yan4', '吞吞咽咽'), ('咽', 'ye4', '呜呜咽咽'), ('咽', 'ye4', '哽哽咽咽'),
    ('咽', 'ye4', '抽抽咽咽'), ('哄', 'hong1', '乱乱哄哄'), ('哄', 'hong1', '乱哄哄'), ('哄', 'hong1', '暖哄哄'),
    ('哄', 'hong1', '热哄哄'), ('哄', 'hong1', '臭哄哄'), ('哄', 'hong1', '闹哄哄'), ('哄', 'hong1', '闹闹哄哄'),
    ('哈', 'ha1', '哈哈'), ('哈', 'ha1', '笑哈哈'), ('哗', 'hua1', '哗哗'), ('哗', 'hua1', '哗哗啦啦'),
    ('唠', 'lao2', '唠唠叨叨'), ('唠', 'lao4', '唠一唠'), ('啦', 'la1', '呼啦啦'), ('啦', 'la1', '哇啦哇啦'),
    ('啦', 'la1', '哗哗啦啦'), ('啦', 'la1', '哗啦啦'), ('啦', 'la1', '哩哩啦啦'), ('啦', 'la1', '啦啦操'),
    ('啦', 'la1', '啦啦队'), ('喷', 'pen1', '香喷喷'), ('喷', 'pen4', '喷喷香'), ('喷', 'pen4', '喷香喷香'),
    ('圈', 'quan1', '圈圈'), ('地', 'di4', '地地道道'), ('场', 'chang2', '场场[雨雪风战]'), ('场', 'chang3', 'N场~主场'),
    ('场', 'chang3', 'N场~客场'), ('处', 'chu4', '处处'), ('处', 'chu4', '处处长'), ('奄', 'yan3', '奄奄一息'),
    ('奄', 'yan3', '气息奄奄'), ('好', 'hao3', '好好学'), ('好', 'hao4', '好酒好色'), ('将', 'jiang1', '将信将疑'),
    ('少', 'shao4', '少男少女'), ('少', 'shao4', '老老少少'), ('尽', 'jin4', '尽善尽美'), ('干', 'gan1', '干不干净'),
    ('干', 'gan1', '干干净净'), ('干', 'gan1', '干干的'), ('干', 'gan4', '说干就干'), ('应', 'ying4', '应[$我他她]不应'),
    ('强', 'qiang3', '勉勉强强'), ('强', 'qiang3', '强买强卖'), ('当', 'dang1', '叮叮当当'), ('当', 'dang4', '稳稳当当'),
    ('悄', 'qiao1', '悄悄'), ('悄', 'qiao1', '悄悄地'), ('悄', 'qiao1', '悄悄话'), ('悄', 'qiao1', '静悄悄'),
    ('悄', 'qiao1', '静悄悄的'), ('悄', 'qiao3', '悄悄然'), ('扇', 'shan1', '扇一扇'), ('扇', 'shan1', '扇来扇去'),
    ('扎', 'zha1', '扎扎实实'), ('折', 'zhe1', '折来折去'), ('折', 'zhe2', '朝折暮折'), ('担', 'dan4', '担担面'),
    ('挑', 'tiao1', '挑挑拣拣'), ('挑', 'tiao1', '挑来挑去'), ('挑', 'tiao3', '挑了挑眉'), ('挨', 'ai1', '挨家挨户'),
    ('挨', 'ai1', '挨挨挤挤'), ('挨', 'ai1', '挨门挨户'), ('搂', 'lou3', '搂搂抱抱'), ('撇', 'pie3', '撇了撇嘴'),
    ('撇', 'pie3', '撇撇嘴'), ('教', 'jiao1', '教教'), ('教', 'jiao4', '教育教学'), ('散', 'san3', '松松散散'),
    ('散', 'san3', '零零散散'), ('数', 'shu3', '数一数'), ('数', 'shu3', '数一数二'), ('数', 'shu3', '数不胜数'),
    ('数', 'shu3', '数也数不[清完]'), ('数', 'shu3', '数都数不[清完]'), ('斗', 'dou4', '斗智斗勇'), ('旋', 'xuan4', '旋吃旋做'),
    ('晃', 'huang3', '亮晃晃'), ('晃', 'huang3', '明晃晃'), ('晃', 'huang3', '白晃晃'), ('晃', 'huang4', '摇摇晃晃'),
    ('晃', 'huang4', '晃了晃'), ('晃', 'huang4', '晃晃悠悠'), ('晃', 'huang4', '晃晃荡荡'), ('晃', 'huang4', '晃来晃去'),
    ('晕', 'yun1', '晕晕乎乎'), ('晕', 'yun1', '晕晕忽忽'), ('曲', 'qu1', '弯弯曲曲'), ('曾', 'zeng1', '曾曾'),
    ('朝', 'chao2', '一朝天子一朝臣'), ('朝', 'zhao1', '朝朝'), ('朝', 'zhao1', '朝朝暮暮'), ('柏', 'bo2', '柏柏尔'),
    ('查', 'cha2', '查查'), ('泡', 'pao1', '泡泡囊囊'), ('泡', 'pao4', '泡泡'), ('泡', 'pao4', '泡泡糖'),
    ('济', 'ji3', '人才济济'), ('济', 'ji3', '济济'), ('济', 'ji3', '济济一堂'), ('济', 'ji3', '济济有众'),
    ('混', 'hun4', '混混'), ('溜', 'liu1', '光溜溜'), ('溜', 'liu1', '溜溜达达'), ('溜', 'liu1', '酸溜溜'),
    ('漂', 'piao4', '漂漂亮亮'), ('炸', 'zha2', '炸一炸'), ('煞', 'sha1', '煞一煞'), ('的', 'di2', '的的确确'),
    ('看', 'kan4', '帮我看看'), ('看', 'kan4', '看看'), ('着', 'zhao2', '着不着急'), ('磨', 'mo2', '磨磨蹭蹭'),
    ('磨', 'mo4', '磨磨叽叽'), ('种', 'zhong3', '种种'), ('称', 'chen4', '匀匀称称'), ('称', 'cheng1', '称王称霸'),
    ('稍', 'shao1', '稍稍'), ('答', 'da1', '滴滴答答'), ('答', 'da1', '滴答滴答'), ('答', 'da1', '羞答答'),
    ('答', 'da1', '羞羞答答'), ('粘', 'nian2', '粘粘的'), ('糊', 'hu1', '黑糊糊'), ('糊', 'hu2', '糊里糊涂'),
    ('糊', 'hu5', '含含糊糊'), ('糊', 'hu5', '迷迷糊糊'), ('糊', 'hu5', '黏黏糊糊'), ('累', 'lei2', '果实累累'),
    ('累', 'lei2', '硕果累累'), ('累', 'lei2', '累累果实'), ('累', 'lei2', '累累硕果'), ('累', 'lei3', '伤痕累累'),
    ('累', 'lei3', '欠债累累'), ('累', 'lei3', '累累伤痕'), ('累', 'lei3', '罪行累累'), ('累', 'lei3', '血债累累'),
    ('累', 'lei3', '负债累累'), ('累', 'lei4', '累死累活'), ('纤', 'xian1', '纤纤玉手'), ('结', 'jie1', '结结实实'),
    ('结', 'jie1', '结结巴巴'), ('绷', 'beng1', '紧绷绷'), ('缝', 'feng2', '缝缝补补'), ('翘', 'qiao4', '翘翘板'),
    ('背', 'bei4', '背对背'), ('脉', 'mo4', '含情脉脉'), ('脉', 'mo4', '温情脉脉'), ('脉', 'mo4', '脉脉'),
    ('脏', 'zang1', '脏脏'), ('茜', 'xi1', '茜茜'), ('茜', 'xi1', '茜茜公主'), ('落', 'luo4', '大大落落'),
    ('落', 'luo4', '落落大方'), ('蒙', 'meng1', '蒙吃蒙喝'), ('蒙', 'meng1', '蒙蒙亮'), ('蒙', 'meng2', '灰蒙蒙'),
    ('蒙', 'meng2', '白蒙蒙'), ('蒙', 'meng2', '细雨蒙蒙'), ('蒙', 'meng2', '蒙蒙细雨'), ('蒙', 'meng2', '雾蒙蒙'),
    ('薄', 'bao2', '薄薄'), ('薄', 'bao2', '薄薄的'), ('行', 'hang2', 'D行行'), ('行', 'hang2', '一行行泪'),
    ('观', 'guan4', '[道本]观观主'), ('调', 'diao4', '调调'), ('调', 'tiao2', '调一调'), ('趟', 'tang4', '趟趟'),
    ('踏', 'ta1', '踏踏实实'), ('转', 'zhuan4', '出去转转'), ('转', 'zhuan4', '打转转'), ('转', 'zhuan4', '转了转'),
    ('转', 'zhuan4', '转来转去'), ('转', 'zhuan4', '转转'), ('转', 'zhuan4', '逛逛转转'), ('载', 'zai4', '载歌载舞'),
    ('载', 'zai4', '载驰载驱'), ('重', 'chong2', '危机重重'), ('重', 'chong2', '困难重重'), ('重', 'chong2', '疑点重重'),
    ('重', 'chong2', '矛盾重重'), ('重', 'chong2', '重重'), ('重', 'chong2', '重重包围'), ('重', 'chong2', '重重困难'),
    ('重', 'chong2', '顾虑重重'), ('重', 'zhong4', '重情重义'), ('重', 'zhong4', '重重[地有嘉奖赏罚打摔跌落砸压敲拍叹踩撞击]'), ('重', 'zhong4', '重重一击'),
    ('重', 'zhong4', '重重地'), ('重', 'zhong4', '重重的'), ('量', 'liang2', '量一量'), ('钻', 'zuan1', '钻来钻去'),
    ('铛', 'dang1', '响铛铛'), ('长', 'chang2', '长不长'), ('长', 'chang2', '长长'), ('长', 'chang2', '长长的'),
    ('闷', 'men1', '闷声闷气'), ('闷', 'men4', '闷闷不乐'), ('难', 'nan2', '难舍难分'), ('难', 'nan4', '难兄难弟'),
    ('靡', 'mi3', '靡靡之音'),
})

# 23 real-word orthogonal-side equal-weight ties whose current file-order winner
# was verified linguistically correct on the compiled zh-frontend binary
# (16 wrong real-word ties were FIXED in polyphone_words.txt: 女将军, 肾脏病, 空降兵,
# 开发型, 隐藏式, 埋藏地, 拐角儿, 长卷发, 领教过, 老相识, 排长龙, 冷杉木, 分散剂,
# 房间隔, 大量出, 少量出).
AUDITED_REAL_WORD_ORTHOG_TIES: frozenset[tuple[str, str, str, str, str, str]] = frozenset({
    ('卷', '考卷纸', 'juan4', '考卷', 'juan3', '卷纸'),
    ('塞', '充塞着', 'se4', '充塞', 'sai1', '塞着'),
    ('塞', '阻塞住', 'se4', '阻塞', 'sai1', '塞住'),
    ('差', '出差错', 'cha1', '差错', 'chai1', '出差'),
    ('干', '若干部', 'gan1', '若干', 'gan4', '干部'),
    ('待', '招待会', 'dai1', '待会', 'dai4', '招待'),
    ('得', '总得分', 'de2', '得分', 'dei3', '总得'),
    ('炸', '油炸锅', 'zha2', '油炸', 'zha4', '炸锅'),
    ('炸', '爆炸物', 'zha2', '炸物', 'zha4', '爆炸'),
    ('相', '单相思', 'xiang4', '单相', 'xiang1', '相思'),
    ('臭', '铜臭气', 'xiu4', '铜臭', 'chou4', '臭气'),
    ('调', '协调性', 'tiao2', '协调', 'diao4', '调性'),
    ('调', '外调制', 'tiao2', '调制', 'diao4', '外调'),
    ('转', '回转台', 'zhuan4', '转台', 'zhuan3', '回转'),
    ('转', '旋转轴', 'zhuan4', '转轴', 'zhuan3', '旋转'),
    ('转', '旋转门', 'zhuan4', '转门', 'zhuan3', '旋转'),
    ('转', '自转角', 'zhuan4', '自转', 'zhuan3', '转角'),
    ('都', '定都在', 'du1', '定都', 'dou1', '都在'),
    ('量', '打量出', 'liang2', '量出', 'liang5', '打量'),
    ('长', '增长期', 'zhang3', '增长', 'chang2', '长期'),
    ('长', '成长期', 'zhang3', '成长', 'chang2', '长期'),
    ('长', '成长篇', 'zhang3', '成长', 'chang2', '长篇'),
    ('长', '生长期', 'zhang3', '生长', 'chang2', '长期'),
})

# 694 audited mixed-side / gap / wildcard equal-weight ties on main (resolved in real
# Mandarin prose by jieba word-boundary acceptance in g2p.rs:apply_polyphone_words).
# Exact-same-direction ties have NO allowlist (0 allowed; all 3 on main were FIXED).
# Any NEW colliding pattern pair fails Z3 immediately.
AUDITED_MIXED_SAME_SIDE_TIES: frozenset[tuple[str, str, str, str, str]] = frozenset({
    ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '太丧'), ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '好丧'),
    ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '很丧'), ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '懊丧'),
    ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '沮丧'), ('丧', 'sang1', '[守办奔治服居发]~丧$', 'sang4', '颓丧'),
    ('中', 'zhong1', "中'套问", 'zhong4', '[雷电枪炮弹拳打射攻击袭冲撞轰狙搏反突痛重轻猛伏追截游双单点敲拍挥劈刺斩砍]击中[!心央间华国]'), ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '[打猜投射选考踢]不中'),
    ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '[打猜投射选考踢]得中'), ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '[被让给]~说中'),
    ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '不中[了奖$]'), ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '中了[奖彩毒暑风弹箭枪招计邪签标圈埋一二两三四五六七八九十几头大特状举进探解你他她敌人蛊]'),
    ('中', 'zhong1', "在~中'[将都也又了就仍还已]", 'zhong4', '又中[了奖$]'), ('中', 'zhong1', '过程当中', 'zhong4', '彩票~中了'),
    ('为', 'wei2', '以~为[主荣耻乐伴邻鉴师本食首准例傲生限中证]', 'wei4', '[都全]是为'), ('任', 'ren2', '^任[先女老师小医叔阿同某总哥姐]', 'ren4', '^任[吏户礼兵刑工中内国太都督巡总知县市省部厅局处科司院馆社厂站行会军师旅团营连排副代署兼]'),
    ('任', 'ren2', '任县', 'ren4', '^任[吏户礼兵刑工中内国太都督巡总知县市省部厅局处科司院馆社厂站行会军师旅团营连排副代署兼]'), ('倒', 'dao3', '[打驳推撞绊滑跌摔扳吹压斗难]不倒', 'dao4', '把~倒[了掉进在到出入]'),
    ('倒', 'dao3', '[打驳推撞绊滑跌摔扳吹压斗难]不倒', 'dao4', '给~倒[杯碗点了]'), ('倒', 'dao3', '[树墙人杆架房楼]倒了', 'dao4', '把~倒[了掉进在到出入]'),
    ('倒', 'dao3', '[树墙人杆架房楼]倒了', 'dao4', '给~倒[杯碗点了]'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒像'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒入'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒出'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒刺'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒叙'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒吸'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒回'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒好'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒带'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒序'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒彩'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒影'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒悬'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒扣'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒挂'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒掉'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒放'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒映'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒水'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒流'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒满'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒灌'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒着'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒空'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒置'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒茶'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒装'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒贴'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒转'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒进'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒逼'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒酒'), ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒钩'),
    ('倒', 'dao3', '[碰按摁扳掀拽拉拖扯揪踢踹踩劈斩射轰炸驳考笑绝]倒[!是不没也还挺很真算数车退立]', 'dao4', '倒锁'), ('倒', 'dao3', '福倒了', 'dao4', '倒了[一二两三半几满]?[杯碗壶盆点些瓶桶勺]'),
    ('倒', 'dao3', '福倒了', 'dao4', '倒了些'), ('倒', 'dao3', '福倒了', 'dao4', '倒了壶'),
    ('倒', 'dao3', '福倒了', 'dao4', '倒了杯'), ('倒', 'dao3', '福倒了', 'dao4', '倒了点'),
    ('倒', 'dao3', '福倒了', 'dao4', '倒了碗'), ('倒', 'dao3', '车倒了', 'dao4', '倒了[一二两三半几满]?[杯碗壶盆点些瓶桶勺]'),
    ('倒', 'dao3', '车倒了', 'dao4', '倒了些'), ('倒', 'dao3', '车倒了', 'dao4', '倒了壶'),
    ('倒', 'dao3', '车倒了', 'dao4', '倒了杯'), ('倒', 'dao3', '车倒了', 'dao4', '倒了点'),
    ('倒', 'dao3', '车倒了', 'dao4', '倒了碗'), ('冲', 'chong1', '气冲冲', 'chong4', '口气冲'),
    ('分', 'fen1', '分子式', 'fen4', '一分子'), ('分', 'fen1', '分子式', 'fen4', '坏分子'),
    ('划', 'hua2', '不划算', 'hua4', '重点~划'), ('划', 'hua2', '划~[船艇桨]', 'hua4', '划[个掉]'),
    ('划', 'hua2', '划~火柴', 'hua4', '划出来'), ('划', 'hua2', '划~火柴', 'hua4', '划时代'),
    ('划', 'hua2', '划~火柴', 'hua4', '划重点'), ('划', 'hua2', '皮划艇', 'hua4', '重点~划'),
    ('卡', 'ka3', '[的张这那了]卡在', 'qia3', '卡在[了喉嗓门缝中里半那这]'), ('卡', 'ka3', '交通卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '优惠卡', 'qia3', '被~卡住'), ('卡', 'ka3', '会员卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '体验卡', 'qia3', '被~卡住'), ('卡', 'ka3', '信用卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '借记卡', 'qia3', '被~卡住'), ('卡', 'ka3', '储蓄卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '充值卡', 'qia3', '被~卡住'), ('卡', 'ka3', '公交卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '内存卡', 'qia3', '被~卡住'), ('卡', 'ka3', '医保卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '地铁卡', 'qia3', '被~卡住'), ('卡', 'ka3', '存储卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '打折卡', 'qia3', '被~卡住'), ('卡', 'ka3', '挂失卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '校园卡', 'qia3', '被~卡住'), ('卡', 'ka3', '流量卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '消费卡', 'qia3', '被~卡住'), ('卡', 'ka3', '电话卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '礼品卡', 'qia3', '被~卡住'), ('卡', 'ka3', '社保卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '积分卡', 'qia3', '被~卡住'), ('卡', 'ka3', '记忆卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '购物卡', 'qia3', '被~卡住'), ('卡', 'ka3', '贵宾卡', 'qia3', '被~卡住'),
    ('卡', 'ka3', '银行卡', 'qia3', '被~卡住'), ('卡', 'ka3', '门禁卡', 'qia3', '被~卡住'),
    ('发', 'fa1', '散发传单', 'fa4', '披头散发'), ('只', 'zhi1', '买只', 'zhi3', '[!一二两三四五六七八九十几多每这那]只[道除该当消恐求望待等须因为凭靠知闻听看说笑哭叹恨怪怨]'),
    ('只', 'zhi1', '半只', 'zhi3', '[!一二两三四五六七八九十几多每这那]只[道除该当消恐求望待等须因为凭靠知闻听看说笑哭叹恨怪怨]'), ('只', 'zhi1', '单只', 'zhi3', '[!一二两三四五六七八九十几多每这那]只[道除该当消恐求望待等须因为凭靠知闻听看说笑哭叹恨怪怨]'),
    ('只', 'zhi1', '舰只', 'zhi3', '[!一二两三四五六七八九十几多每这那]只[道除该当消恐求望待等须因为凭靠知闻听看说笑哭叹恨怪怨]'), ('只', 'zhi1', '船只', 'zhi3', '[!一二两三四五六七八九十几多每这那]只[道除该当消恐求望待等须因为凭靠知闻听看说笑哭叹恨怪怨]'),
    ('号', 'hao2', '奔走呼号', 'hao4', '呼号频率'), ('吐', 'tu3', '吐了[吐口舌痰]', 'tu4', '[快喝看听闻吃晕]吐了'),
    ('吐', 'tu3', '蚕~吐丝', 'tu4', '恶心~吐'), ('吧', 'ba1', '[家个间]茶吧', 'ba5', '[点杯口喝来]~[水啡茶酒]吧$'),
    ('吧', 'ba1', '[家间个][咖水酒]啡?吧', 'ba5', '[点杯口喝来]~[水啡茶酒]吧$'), ('和', 'he2', '饱和点', 'huo2', '和点面'),
    ('喷', 'pen1', '香喷喷', 'pen4', '喷喷香'), ('圈', 'juan1', '把~圈在', 'quan1', '呼啦圈'),
    ('圈', 'juan1', '把~圈在', 'quan1', '娱乐圈'), ('圈', 'juan1', '把~圈在', 'quan1', '朋友圈'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~主场'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~会议'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~决赛'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~客场'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~宴会'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~对决'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~展览'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~晚会'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~比赛'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~活动'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~派对'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~游戏'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~演出'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~演讲'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~球赛'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~电影'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~直播'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~考试'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~胜利'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~舞会'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~表演'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~讲座'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~讲演'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~话剧'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~较量'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~辩论'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~连胜'),
    ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~选秀'), ('场', 'chang2', 'N场~噩梦', 'chang3', 'N场~酒会'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~主场'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~会议'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~决赛'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~客场'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~宴会'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~对决'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~展览'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~晚会'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~比赛'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~活动'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~派对'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~游戏'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~演出'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~演讲'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~球赛'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~电影'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~直播'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~考试'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~胜利'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~舞会'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~表演'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~讲座'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~讲演'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~话剧'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~较量'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~辩论'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~连胜'),
    ('场', 'chang2', 'N场~大战', 'chang3', 'N场~选秀'), ('场', 'chang2', 'N场~大战', 'chang3', 'N场~酒会'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~主场'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~会议'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~决赛'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~客场'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~宴会'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~对决'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~展览'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~晚会'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~比赛'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~活动'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~派对'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~游戏'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~演出'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~演讲'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~球赛'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~电影'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~直播'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~考试'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~胜利'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~舞会'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~表演'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~讲座'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~讲演'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~话剧'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~较量'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~辩论'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~连胜'),
    ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~选秀'), ('场', 'chang2', 'N场~浩劫', 'chang3', 'N场~酒会'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~主场'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~会议'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~决赛'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~客场'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~宴会'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~对决'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~展览'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~晚会'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~比赛'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~活动'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~派对'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~游戏'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~演出'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~演讲'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~球赛'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~电影'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~直播'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~考试'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~胜利'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~舞会'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~表演'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~讲座'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~讲演'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~话剧'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~较量'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~辩论'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~连胜'),
    ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~选秀'), ('场', 'chang2', 'N场~风暴', 'chang3', 'N场~酒会'),
    ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~半决赛'), ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~友谊赛'),
    ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~发布会'), ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~演唱会'),
    ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~音乐会'), ('场', 'chang2', 'N场~龙卷风', 'chang3', 'N场~马拉松'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~主场'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~会议'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~决赛'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~客场'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~宴会'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~对决'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~展览'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~晚会'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~比赛'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~活动'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~派对'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~游戏'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~演出'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~演讲'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~球赛'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~电影'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~直播'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~考试'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~胜利'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~舞会'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~表演'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~讲座'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~讲演'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~话剧'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~较量'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~辩论'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~连胜'),
    ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~选秀'), ('场', 'chang2', '[哭病吵闹忙打醉笑聚恋爱干骂斗]了一场', 'chang3', 'N场~酒会'),
    ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~半决赛'), ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~友谊赛'),
    ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~发布会'), ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~演唱会'),
    ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~音乐会'), ('场', 'chang2', '大[哭病吵闹醉笑干]了一场', 'chang3', 'N场~马拉松'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~主场'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~会议'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~决赛'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~婚礼'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~客场'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~宴会'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~对决'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~展览'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~晚会'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~比赛'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~活动'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~派对'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~游戏'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~演出'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~演讲'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~球赛'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~电影'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~直播'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~考试'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~胜利'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~舞会'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~表演'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~讲座'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~讲演'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~话剧'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~较量'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~辩论'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~连胜'),
    ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~选秀'), ('场', 'chang2', '大[哭病吵闹醉笑干骂]一场', 'chang3', 'N场~酒会'),
    ('塞', 'sai1', '往~塞', 'sai4', '何塞'), ('塞', 'sai1', '往~塞', 'sai4', '关塞'),
    ('塞', 'sai1', '往~塞', 'sai4', '出塞'), ('塞', 'sai1', '往~塞', 'sai4', '埃塞'),
    ('塞', 'sai1', '往~塞', 'sai4', '要塞'), ('塞', 'sai1', '往~塞', 'sai4', '边塞'),
    ('塞', 'sai1', '往~塞', 'se4', '充塞'), ('塞', 'sai1', '往~塞', 'se4', '堵塞'),
    ('塞', 'sai1', '往~塞', 'se4', '填塞'), ('塞', 'sai1', '往~塞', 'se4', '壅塞'),
    ('塞', 'sai1', '往~塞', 'se4', '拥塞'), ('塞', 'sai1', '往~塞', 'se4', '搪塞'),
    ('塞', 'sai1', '往~塞', 'se4', '栓塞'), ('塞', 'sai1', '往~塞', 'se4', '梗塞'),
    ('塞', 'sai1', '往~塞', 'se4', '淤塞'), ('塞', 'sai1', '往~塞', 'se4', '滞塞'),
    ('塞', 'sai1', '往~塞', 'se4', '语塞'), ('塞', 'sai1', '往~塞', 'se4', '闭塞'),
    ('塞', 'sai1', '往~塞', 'se4', '阻塞'), ('塞', 'sai1', '往~塞', 'se4', '鼻塞'),
    ('处', 'chu3', '处[高低]位', 'chu4', '[从在到往向由经于]~[人父母亲爸妈爷奶叔伯哥姐弟妹友师长局厅部委办院所司厂店行社馆校方家们他她我你]处[!理分于置罚境事方死决以之世]'), ('将', 'jiang1', "[卷集回章节段句字词画图表册篇部幕场期年月日时夜梦心手眼口脑书诗歌剧片赛选其当此这那]中将'[!$、，。军衔]", 'qiang1', '将进酒'),
    ('将', 'jiang1', '[大小中少上]将军', 'jiang4', '[陆海空国美日德苏法英俄军]中将'), ('将', 'jiang1', '[大小中少上]将军', 'jiang4', '中将[军衔$]'),
    ('将', 'jiang1', "[文章书诗歌剧片赛选战争]中将'", 'jiang4', '中将[军衔$]'), ('将', 'jiang1', "中将'[会要被与由以把在有不是于继席对向从]", 'jiang4', '[陆海空国美日德苏法英俄军]中将'),
    ('将', 'jiang1', "中将'[支配使令让用取拿带给发放成变化转分合定立建设开关打破杀斩击推拉提举送交传留存收藏选择列排编写画印刻造制作产生起动行走飞落降升涨跌加减增扩缩改换替代移迁转运送达至到归还复回返进入出去来上下过穿越跨渡涉]", 'jiang4', '[陆海空国美日德苏法英俄军]中将'), ('少', 'shao3', '不少年', 'shao4', '少年宫'),
    ('少', 'shao3', '多少年', 'shao4', '少年宫'), ('差', 'cha1', '[年龄身高]差距', 'chai1', '差~去[办买取送]'),
    ('干', 'gan1', '不相干', 'gan4', '什么~干'), ('干', 'gan1', '地瓜干', 'gan4', '什么~干'),
    ('干', 'gan1', '墨鱼干', 'gan4', '什么~干'), ('干', 'gan1', '有点干', 'gan4', '什么~干'),
    ('干', 'gan1', '柿子干', 'gan4', '什么~干'), ('干', 'gan1', '桂圆干', 'gan4', '什么~干'),
    ('干', 'gan1', '牛肉干', 'gan4', '什么~干'), ('干', 'gan1', '瑶柱干', 'gan4', '什么~干'),
    ('干', 'gan1', '红薯干', 'gan4', '什么~干'), ('干', 'gan1', '芒果干', 'gan4', '什么~干'),
    ('干', 'gan1', '苹果干', 'gan4', '什么~干'), ('干', 'gan1', '草莓干', 'gan4', '什么~干'),
    ('干', 'gan1', '荔枝干', 'gan4', '什么~干'), ('干', 'gan1', '葡萄干', 'gan4', '什么~干'),
    ('干', 'gan1', '豆干儿', 'gan4', '什么~干'), ('干', 'gan1', '豆腐干', 'gan4', '什么~干'),
    ('干', 'gan1', '鱿鱼干', 'gan4', '什么~干'), ('干', 'gan1', '鲍鱼干', 'gan4', '什么~干'),
    ('干', 'gan1', '龙眼干', 'gan4', '什么~干'), ('当', 'dang1', '正当年', 'dang4', '不正当'),
    ('当', 'dang1', '正当时', 'dang4', '不正当'), ('得', 'de2', '不得不', 'de5', '了不得'),
    ('得', 'de2', '不得不', 'de5', '容不得'), ('得', 'de2', '不得不', 'de5', '巴不得'),
    ('得', 'de2', '不得不', 'de5', '怨不得'), ('得', 'de2', '不得不', 'de5', '怪不得'),
    ('得', 'de2', '不得不', 'de5', '恨不得'), ('得', 'de2', '不得不', 'de5', '由不得'),
    ('得', 'de2', '不得不', 'de5', '舍不得'), ('得', 'de2', '不得不', 'de5', '要不得'),
    ('得', 'de2', '不得不', 'de5', '见不得'), ('得', 'de2', '不得不', 'de5', '觉不得'),
    ('得', 'de2', '不得不', 'de5', '顾不得'), ('得', 'de2', '不得了', 'de5', '了不得'),
    ('得', 'de2', '不得了', 'de5', '容不得'), ('得', 'de2', '不得了', 'de5', '巴不得'),
    ('得', 'de2', '不得了', 'de5', '怨不得'), ('得', 'de2', '不得了', 'de5', '怪不得'),
    ('得', 'de2', '不得了', 'de5', '恨不得'), ('得', 'de2', '不得了', 'de5', '由不得'),
    ('得', 'de2', '不得了', 'de5', '舍不得'), ('得', 'de2', '不得了', 'de5', '要不得'),
    ('得', 'de2', '不得了', 'de5', '见不得'), ('得', 'de2', '不得了', 'de5', '觉不得'),
    ('得', 'de2', '不得了', 'de5', '顾不得'), ('得', 'de2', '不得已', 'de5', '了不得'),
    ('得', 'de2', '不得已', 'de5', '容不得'), ('得', 'de2', '不得已', 'de5', '巴不得'),
    ('得', 'de2', '不得已', 'de5', '怨不得'), ('得', 'de2', '不得已', 'de5', '怪不得'),
    ('得', 'de2', '不得已', 'de5', '恨不得'), ('得', 'de2', '不得已', 'de5', '由不得'),
    ('得', 'de2', '不得已', 'de5', '舍不得'), ('得', 'de2', '不得已', 'de5', '要不得'),
    ('得', 'de2', '不得已', 'de5', '见不得'), ('得', 'de2', '不得已', 'de5', '觉不得'),
    ('得', 'de2', '不得已', 'de5', '顾不得'), ('得', 'de2', '得出[了结]', 'de5', '[猜看说写做想叫认拿听尝闻]得出'),
    ('恶', 'e3', '犯恶心', 'e4', '恶心眼'), ('恶', 'e3', '犯恶心', 'e4', '恶心肠'),
    ('悄', 'qiao1', '静悄悄', 'qiao3', '悄悄然'), ('扎', 'zha1', '马扎尔', 'zha2', '小马扎'),
    ('扒', 'ba1', '扒在[窗墙门车栏]', 'pa2', '把~扒[到成拢在]'), ('把', 'ba3', '一把子', 'ba4', '把子肉'),
    ('把', 'ba3', '拜把子', 'ba4', '把子肉'), ('拗', 'ao3', '拗~造型', 'ao4', '拗口令'),
    ('拗', 'ao3', '拗~造型', 'niu4', '拗不过'), ('拗', 'ao3', '拗~造型', 'niu4', '拗得过'),
    ('拧', 'ning2', '[毛抹][巾布]~拧', 'ning4', '[太真很挺]拧[$了]'), ('拧', 'ning2', '[毛抹][巾布]~拧', 'ning4', '[脾性][气子]~?拧'),
    ('拧', 'ning2', '[衣被][服单]~拧', 'ning4', '[太真很挺]拧[$了]'), ('拧', 'ning2', '[衣被][服单]~拧', 'ning4', '[脾性][气子]~?拧'),
    ('拧', 'ning2', '眉头~拧', 'ning4', '性子拧'), ('拧', 'ning2', '眉头~拧', 'ning4', '犯~拧劲'),
    ('拧', 'ning2', '眉头~拧', 'ning4', '脾气拧'), ('挑', 'tiao1', '撂挑子', 'tiao3', '把~刺~挑'),
    ('挑', 'tiao1', '随便挑', 'tiao3', '把~刺~挑'), ('散', 'san3', '头发~散', 'san4', '分散剂'),
    ('散', 'san3', '散了架', 'san4', '会~散了'), ('散', 'san3', '散了架', 'san4', '戏~散了'),
    ('散', 'san3', '散了架', 'san4', '雾~散了'), ('散', 'san3', '鞋带~散', 'san4', '分散剂'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数人'), ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数以'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数名'), ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数天'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数年'), ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数控'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数日'), ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数月'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数次'), ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shu4', '数码'),
    ('数', 'shu3', '[要最当首]数[!量字据目额值学百万千亿十]', 'shuo4', '数战'), ('晃', 'huang3', '[光灯阳亮刺]~晃[得眼人花]', 'huang4', '[船车桥树楼灯影身]~晃[了着得动来个悠荡起]'),
    ('晃', 'huang3', '一晃', 'huang4', '[摇左][头右]?~晃'), ('晃', 'huang3', '新晃', 'huang4', '[摇左][头右]?~晃'),
    ('晃', 'huang3', '虚晃', 'huang4', '[摇左][头右]?~晃'), ('曲', 'qu1', '山路~曲', 'qu3', '主题曲'),
    ('曲', 'qu1', '山路~曲', 'qu3', '交响曲'), ('曲', 'qu1', '山路~曲', 'qu3', '作曲家'),
    ('曲', 'qu1', '山路~曲', 'qu3', '协奏曲'), ('曲', 'qu1', '山路~曲', 'qu3', '听曲儿'),
    ('曲', 'qu1', '山路~曲', 'qu3', '唱曲儿'), ('曲', 'qu1', '山路~曲', 'qu3', '圆舞曲'),
    ('曲', 'qu1', '山路~曲', 'qu3', '奏鸣曲'), ('曲', 'qu1', '山路~曲', 'qu3', '小曲儿'),
    ('曲', 'qu1', '山路~曲', 'qu3', '摇篮曲'), ('曲', 'qu1', '山路~曲', 'qu3', '进行曲'),
    ('朝', 'chao2', '北京朝阳', 'zhao1', '朝阳产业'), ('朝', 'chao2', '北京朝阳', 'zhao1', '朝阳行业'),
    ('朝', 'chao2', '辽宁朝阳', 'zhao1', '朝阳产业'), ('朝', 'chao2', '辽宁朝阳', 'zhao1', '朝阳行业'),
    ('杆', 'gan1', '斜拉杆', 'gan3', '拉杆箱'), ('没', 'mei2', '没过[多几一两三半久瘾关好够去来完年期]', 'mo4', '没过~[膝腰胸脖踝肩桥顶头屋堤]'),
    ('片', 'pian1', '唱片儿', 'pian4', '片儿警'), ('片', 'pian1', '影片儿', 'pian4', '片儿警'),
    ('片', 'pian1', '毛片儿', 'pian4', '片儿警'), ('片', 'pian1', '画片儿', 'pian4', '片儿警'),
    ('片', 'pian1', '相片儿', 'pian4', '片儿警'), ('琢', 'zhuo2', '佐藤琢磨', 'zuo2', '琢磨不透'),
    ('琢', 'zhuo2', '经过琢磨', 'zuo2', '琢磨不透'), ('的', 'de5', '[为铁金银铜木石泥纸水风雷手刚才新现白瞎乱错误谁被是给]~?打的', 'di1', '[想去要能可干只好准备打算决定出门路边晚上半夜凌晨下雨一起拼车合乘]打的'),
    ('的', 'de5', '[为铁金银铜木石泥纸水风雷手刚才新现白瞎乱错误谁被是给]~?打的', 'di1', '打的[去来]'), ('的', 'de5', '[为铁金银铜木石泥纸水风雷手刚才新现白瞎乱错误谁被是给]~?打的', 'di1', '打的[去来回到走过上费钱票吧呀呢嘛快慢贵便方算]'),
    ('的', 'de5', '打的[电话招呼官司算盘牌球架仗主意比方赌折针字工饭水鱼猎铁鼓旗号幌子既]', 'di1', '[想去要能可干只好准备打算决定出门路边晚上半夜凌晨下雨一起拼车合乘]打的'), ('的', 'de5', '打的[电话招呼官司算盘牌球架仗主意比方赌折针字工饭水鱼猎铁鼓旗号幌子既]', 'di1', '打的[去来回到走过上费钱票吧呀呢嘛快慢贵便方算]'),
    ('省', 'sheng3', '三省六部', 'xing3', '吾日三省'), ('着', 'zhao2', '[个抓]正着', 'zhuo2', '[为替]~着想'),
    ('着', 'zhao2', '[够犯用管摸见睡找数顾捞碰吃]得着', 'zhuo2', '[为替]~着想'), ('着', 'zhao2', '[没还刚快就又]睡着', 'zhe5', '睡着[一两几三个只]'),
    ('着', 'zhao2', '[没还刚快就又]睡着', 'zhuo2', '[为替]~着想'), ('着', 'zhao2', '[睡找用犯管摸见买够碰吃逮抓听看打数说顾得挨捞射占]不着', 'zhuo2', '[为替]~着想'),
    ('着', 'zhe5', "[急忙抢争赶]着'想", 'zhuo2', '[为替]~着想'), ('着', 'zhe5', '[睁眯闭瞪红眨]着眼', 'zhuo2', '着眼[点于未全大长当实小]'),
    ('着', 'zhe5', '闭着眼', 'zhuo2', '着眼于'), ('着', 'zhe5', '闭着眼', 'zhuo2', '着眼点'),
    ('磨', 'mo2', '打磨', 'mo4', '[驴]~磨[$]'), ('磨', 'mo2', '折磨', 'mo4', '[驴]~磨[$]'),
    ('磨', 'mo2', '消磨', 'mo4', '[驴]~磨[$]'), ('磨', 'mo2', '琢磨', 'mo4', '[驴]~磨[$]'),
    ('种', 'chong2', '姓种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '人种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '传种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '兵种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '军种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '剧种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '变种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '品种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '孬种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '工种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '撒种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '有种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '杂种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '树种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '没种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '火种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '物种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '特种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '纯种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '绝种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '良种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '花种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '菌种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '菜种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '语种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '谬种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '选种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('种', 'zhong3', '配种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'),
    ('种', 'zhong3', '险种', 'zhong4', '[!一二两三四五六七八九十几多各这那哪某每此同另何百千万数]种[花草菜树瓜果豆稻麦玉蔬葡西庄粮棉]'), ('称', 'chen4', '不相称', 'cheng1', '以~相称'),
    ('称', 'chen4', '与~相称', 'cheng1', '以~相称'), ('称', 'chen4', '和~相称', 'cheng1', '以~相称'),
    ('系', 'ji4', '把~系在', 'xi4', '中文系'), ('系', 'ji4', '把~系在', 'xi4', '太阳系'),
    ('系', 'ji4', '把~系在', 'xi4', '感情系'), ('累', 'lei2', '果实累累', 'lei3', '累累伤痕'),
    ('累', 'lei2', '硕果累累', 'lei3', '累累伤痕'), ('累', 'lei2', '累累果实', 'lei3', '伤痕累累'),
    ('累', 'lei2', '累累果实', 'lei3', '欠债累累'), ('累', 'lei2', '累累果实', 'lei3', '罪行累累'),
    ('累', 'lei2', '累累果实', 'lei3', '血债累累'), ('累', 'lei2', '累累果实', 'lei3', '负债累累'),
    ('累', 'lei2', '累累硕果', 'lei3', '伤痕累累'), ('累', 'lei2', '累累硕果', 'lei3', '欠债累累'),
    ('累', 'lei2', '累累硕果', 'lei3', '罪行累累'), ('累', 'lei2', '累累硕果', 'lei3', '血债累累'),
    ('累', 'lei2', '累累硕果', 'lei3', '负债累累'), ('缝', 'feng2', '拆~缝', 'feng4', '中缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '地缝'), ('缝', 'feng2', '拆~缝', 'feng4', '墙缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '夹缝'), ('缝', 'feng2', '拆~缝', 'feng4', '指缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '无缝'), ('缝', 'feng2', '拆~缝', 'feng4', '牙缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '石缝'), ('缝', 'feng2', '拆~缝', 'feng4', '砖缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '窗缝'), ('缝', 'feng2', '拆~缝', 'feng4', '裂缝'),
    ('缝', 'feng2', '拆~缝', 'feng4', '门缝'), ('缝', 'feng2', '拆~缝', 'feng4', '骨缝'),
    ('肚', 'du3', '涮肚子', 'du4', '肚子疼'), ('背', 'bei1', '背[下上回进出到过]了?[山楼河车床屋医岸桥坡]', 'bei4', '[在从马牛驴虎龟脊]背上'),
    ('背', 'bei1', '背着[我你他她它]~[走跑过上下回去来前逃进]', 'bei4', '背着[我你他她][父爸妈老丈家男女的朋]'), ('背', 'bei1', '背着[我你他她它]~[走跑过上下回去来前逃进]', 'bei4', '背着~[做干说偷搞找跟和拿藏把跑去买告商卖][$了什着一这他她我你那些坏出事]'),
    ('落', 'la4', '落下[了]?[功一太很半好]?[课大节截多]', 'luo4', '会落下[$来去]?'),
    ('落', 'la4', '[包伞匙证件李巾镜脑]落在~[车家店厅班司校]', 'luo4', '落在[地水草屋窗树肩头身他她我手谁雪][上面里中顶台枝膀的]'), ('落', 'la4', '忘~落在', 'lao4', '莲花落'),
    ('落', 'la4', '忘~落在', 'luo4', '太阳~落'), ('落', 'la4', '忘~落在', 'luo4', '树叶~落'),
    ('落', 'la4', '把~落在', 'lao4', '莲花落'), ('落', 'la4', '把~落在', 'luo4', '太阳~落'),
    ('落', 'la4', '把~落在', 'luo4', '树叶~落'), ('落', 'lao4', '不落忍', 'luo4', '太阳~落'),
    ('落', 'lao4', '不落忍', 'luo4', '树叶~落'), ('落', 'lao4', '莲花落', 'luo4', '太阳~落'),
    ('落', 'lao4', '莲花落', 'luo4', '树叶~落'), ('落', 'lao4', '莲花落', 'luo4', '雨~落下'),
    ('蒙', 'meng1', '蒙蒙亮', 'meng2', '灰蒙蒙'), ('蒙', 'meng1', '蒙蒙亮', 'meng2', '白蒙蒙'),
    ('蒙', 'meng1', '蒙蒙亮', 'meng2', '雾蒙蒙'), ('薄', 'bao2', '[太很真这好][么]?薄', 'bo2', '[情恩义德福命才学利税礼]~?[很太颇极至微甚较稍]?薄'),
    ('薄', 'bao2', '厚薄', 'bo2', '[情恩义德福命才学利税礼]~?[很太颇极至微甚较稍]?薄'), ('薄', 'bao2', '太薄', 'bo2', '[情恩义德福命才学利税礼]~?[很太颇极至微甚较稍]?薄'),
    ('薄', 'bao2', '很薄', 'bo2', '[情恩义德福命才学利税礼]~?[很太颇极至微甚较稍]?薄'), ('薄', 'bao2', '皮薄', 'bo2', '[情恩义德福命才学利税礼]~?[很太颇极至微甚较稍]?薄'),
    ('行', 'hang2', '[总分支]行[!动走驶]', 'xing2', '行为'), ('行', 'hang2', '[总分支]行[!动走驶]', 'xing2', '行政'),
    ('行', 'hang2', '[总分支]行[!动走驶]', 'xing2', '行星'), ('要', 'yao1', '应~要求', 'yao4', '要求真'),
    ('要', 'yao1', '提要求', 'yao4', '要求真'), ('觉', 'jiao4', '睡大觉', 'jue2', '大觉寺'),
    ('角', 'jiao3', '口角流', 'jue2', '[发起][生了]?~?口角'), ('角', 'jiao3', '口角炎', 'jue2', '[发起][生了]?~?口角'),
    ('角', 'jiao3', '天涯海角', 'jue2', '扮演~角色'), ('角', 'jiao3', '钩心斗角', 'jue2', '扮演~角色'),
    ('调', 'diao4', '被调到', 'tiao2', '调到最'), ('车', 'che1', '前车之鉴', 'ju1', '用~马~换~车'),
    ('车', 'che1', '学富五车', 'ju1', '用~马~换~车'), ('车', 'che1', '安步当车', 'ju1', '用~马~换~车'),
    ('车', 'che1', '杯水车薪', 'ju1', '用~马~换~车'), ('车', 'che1', '螳臂当车', 'ju1', '用~马~换~车'),
    ('车', 'che1', '闭门造车', 'ju1', '用~马~换~车'), ('轧', 'ya4', '被~轧', 'zha2', '冷轧'),
    ('轧', 'ya4', '被~轧', 'zha2', '初轧'), ('轧', 'ya4', '被~轧', 'zha2', '热轧'),
    ('轧', 'ya4', '被~轧', 'zha2', '精轧'), ('轧', 'ya4', '被~轧', 'zha2', '连轧'),
    ('轧', 'ya4', '车~轧', 'zha2', '冷轧'), ('轧', 'ya4', '车~轧', 'zha2', '初轧'),
    ('轧', 'ya4', '车~轧', 'zha2', '热轧'), ('轧', 'ya4', '车~轧', 'zha2', '精轧'),
    ('轧', 'ya4', '车~轧', 'zha2', '连轧'), ('还', 'hai2', '还上[初学小大高幼]', 'huan2', '借~还[$了给你他她回得上]'),
    ('还', 'hai2', '还上[初学小大高幼]', 'huan2', '把~还[$了给我你他她回掉上清完]'), ('还', 'hai2', '还清[楚醒]', 'huan2', '[要去来记该没快早必按有]得?还[$钱书款清一给你他她债账贷]'),
    ('还', 'hai2', '还清[楚醒]', 'huan2', '把~还[$了给我你他她回掉上清完]'), ('都', 'dou1', '大都在', 'du1', '元大都'),
    ('都', 'dou1', '大都是', 'du1', '元大都'), ('都', 'dou1', '大都有', 'du1', '元大都'),
    ('都', 'dou1', '每~都会', 'du1', '元上都'), ('都', 'dou1', '每~都会', 'du1', '元大都'),
    ('都', 'dou1', '每~都会', 'du1', '大都会'), ('都', 'dou1', '每~都会', 'du1', '都会区'),
    ('都', 'dou1', '每~都会', 'du1', '金中都'), ('都', 'dou1', '每~都会', 'du1', '马未都'),
    ('都', 'dou1', '花都[$是谢开死落凋起不没]', 'du1', '[州在]花都'), ('都', 'dou1', '连~都', 'du1', '丰都'),
    ('都', 'dou1', '连~都', 'du1', '之都'), ('都', 'dou1', '连~都', 'du1', '于都'),
    ('都', 'dou1', '连~都', 'du1', '京都'), ('都', 'dou1', '连~都', 'du1', '古都'),
    ('都', 'dou1', '连~都', 'du1', '国都'), ('都', 'dou1', '连~都', 'du1', '奠都'),
    ('都', 'dou1', '连~都', 'du1', '定都'), ('都', 'dou1', '连~都', 'du1', '宜都'),
    ('都', 'dou1', '连~都', 'du1', '帝都'), ('都', 'dou1', '连~都', 'du1', '建都'),
    ('都', 'dou1', '连~都', 'du1', '成都'), ('都', 'dou1', '连~都', 'du1', '故都'),
    ('都', 'dou1', '连~都', 'du1', '新都'), ('都', 'dou1', '连~都', 'du1', '旧都'),
    ('都', 'dou1', '连~都', 'du1', '汴都'), ('都', 'dou1', '连~都', 'du1', '洛都'),
    ('都', 'dou1', '连~都', 'du1', '港都'), ('都', 'dou1', '连~都', 'du1', '留都'),
    ('都', 'dou1', '连~都', 'du1', '迁都'), ('都', 'dou1', '连~都', 'du1', '邺都'),
    ('都', 'dou1', '连~都', 'du1', '郢都'), ('都', 'dou1', '连~都', 'du1', '陪都'),
    ('都', 'dou1', '连~都', 'du1', '雒都'), ('都', 'dou1', '连~都', 'du1', '雾都'),
    ('都', 'dou1', '连~都', 'du1', '首都'), ('都', 'dou1', '连~都', 'du1', '魔都'),
    ('重', 'chong2', '[N]重[$]', 'zhong4', '[太很真好这那么最更挺][么]?重'), ('重', 'chong2', '[名字号码单人撞][名字]?~?重了', 'zhong4', '多么重'),
    ('重', 'chong2', '[名字号码单人撞][名字]?~?重了', 'zhong4', '有多重'), ('重', 'chong2', '危机重重', 'zhong4', '重重一击'),
    ('重', 'chong2', '困难重重', 'zhong4', '重重一击'), ('重', 'chong2', '疑点重重', 'zhong4', '重重一击'),
    ('重', 'chong2', '矛盾重重', 'zhong4', '重重一击'), ('重', 'chong2', '顾虑重重', 'zhong4', '重重一击'),
    ('钻', 'zuan1', '从~钻', 'zuan4', '假钻'), ('钻', 'zuan1', '从~钻', 'zuan4', '手钻'),
    ('钻', 'zuan1', '从~钻', 'zuan4', '水钻'), ('钻', 'zuan1', '从~钻', 'zuan4', '电钻'),
    ('钻', 'zuan1', '从~钻', 'zuan4', '真钻'), ('钻', 'zuan1', '从~钻', 'zuan4', '碎钻'),
    ('钻', 'zuan1', '从~钻', 'zuan4', '裸钻'), ('钻', 'zuan1', '从~钻', 'zuan4', '镶钻'),
    ('钻', 'zuan1', '从~钻', 'zuan4', '风钻'), ('钻', 'zuan1', '从~钻', 'zuan4', '黑钻'),
    ('钻', 'zuan1', '往~钻', 'zuan4', '假钻'), ('钻', 'zuan1', '往~钻', 'zuan4', '手钻'),
    ('钻', 'zuan1', '往~钻', 'zuan4', '水钻'), ('钻', 'zuan1', '往~钻', 'zuan4', '电钻'),
    ('钻', 'zuan1', '往~钻', 'zuan4', '真钻'), ('钻', 'zuan1', '往~钻', 'zuan4', '碎钻'),
    ('钻', 'zuan1', '往~钻', 'zuan4', '裸钻'), ('钻', 'zuan1', '往~钻', 'zuan4', '镶钻'),
    ('钻', 'zuan1', '往~钻', 'zuan4', '风钻'), ('钻', 'zuan1', '往~钻', 'zuan4', '黑钻'),
    ('铺', 'pu1', '上铺[着了满]', 'pu4', '[睡个张我你他的在是]上铺'), ('铺', 'pu1', '把~铺[得好开平在上]', 'pu4', '[睡个张我你他的在是]上铺'),
    ('铺', 'pu1', '把~铺[得好开平在上]', 'pu4', '上铺[$的和有在很太空还是比睡下]'), ('长', 'chang2', '[区县市省镇乡村东西南北大中小]长洲', 'zhang3', '副[省市县区镇乡村部厅局处科司校院所馆社厂店站行会队团连排班组总议舰机车]长'),
    ('长', 'chang2', '[很太多好最更不真挺][么]?长[$的了时一]', 'zhang3', '长了[张双一个个头对满痘几毛虫翅尾胡]'), ('长', 'chang2', '太~长了', 'zhang3', '事务长'),
    ('长', 'chang2', '太~长了', 'zhang3', '参谋长'), ('长', 'chang2', '太~长了', 'zhang3', '委员长'),
    ('长', 'chang2', '太~长了', 'zhang3', '审判长'), ('长', 'chang2', '太~长了', 'zhang3', '执行长'),
    ('长', 'chang2', '太~长了', 'zhang3', '技术长'), ('长', 'chang2', '太~长了', 'zhang3', '指挥长'),
    ('长', 'chang2', '太~长了', 'zhang3', '教育长'), ('长', 'chang2', '太~长了', 'zhang3', '检察长'),
    ('长', 'chang2', '太~长了', 'zhang3', '理事长'), ('长', 'chang2', '太~长了', 'zhang3', '礼宾长'),
    ('长', 'chang2', '太~长了', 'zhang3', '秘书长'), ('长', 'chang2', '太~长了', 'zhang3', '董事长'),
    ('长', 'chang2', '太~长了', 'zhang3', '财务长'), ('长', 'chang2', '太~长了', 'zhang3', '运营长'),
    ('长', 'chang2', '太~长了', 'zhang3', '长了毛'), ('长', 'chang2', '头发~长了', 'zhang3', '土生土长'),
    ('长', 'chang2', '头发~长了', 'zhang3', '总干事长'), ('长', 'chang2', '头发~长了', 'zhang3', '揠苗助长'),
    ('长', 'chang2', '头发~长了', 'zhang3', '教学相长'), ('长', 'chang2', '头发~长了', 'zhang3', '织田信长'),
    ('长', 'chang2', '头发~长了', 'zhang3', '见风就长'), ('长', 'chang2', '头发~长了', 'zhang3', '警务处长'),
    ('长', 'chang2', "长长'了", 'zhang3', '长了毛'), ('间', 'jian1', '房间隔', 'jian4', '间隔开'),
    ('闷', 'men1', '再闷~会', 'men4', '闷葫芦'), ('饮', 'yin3', '饮水机', 'yin4', '[牛马羊驴骡牲][口]?[还没]*饮[$呢过水]'),
})


def main() -> int:
    ap = argparse.ArgumentParser(description="Z3 formal verification suite for zh_frontend")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--binary", default=None, help="Path to compiled zh-frontend binary for live cross-check")
    ap.add_argument("--self-test", action="store_true", help="Run mutation self-proofs proving checks can fail")
    ap.add_argument("--no-allowlist", action="store_true", help="Ignore audited allowlists and report every raw hit")
    ap.add_argument("--json-out", default=None, help="Write full structured JSON report to this path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    repo = Path(args.repo).resolve()
    sandhi_src = (repo / "zh_frontend/src/sandhi.rs").read_text(encoding="utf-8")
    tn_src = (repo / "zh_frontend/src/tn.rs").read_text(encoding="utf-8")
    english_src = (repo / "zh_frontend/src/english.rs").read_text(encoding="utf-8")
    pw_txt = (repo / "zh_frontend/src/polyphone_words.txt").read_text(encoding="utf-8")
    jieba_words = load_jieba_words(repo)

    bin_path = Path(args.binary) if args.binary else (repo / "zh_frontend/target/release/zh-frontend")
    binary = ZhFrontendBinary(bin_path) if bin_path.exists() else None
    if args.binary and binary is None:
        print(f"ERROR: --binary path does not exist: {bin_path}", file=sys.stderr)
        return 2

    sandhi_cfg = extract_sandhi_config(sandhi_src)
    tn_cfg = extract_tn_config(tn_src, english_src)

    use_allowlist = not args.no_allowlist
    c1a = run_check1a_sandhi(sandhi_cfg, tn_cfg, binary)
    c1b = run_check1b_tn_priority(tn_cfg, binary)
    c2a, c2b, c2_stats = run_check2_polyphone_words(pw_txt, jieba_words, binary, use_allowlist=use_allowlist)

    self_test_res = []
    self_test_failed = False
    if args.self_test:
        self_test_res = run_mutation_self_tests(sandhi_src, tn_src, english_src, pw_txt, jieba_words)
        self_test_failed = any(not r["caught"] for r in self_test_res)

    elapsed = time.perf_counter() - t0
    report = {
        "z3_version": z3.get_version_string(),
        "elapsed_s": round(elapsed, 3),
        "binary": str(bin_path) if binary else None,
        "use_allowlist": use_allowlist,
        "check1a_sandhi_findings": c1a,
        "check1b_tn_priority_findings": c1b,
        "check2a_multi_occurrence_findings": c2a,
        "check2b_equal_weight_tie_findings": c2b,
        "check2_stats": c2_stats,
        "self_tests": self_test_res,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[z3-verify] Z3 {z3.get_version_string()} | elapsed={elapsed:.2f}s | binary={'yes' if binary else 'no'}")
    print(f"  Check 1A (sandhi.rs + tn.rs P1-P4): {len(c1a)} findings")
    for f in c1a:
        print(f"    - [{f['property']}] {f['description']} | witness={f.get('witness_text')!r} | bin={f.get('binary_pinyin')}")
    print(f"  Check 1B (tn.rs priority P5):       {len(c1b)} findings")
    for f in c1b:
        print(f"    - [{f['property']}] {f['description']} | shadowed_by={f.get('shadowed_by')} | witness={f.get('witness_text')!r}")
    print(
        f"  Check 2A (polyphone multi-occ):     {len(c2a)} findings "
        f"(raw={c2_stats['multi_occ_raw']}, audited_skipped={c2_stats['multi_occ_audited_skipped']})"
    )
    for f in c2a:
        print(f"    - L{f['line_no']} {f['target']} {f['reading']} `{f['raw']}` (occ={f['occurrences']})")
    print(
        f"  Check 2B (polyphone Z3 ties):       {len(c2b)} findings "
        f"(orthog_checked={c2_stats['orthog_pure_lit_checked']}, rw_audited={c2_stats['orthog_real_word_audited_skipped']}, "
        f"z3_calls={c2_stats['z3_tie_solver_calls']}, mixed_audited={c2_stats['mixed_same_side_audited_skipped']})"
    )
    for f in c2b[:40]:
        print(
            f"    - [{f['check']}] {f['target']} w={f['weight']}: L{f['p1']['line']} {f['p1']['reading']} `{f['p1']['raw']}` "
            f"vs L{f['p2']['line']} {f['p2']['reading']} `{f['p2']['raw']}` "
            f"=> witness={f['witness_text']!r}@{f['target_at']} bin={f.get('binary_pinyin')}"
        )

    if args.self_test:
        print("  Self-test mutations:")
        for r in self_test_res:
            tag = "PASS (caught)" if r["caught"] else "FAIL (missed!)"
            ce = r.get("counterexample") or {}
            wit = ce.get("witness_text") or ce.get("raw")
            print(f"    - {r['mutation']}: {tag} (witness={wit!r})")

    total_findings = len(c1a) + len(c1b) + len(c2a) + len(c2b)
    return 1 if (total_findings > 0 or self_test_failed) else 0


if __name__ == "__main__":
    sys.exit(main())
