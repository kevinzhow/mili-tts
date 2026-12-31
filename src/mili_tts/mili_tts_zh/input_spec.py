"""Input layout specification for zh-l1-1 (72 symbols, 6 tones), en-l1-1 (52 symbols, 4 stresses),
and unified append-only trilingual-ready zh-en-l1-1 (111 symbols, 9 pitch/stress values)."""
from dataclasses import dataclass
from typing import Any

from ..mili_tts_en import symbols as en_symbols
from . import text as zh_text

ZH_EN_LAYOUT = "zh-en-l1-1"
ZH_EN_PITCH_VALUES = 9
ZH_EN_EN_STRESS_OFFSET = 5
ZH_EN_SYMBOLS = zh_text.SYMBOLS + en_symbols.PHONES
ZH_EN_NOT_PHONES = (zh_text.PAD, zh_text.BOS, zh_text.EOS, zh_text.SP) + zh_text.PUNCTUATION
ZH_EN_VOWELS = zh_text.FINALS + en_symbols.VOWELS
ZH_EN_SYMBOL_TO_ID = {s: i for i, s in enumerate(ZH_EN_SYMBOLS)}
ZH_EN_PHONE_IDS = frozenset(ZH_EN_SYMBOL_TO_ID[p] for p in (zh_text.PHONES + en_symbols.PHONES)) | {
    ZH_EN_SYMBOL_TO_ID[zh_text.UNK]
}
ZH_EN_VOWEL_IDS = frozenset(ZH_EN_SYMBOL_TO_ID[v] for v in ZH_EN_VOWELS)
ZH_EN_LANG_SPANS = {
    "shared": [0, 12],
    "zh": [13, 71],
    "en": [72, 110],
    "ja_append_start": 111,
}
ZH_EN_PITCH_SPANS = {
    "non_vowel": [0, 0],
    "zh_tones": [1, 5],
    "en_stress": [6, 8],
    "ja_pitch_append_start": 9,
}

assert len(ZH_EN_SYMBOLS) == 111 and len(set(ZH_EN_SYMBOLS)) == 111
assert ZH_EN_SYMBOLS[:72] == zh_text.SYMBOLS


@dataclass(frozen=True)
class InputSpec:
    layout: str
    devoice: str
    symbols: tuple[str, ...]
    pitch_values: int
    not_phones: tuple[str, ...]
    vowels: tuple[str, ...]
    symbol_to_id: dict[str, int]
    phone_ids: frozenset[int]
    vowel_ids: frozenset[int]
    bos_id: int
    eos_id: int
    identity: dict[str, Any]


def zh_input_spec() -> InputSpec:
    """Return the locked Mandarin zh-l1-1 input specification."""
    not_phones = (zh_text.PAD, zh_text.BOS, zh_text.EOS, zh_text.SP) + zh_text.PUNCTUATION
    return InputSpec(
        layout=zh_text.LAYOUT,
        devoice=zh_text.DEVOICE,
        symbols=zh_text.SYMBOLS,
        pitch_values=zh_text.PITCH_VALUES,
        not_phones=not_phones,
        vowels=zh_text.VOWELS,
        symbol_to_id=dict(zh_text.SYMBOL_TO_ID),
        phone_ids=zh_text.PHONE_IDS,
        vowel_ids=zh_text.VOWEL_IDS,
        bos_id=zh_text.SYMBOL_TO_ID[zh_text.BOS],
        eos_id=zh_text.SYMBOL_TO_ID[zh_text.EOS],
        identity=zh_text.identity(),
    )


def en_input_spec(compat_zh_layout: bool = False) -> InputSpec:
    """Return the locked English en-l1-1 input specification (optionally with compat zh-l1-1 layout key)."""
    ident = en_symbols.identity(compat_zh_layout=compat_zh_layout)
    return InputSpec(
        layout=ident["layout"],
        devoice=en_symbols.DEVOICE,
        symbols=en_symbols.SYMBOLS,
        pitch_values=en_symbols.PITCH_VALUES,
        not_phones=en_symbols.NOT_PHONES,
        vowels=en_symbols.VOWELS,
        symbol_to_id=dict(en_symbols.SYMBOL_TO_ID),
        phone_ids=en_symbols.PHONE_IDS,
        vowel_ids=en_symbols.VOWEL_IDS,
        bos_id=en_symbols.SYMBOL_TO_ID[en_symbols.BOS],
        eos_id=en_symbols.SYMBOL_TO_ID[en_symbols.EOS],
        identity=ident,
    )


def zh_en_input_spec(compat_zh_layout: bool = False) -> InputSpec:
    """Return the append-only bilingual zh-en-l1-1 input specification (111 symbols, 9 pitch/stress values)."""
    ident = {
        "layout": zh_text.LAYOUT if compat_zh_layout else ZH_EN_LAYOUT,
        "devoice": zh_text.DEVOICE,
        "symbols": list(ZH_EN_SYMBOLS),
        "pitch_values": ZH_EN_PITCH_VALUES,
        "not_phones": list(ZH_EN_NOT_PHONES),
        "vowels": list(ZH_EN_VOWELS),
        "lang_spans": dict(ZH_EN_LANG_SPANS),
        "pitch_spans": dict(ZH_EN_PITCH_SPANS),
    }
    return InputSpec(
        layout=ident["layout"],
        devoice=zh_text.DEVOICE,
        symbols=ZH_EN_SYMBOLS,
        pitch_values=ZH_EN_PITCH_VALUES,
        not_phones=ZH_EN_NOT_PHONES,
        vowels=ZH_EN_VOWELS,
        symbol_to_id=dict(ZH_EN_SYMBOL_TO_ID),
        phone_ids=ZH_EN_PHONE_IDS,
        vowel_ids=ZH_EN_VOWEL_IDS,
        bos_id=ZH_EN_SYMBOL_TO_ID[zh_text.BOS],
        eos_id=ZH_EN_SYMBOL_TO_ID[zh_text.EOS],
        identity=ident,
    )


def _exact_identity_match(candidate: dict[str, Any], target: dict[str, Any]) -> bool:
    if isinstance(candidate.get("pitch_values"), bool):
        return False
    if candidate == target:
        return True
    # Allow matching zh-en-l1-1 identities with or without optional lang_spans/pitch_spans/unvoiced_obstruent_ids
    core_keys = ("layout", "devoice", "symbols", "pitch_values", "not_phones", "vowels")
    if all(k in target for k in core_keys) and all(k in candidate for k in core_keys):
        extra = set(candidate) - set(core_keys) - {"lang_spans", "pitch_spans", "unvoiced_obstruent_ids"}
        if not extra and all(candidate[k] == target[k] for k in core_keys):
            return True
    return False


def resolve_input_spec(spec_or_identity: InputSpec | str | dict[str, Any] | None = None) -> InputSpec:
    """Resolve None, an InputSpec, a canonical layout name, or an exact identity dict into an InputSpec."""
    if spec_or_identity is None:
        return zh_input_spec()
    if isinstance(spec_or_identity, InputSpec):
        return spec_or_identity
    if isinstance(spec_or_identity, str):
        if spec_or_identity == "zh-l1-1":
            return zh_input_spec()
        if spec_or_identity == "en-l1-1":
            return en_input_spec(compat_zh_layout=False)
        if spec_or_identity == "en-l1-1-compat":
            return en_input_spec(compat_zh_layout=True)
        if spec_or_identity == "zh-en-l1-1":
            return zh_en_input_spec(compat_zh_layout=False)
        if spec_or_identity == "zh-en-l1-1-compat":
            return zh_en_input_spec(compat_zh_layout=True)
        raise ValueError(
            f"unsupported input spec name {spec_or_identity!r}; expected 'zh-l1-1', 'en-l1-1', 'en-l1-1-compat', 'zh-en-l1-1', or 'zh-en-l1-1-compat'"
        )
    if isinstance(spec_or_identity, dict):
        for spec in (
            zh_input_spec(),
            en_input_spec(compat_zh_layout=False),
            en_input_spec(compat_zh_layout=True),
            zh_en_input_spec(compat_zh_layout=False),
            zh_en_input_spec(compat_zh_layout=True),
        ):
            if _exact_identity_match(spec_or_identity, spec.identity):
                return spec
        raise ValueError(f"unsupported or malformed input identity: {spec_or_identity!r}")
    raise ValueError(f"unsupported input spec type: {type(spec_or_identity).__name__}")
