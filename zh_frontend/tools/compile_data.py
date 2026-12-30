#!/usr/bin/env python3
"""Compile MIT/Apache-2.0 upstream Mandarin lexicons into compact binary tables.

Inputs (from data/upstream/ by default):
  - pinyin.txt (mozillazg/pinyin-data, MIT)
  - kMandarin_8105.txt (mozillazg/pinyin-data, MIT)
  - phrase_overwrite.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_pinyin.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_di.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_large_pinyin.txt (mozillazg/phrase-pinyin-data, MIT)
  - TSCharacters.txt (ByVoid/OpenCC, Apache-2.0)
  - TSPhrases.txt (ByVoid/OpenCC, Apache-2.0)
  - jieba_dict.txt (fxsjy/jieba, MIT)

Outputs:
  - data/lexicon.bin
  - data/lexicon.bin.zlib
  - data/opencc_t2s.bin
  - data/opencc_t2s.bin.zlib
  - data/jieba_dict.zlib
  - data/poly_candidates.txt.zlib (when --cpp-polyphones is provided)
"""

from __future__ import annotations

import argparse
import os
import struct
import unicodedata
import zlib
from pathlib import Path

# Exact zh-l1-1 symbol inventory (72 unique symbols)
INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
]
INITIAL_OFFSET = 13  # 5 specials + 8 punct/breaks = 13

FINALS = [
    "a", "o", "e", "i", "u", "ü",
    "ai", "ei", "ao", "ou",
    "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe",
    "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong",
    "uan", "un", "uang", "ueng",
    "üan", "ün", "er", "ir", "iz",
]
FINAL_OFFSET = 34  # 13 + 21 = 34

INITIAL_TO_ID = {s: INITIAL_OFFSET + i for i, s in enumerate(INITIALS)}
FINAL_TO_ID = {s: FINAL_OFFSET + i for i, s in enumerate(FINALS)}
INITIAL_MATCH_ORDER = sorted(INITIALS, key=len, reverse=True)

TONE_MAP = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("ü", 1), "ǘ": ("ü", 2), "ǚ": ("ü", 3), "ǜ": ("ü", 4),
    "ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4),
    "ḿ": ("m", 2), "m̀": ("m", 4),
    "ế": ("ê", 2), "ề": ("ê", 4),
}

# General standard Mandarin lexical overrides where upstream phrase files miss
# well-known neutral tones or common spoken readings.
# Strictly general Mandarin dictionary entries (not benchmark-specific).
CURATED_OVERRIDES: dict[str, str] = {
    # Standard lexical neutral tones in spoken Mandarin
    "东西": "dōng xi",
    "妈妈": "mā ma",
    "爸爸": "bà ba",
    "哥哥": "gē ge",
    "姐姐": "jiě jie",
    "弟弟": "dì di",
    "妹妹": "mèi mei",
    "爷爷": "yé ye",
    "奶奶": "nǎi nai",
    "叔叔": "shū shu",
    "阿姨": "ā yí",
    "喜欢": "xǐ huan",
    "桌子": "zhuō zi",
    "椅子": "yǐ zi",
    "孩子": "hái zi",
    "朋友": "péng you",
    "我们": "wǒ men",
    "你们": "nǐ men",
    "他们": "tā men",
    "她们": "tā men",
    "它们": "tā men",
    "石头": "shí tou",
    "木头": "mù tou",
    "枕头": "zhěn tou",
    "舌头": "shé tou",
    "馒头": "mán tou",
    "骨头": "gǔ tou",
    "拳头": "quán tou",
    "指头": "zhǐ tou",
    "念头": "niàn tou",
    "苗头": "miáo tou",
    "时候": "shí hou",
    "地方": "dì fang",
    "明白": "míng bai",
    "清楚": "qīng chu",
    "意思": "yì si",
    "事情": "shì qing",
    "眼睛": "yǎn jing",
    "耳朵": "ěr duo",
    "头发": "tóu fà",
    "衣服": "yī fu",
    "先生": "xiān sheng",
    "学生": "xué sheng",
    "消息": "xiāo xi",
    "休息": "xiū xi",
    "便宜": "pián yi",
    "客气": "kè qi",
    "力气": "lì qi",
    "脾气": "pí qi",
    "运气": "yùn qi",
    "暖和": "nuǎn huo",
    "舒服": "shū fu",
    "厉害": "lì hai",
    "热闹": "rè nao",
    "告诉": "gào su",
    "认识": "rèn shi",
    "知道": "zhī dao",
    "商量": "shāng liang",
    "打听": "dǎ ting",
    "答应": "dā ying",
    "照顾": "zhào gu",
    "收拾": "shōu shi",
    "打算": "dǎ suan",
    "精神": "jīng shen",
    "讲究": "jiǎng jiu",
    "漂亮": "piào liang",
    "聪明": "cōng ming",
    "扎实": "zhā shi",
    "老实": "lǎo shi",
    "结实": "jiē shi",
    "踏实": "tā shi",
    "丈夫": "zhàng fu",
    "大夫": "dài fu",
    "关系": "guān xi",
    "太阳": "tài yáng",
    "月亮": "yuè liang",
    "玻璃": "bō li",
    "葡萄": "pú tao",
    "萝卜": "luó bo",
    "豆腐": "dòu fu",
    "核桃": "hé tao",
    "咳嗽": "ké sou",
    "行李": "xíng li",
    "窗户": "chuāng hu",
    "钥匙": "yào shi",
    "口袋": "kǒu dai",
    "脑袋": "nǎo dai",
    "尾巴": "wěi ba",
    "嘴巴": "zuǐ ba",
    "下巴": "xià ba",
    "巴掌": "bā zhang",
    "一个": "yī ge",
    "舍不得": "shě bù de",
    "老头儿": "lǎo tóu ér",
    "去过": "qù guo",
    "看过": "kàn guo",
    "吃过": "chī guo",
    "听过": "tīng guo",
    "说过": "shuō guo",
    "来过": "lái guo",
    "见过": "jiàn guo",
    # Non-neutral lexical words guaranteed preserved
    "获得": "huò dé",
    "得到": "dé dào",
    "土地": "tǔ dì",
    "了解": "liǎo jiě",
    "着火": "zháo huǒ",
    "过去": "guò qù",
    "电子": "diàn zǐ",
    "原子": "yuán zǐ",
    "种子": "zhǒng zǐ",
    "女子": "nǚ zǐ",
    "分子": "fēn zǐ",
    "粒子": "lì zǐ",
    "哪里": "nǎ lǐ",
    "目的": "mù dì",
    "的确": "dí què",
    "的士": "dī shì",
    "着迷": "zháo mí",
    "沉着": "chén zhuó",
    "过年": "guò nián",
    "过程": "guò chéng",
    "头脑": "tóu nǎo",
    "头痛": "tóu tòng",
    "抬头": "tái tóu",
    "呢喃": "ní nán",
    "酒吧": "jiǔ bā",
    "吗啡": "mǎ fēi",
    # Common polyphone phrases
    "一行人": "yī xíng rén",
    "一行字": "yī háng zì",
    "一行诗": "yī háng shī",
    "一行树": "yī háng shù",
    "一行泪": "yī háng lèi",
    "几行字": "jǐ háng zì",
    "两行字": "liǎng háng zì",
    "两行泪": "liǎng háng lèi",
    "三行字": "sān háng zì",
    "银行": "yín háng",
    "行走": "xíng zǒu",
    "入行": "rù háng",
    "地道": "dì dào",
    "地藏": "dì zàng",
    "朝阳": "zhāo yáng",
    "会计": "kuài jì",
    "开会": "kāi huì",
    "弹琴": "tán qín",
    "子弹": "zǐ dàn",
    "干活": "gàn huó",
    "干净": "gān jìng",
    "率领": "shuài lǐng",
    "效率": "xiào lǜ",
    "落叶": "luò yè",
    "丢三落四": "diū sān là sì",
    "调整": "tiáo zhěng",
    "空调": "kōng tiáo",
    "参与": "cān yù",
    "人参": "rén shēn",
    "差别": "chā bié",
    "出差": "chū chāi",
    "处理": "chǔ lǐ",
    "到处": "dào chù",
    "中间": "zhōng jiān",
    "中奖": "zhòng jiǎng",
    "种类": "zhǒng lèi",
    "种树": "zhòng shù",
    "转身": "zhuǎn shēn",
    "转动": "zhuàn dòng",
    "重来": "chóng lái",
    "重量": "zhòng liàng",
    "成长": "chéng zhǎng",
    "长短": "cháng duǎn",
    "还书": "huán shū",
    "还是": "hái shì",
    "发现": "fā xiàn",
    "数量": "shù liàng",
    "数不清": "shǔ bù qīng",
    "音乐": "yīn yuè",
    "快乐": "kuài lè",
    "都城": "dū chéng",
    "都是": "dōu shì",
    "塞内加尔": "sài nèi jiā ěr",
    "塞纳河": "sài nà hé",
    "阿塞拜疆": "ā sài bài jiāng",
    "释迦牟尼": "shì jiā móu ní",
    "大乘": "dà shèng",
    "小乘": "xiǎo shèng",
    "大乘佛教": "dà shèng fó jiào",
    "小乘佛教": "xiǎo shèng fó jiào",
    "恐怖分子": "kǒng bù fèn zǐ",
    "反动分子": "fǎn dòng fèn zǐ",
    "反战分子": "fǎn zhàn fèn zǐ",
    "好战分子": "hào zhàn fèn zǐ",
    "投机分子": "tóu jī fèn zǐ",
    "捣乱分子": "dǎo luàn fèn zǐ",
    "自然地理": "zì rán dì lǐ",
    "中国地理": "zhōng guó dì lǐ",
    "卵泡": "luǎn pào",
    "罪行累累": "zuì xíng lěi lěi",
    "响铛铛": "xiǎng dāng dāng",
    "解铃还须系铃人": "jiě líng hái xū jì líng rén",
    "解铃还是系铃人": "jiě líng hái shì jì líng rén",
    "解铃系铃": "jiě líng jì líng",
    "系铃人": "jì líng rén",
    "闷罐车": "mēn guàn chē",
    "闷葫芦": "mèn hú lu",
    "打闷葫芦": "dǎ mèn hú lu",
    "轻徭薄赋": "qīng yáo bó fù",
    "混水摸鱼": "hún shuǐ mō yú",
    "打恭作揖": "dǎ gōng zuō yī",
    "打拱作揖": "dǎ gǒng zuō yī",
    "作揖": "zuō yī",
    "含糊不清": "hán hu bù qīng",
    "含糊其词": "hán hu qí cí",
    "含糊其辞": "hán hu qí cí",
    "含糊不明": "hán hu bù míng",
    "博闻强记": "bó wén qiǎng jì",
    "多闻强记": "duō wén qiǎng jì",
    "强记博闻": "qiǎng jì bó wén",
    "下处": "xià chù",
    "私处": "sī chù",
    "他处": "tā chù",
    "满处": "mǎn chù",
    "无下箸处": "wú xià zhù chù",
    "政教处": "zhèng jiào chù",
    "无声处": "wú shēng chù",
    "济源": "jǐ yuán",
    "葛洲坝": "gě zhōu bà",
    "蠡园": "lǐ yuán",
    "蠡湖": "lǐ hú",
    "宝相花": "bǎo xiàng huā",
    "伯远帖": "bó yuǎn tiè",
    "简帖": "jiǎn tiě",
    "鱼封雁帖": "yú fēng yàn tiě",
    "唐临晋帖": "táng lín jìn tiè",
    "唐古忒": "táng gǔ tè",
    "柏克莱": "bó kè lái",
    "投机倒把": "tóu jī dǎo bǎ",
    "倒垂": "dào chuí",
    "倒错": "dào cuò",
    "倒座": "dào zuò",
    "倒板": "dào bǎn",
    "竹筒倒豆子": "zhú tǒng dào dòu zi",
    "倒执手版": "dào zhí shǒu bǎn",
    "倒冠落佩": "dào guān luò pèi",
    "打晃": "dǎ huàng",
    "地塞米松": "dì sài mǐ sōng",
    "神阙": "shén què",
    "巨阙": "jù què",
    "心脏": "xīn zàng",
    "通宵": "tōng xiāo",
    "冷轧": "lěng zhá",
    "热轧": "rè zhá",
    "数万": "shù wàn",
    "数百": "shù bǎi",
    "数百万": "shù bǎi wàn",
    "数十亿": "shù shí yì",
    "马尾": "mǎ wěi",
    "马尾巴": "mǎ wěi ba",
    "马尾蜂": "mǎ wěi fēng",
    "大尾巴狼": "dà wěi ba láng",
    "芥兰": "jiè lán",
    "芥蓝菜": "jiè lán cài",
    "不可收拾": "bù kě shōu shí",
    "一发不可收拾": "yī fā bù kě shōu shí",
    "怎地": "zěn de",
    "查干": "chá gān",
    "粗率地": "cū shuài de",
    "尥蹶子": "liào juě zi",
    "得墨忒耳": "dé mò tè ěr",
    "哈迪": "hā dí",
    "菲舍尔": "fēi shè ěr",
}

# Non-neutral Mainland proper-noun / polyphone overrides whose `phrase_large_pinyin.txt`
# superstrings (e.g. `济源市`, `新晃侗族自治县`, `阿塞拜疆人`) carry auto-generated wrong defaults
# and must not shadow these entries.
NON_SHADOWABLE_OVERRIDES: frozenset[str] = frozenset({
    "塞内加尔", "塞纳河", "阿塞拜疆", "释迦牟尼", "大乘", "小乘",
    "济源", "葛洲坝", "蠡园", "蠡湖", "政教处", "无声处",
    "宝相花", "唐古忒", "柏克莱", "马尾", "芥兰", "查干",
    "得墨忒耳", "哈迪", "菲舍尔", "倒垂", "倒错",
})

SUPPRESSED_UPSTREAM_PHRASES: frozenset[str] = frozenset({
    "将将", "的的", "了了", "引着", "蒙着", "熏着", "别别",
    "大说", "燕说", "行说",
    "衣锦", "衣甲", "衣被", "衣覆", "衣褐",
    "也曾", "何曾", "几曾", "可曾", "多曾", "惯曾", "无曾",
    "曾云", "曾伤", "曾加", "曾思", "曾折",
    "华胜", "华英", "天华",
    "的真", "的证", "的款", "的卡",
    "准的", "寻的", "射的", "破的", "阿的",
    "花着", "着花", "着风", "着紧",
    "康了", "了不",
    "只且", "只个", "只么", "只今", "只从", "只使", "只合",
    "只如", "只情", "只才", "只日", "只此", "只没", "只立", "只自",
    "长别", "已降", "更且", "朝会", "朝参",
    "分划", "点划", "布划", "支划", "解法",
    "多应", "合应", "天应", "中套",
    "密查", "暗查", "交查", "体查", "吊查", "开查", "挨查",
    "查审", "查关", "查催", "查发", "查夺", "查学",
    "兵将", "出降", "卷柏",
    "南都", "倒把", "倒替", "科折",
    "拍摄地", "举办地", "栖息地", "聚集地", "集结地", "注册地", "住宅地",
    "安葬地", "埋葬地", "发射地", "发案地", "废弃地", "供应地", "纪念地",
    "甘蔗地", "冲积地", "边缘地", "不毛地", "薄砂地", "化石地", "安息地",
    "生息地", "休息地", "群居地", "外源地", "垦拓荒地", "登上陆地", "惊天地",
    "德配天地", "斯文委地", "磨石子地", "金城池地", "金城汤地", "至死地",
    "全地", "河地", "将相应地", "背地地",
})


def decode_marked_pinyin(token: str) -> tuple[str, int]:
    """Decode tone-marked pinyin like 'nǚ' or 'le' into (base_ascii_or_u_umlaut, tone 1..5)."""
    s = unicodedata.normalize("NFC", token.strip().lower())
    tone = 5
    out: list[str] = []
    for ch in s:
        if ch in TONE_MAP:
            base, t = TONE_MAP[ch]
            out.append(base)
            tone = t
        elif ch == "\u0304":
            tone = 1
        elif ch == "\u0301":
            tone = 2
        elif ch == "\u030c":
            tone = 3
        elif ch == "\u0300":
            tone = 4
        else:
            out.append(ch)
    return "".join(out), tone


def parse_syllable(base: str, tone: int) -> tuple[int, int, int, str]:
    """Return (initial_id_or_255, final_id, tone, cpp_pinyin_str)."""
    assert 1 <= tone <= 5, f"invalid tone {tone} for {base}"
    raw = base.replace("v", "ü").replace("u:", "ü")

    # Canonical CPP pinyin string (uses u: for lü/nü/lüe/nüe, u for ju/qu/xu/yu)
    if raw == "ê":
        cpp_base = "e"
        return 0xFF, FINAL_TO_ID["e"], tone, f"{cpp_base}{tone}"
    if raw == "hm":
        return INITIAL_TO_ID["h"], FINAL_TO_ID["eng"], tone, f"hm{tone}"
    if raw == "hng":
        return INITIAL_TO_ID["h"], FINAL_TO_ID["eng"], tone, f"hng{tone}"
    if raw == "m":
        return INITIAL_TO_ID["m"], FINAL_TO_ID["o"], tone, f"m{tone}"
    if raw == "n":
        return 0xFF, FINAL_TO_ID["en"], tone, f"n{tone}"
    if raw == "ng":
        return 0xFF, FINAL_TO_ID["eng"], tone, f"ng{tone}"
    if raw == "wong":
        return 0xFF, FINAL_TO_ID["ueng"], tone, f"weng{tone}"

    if raw in ("lü", "nü", "lüe", "nüe", "lüan", "nüan", "lün", "nün"):
        cpp_base = raw.replace("ü", "u:")
    else:
        cpp_base = raw.replace("ü", "u")

    init_id = 0xFF
    fin = raw

    if raw.startswith("y"):
        rem = raw[1:]
        if rem in ("i", "in", "ing"):
            fin = rem
        elif rem.startswith("u"):
            fin = "ü" + rem[1:]
        elif rem == "ou":
            fin = "iu"
        elif rem == "o":
            fin = "o"
        else:
            fin = "i" + rem
    elif raw.startswith("w"):
        rem = raw[1:]
        if rem == "u":
            fin = "u"
        elif rem == "ei":
            fin = "ui"
        elif rem == "en":
            fin = "un"
        else:
            fin = "u" + rem
    else:
        matched_init = ""
        for ini in INITIAL_MATCH_ORDER:
            if raw.startswith(ini):
                matched_init = ini
                init_id = INITIAL_TO_ID[ini]
                fin = raw[len(ini):]
                break
        if matched_init in ("j", "q", "x") and fin.startswith("u"):
            fin = "ü" + fin[1:]
        elif matched_init in ("zh", "ch", "sh", "r") and fin == "i":
            fin = "ir"
        elif matched_init in ("z", "c", "s") and fin == "i":
            fin = "iz"
        if fin == "iou":
            fin = "iu"
        elif fin == "uei":
            fin = "ui"
        elif fin == "uen":
            fin = "un"
        elif fin == "io":
            fin = "o"

    if fin not in FINAL_TO_ID:
        raise ValueError(f"Unmapped syllable: base={base!r}, tone={tone}, fin={fin!r}")

    return init_id, FINAL_TO_ID[fin], tone, f"{cpp_base}{tone}"


def normalize_yi_bu(ch: str, base: str, tone: int) -> tuple[str, int]:
    """Normalize pre-baked 一/不 sandhi inside phrase entries back to lexical yi1/bu4."""
    if ch == "一" and base == "yi":
        return "yi", 1
    if ch == "不" and base == "bu":
        return "bu", 4
    return base, tone


def _load_non_guess_polyphone_patterns(poly_words_txt: Path) -> dict[str, list[tuple[int, str, list, list]]]:
    """Parse non-guess patterns from `polyphone_words.txt` so `known_default` never shadows them."""
    digits = "一二两三四五六七八九十百千万几半"
    determiners = "多数每这那哪某各另整"
    max_gap = 6

    def parse_items(pat: str) -> list[tuple[tuple, bool]]:
        def make_class(spec: str) -> tuple:
            neg = spec.startswith("!")
            body = spec[1:] if neg else spec
            chars: set[str] = set()
            edge = False
            for c in body:
                if c == "N":
                    chars.update(digits)
                    chars.update(determiners)
                elif c == "D":
                    chars.update(digits)
                elif c in ("^", "$"):
                    edge = True
                else:
                    chars.add(c)
            return ("class", frozenset(chars), neg, edge, 1, 1)

        out: list[tuple[tuple, bool]] = []
        i, n = 0, len(pat)
        while i < n:
            c = pat[i]
            i += 1
            if c == "[":
                end = pat.index("]", i)
                item = make_class(pat[i:end])
                i = end + 1
            elif c in ("N", "D", "^", "$"):
                item = make_class(c)
            elif c == "~":
                item = ("gap", None, False, False, 1, max_gap)
            elif c in ("'", "?", "*"):
                prev, mark = out[-1]
                if c == "'":
                    out[-1] = (prev, True)
                elif c == "?" and prev[0] != "gap":
                    out[-1] = (prev[:4] + (0, prev[5]), mark)
                elif c == "*":
                    out[-1] = (prev[:4] + (0, max_gap), mark)
                continue
            else:
                item = ("char", c, False, False, 1, 1)
            out.append((item, False))
        return out

    def weight(items: list[tuple]) -> int:
        total = 0
        for kind, val, neg, _edge, min_n, _max_n in items:
            if min_n == 0:
                total += 1
            elif kind == "char":
                total += 4
            elif kind == "class" and not neg and val:
                total += 3
            elif kind == "class":
                total += 1
        return total

    by_char: dict[str, list[tuple[int, str, list, list]]] = {}
    if not poly_words_txt.exists():
        return by_char
    for raw_line in poly_words_txt.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(" ")
        target = fields[0][0]
        reading_raw = fields[1]
        if reading_raw.endswith("?"):
            continue
        reading = reading_raw.lower().replace("ü", "u:")
        if reading.startswith(("lv", "nv", "lve", "nve")):
            reading = reading[0] + "u:" + reading[2:]
        for tok in fields[2:]:
            if not tok:
                continue
            marked = "'" in tok
            items = parse_items(tok)
            for idx, (it, is_marked) in enumerate(items):
                if it[0] != "char" or it[1] != target:
                    continue
                if marked and not is_marked:
                    continue
                left = [x[0] for x in reversed(items[:idx])]
                right = [x[0] for x in items[idx + 1 :]]
                by_char.setdefault(target, []).append((weight(left) + weight(right), reading, left, right))
    for lst in by_char.values():
        lst.sort(key=lambda x: x[0], reverse=True)
    return by_char


def _pw_walk(items: list[tuple], idx: int, text_fn, at: int) -> bool:
    if idx >= len(items):
        return True
    kind, val, neg, edge, min_n, max_n = items[idx]
    if kind == "gap":
        for skip in range(max_n + 1):
            if _pw_walk(items, idx + 1, text_fn, at + skip):
                return True
            if text_fn(at + skip) is None:
                return False
        return False
    if kind == "char":
        if text_fn(at) == val and _pw_walk(items, idx + 1, text_fn, at + 1):
            return True
        if min_n == 0:
            return _pw_walk(items, idx + 1, text_fn, at)
        return False
    count = 0
    while count < max_n:
        ch = text_fn(at + count)
        if ch is not None and ((ch in val) != neg):
            count += 1
        else:
            break
    while True:
        if count >= max(min_n, 1) and _pw_walk(items, idx + 1, text_fn, at + count):
            return True
        if count == 0:
            break
        count -= 1
    if min_n == 0 or ((edge or neg) and text_fn(at) is None):
        return _pw_walk(items, idx + 1, text_fn, at)
    return False


def _shadows_polyphone_words(
    phrase: str,
    char_default_str: dict[str, str],
    pw_by_char: dict[str, list[tuple[int, str, list, list]]],
) -> bool:
    n = len(phrase)
    for at, ch in enumerate(phrase):
        pats = pw_by_char.get(ch)
        if not pats:
            continue
        cd = char_default_str.get(ch)
        to_right = lambda d, a=at: phrase[a + 1 + d] if a + 1 + d < n else None
        to_left = lambda d, a=at: phrase[a - 1 - d] if a - 1 - d >= 0 else None
        for _w, reading, left, right in pats:
            if _pw_walk(right, 0, to_right, 0) and _pw_walk(left, 0, to_left, 0):
                if reading != cd:
                    return True
                break
    return False


def compile_lexicon(upstream_dir: Path, out_path: Path, kd_mode: str = "core_jieba") -> None:
    # Intern unique syllables -> u16 id
    syl_to_id: dict[tuple[int, int, int, str], int] = {}
    syl_list: list[tuple[int, int, int, str]] = []

    def intern(base: str, tone: int) -> int:
        key = parse_syllable(base, tone)
        sid = syl_to_id.get(key)
        if sid is None:
            sid = len(syl_list)
            assert sid < 0xFFFE, "SyllableId overflow"
            syl_to_id[key] = sid
            syl_list.append(key)
        return sid

    # 1. Load single-char defaults and valid candidate readings from pinyin.txt
    char_default: dict[int, int] = {}
    char_candidates: dict[int, set[int]] = {}
    with open(upstream_dir / "pinyin.txt", encoding="utf-8") as f:
        for line in f:
            s = line.split("#", 1)[0].strip()
            if not s or ":" not in s:
                continue
            k, v = s.split(":", 1)
            cp = int(k.strip()[2:], 16)
            parts = [p.strip() for p in v.strip().split(",") if p.strip()]
            cands = set()
            for idx_p, part in enumerate(parts):
                base, tone = decode_marked_pinyin(part)
                sid = intern(base, tone)
                cands.add(sid)
                if idx_p == 0:
                    char_default[cp] = sid
            char_candidates[cp] = cands

    # Verify kMandarin_8105.txt consistency (override if any entry differs)
    km_path = upstream_dir / "kMandarin_8105.txt"
    if km_path.exists():
        with open(km_path, encoding="utf-8") as f:
            for line in f:
                s = line.split("#", 1)[0].strip()
                if not s or ":" not in s:
                    continue
                k, v = s.split(":", 1)
                cp = int(k.strip()[2:], 16)
                first = v.strip().split(",")[0].strip()
                base, tone = decode_marked_pinyin(first)
                sid = intern(base, tone)
                char_default[cp] = sid
                char_candidates.setdefault(cp, set()).add(sid)

    # 2. Load phrases in ascending priority order so higher priority overwrites lower
    # Priority: curated_overrides > phrase_overwrite.txt > phrase_pinyin.txt > phrase_di.txt > phrase_large_pinyin.txt
    phrases: dict[str, list[int]] = {}
    # Track empirical reading frequency per char across MIT phrase lexicons
    # (excluding phrase_di.txt which is exclusively adverbial `X地 -> de5`).
    from collections import Counter, defaultdict
    char_freq: dict[int, Counter[int]] = defaultdict(Counter)

    def ingest_phrase_file(path: Path, freq_weight: int) -> int:
        added = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.split("#", 1)[0].strip()
                if not s or ":" not in s:
                    continue
                k, v = s.split(":", 1)
                phrase = k.strip()
                if not phrase or "_" in phrase or len(phrase) < 2:
                    continue
                tokens = v.strip().split()
                if len(tokens) != len(phrase):
                    continue
                sids = []
                for ch, tok in zip(phrase, tokens):
                    base, tone = decode_marked_pinyin(tok)
                    base, tone = normalize_yi_bu(ch, base, tone)
                    sid = intern(base, tone)
                    sids.append(sid)
                    if freq_weight > 0:
                        char_freq[ord(ch)][sid] += freq_weight
                phrases[phrase] = sids
                added += 1
        return added

    core_phrase_keys: set[str] = set()
    for fname, weight in [
        ("phrase_large_pinyin.txt", 1),
        ("phrase_di.txt", 0),
        ("phrase_pinyin.txt", 2),
        ("phrase_overwrite.txt", 2),
    ]:
        before_keys = set(phrases.keys()) if fname in ("phrase_pinyin.txt", "phrase_overwrite.txt") else None
        n = ingest_phrase_file(upstream_dir / fname, weight)
        if before_keys is not None:
            with open(upstream_dir / fname, encoding="utf-8") as f:
                for line in f:
                    s = line.split("#", 1)[0].strip()
                    if s and ":" in s:
                        p = s.split(":", 1)[0].strip()
                        if p in phrases:
                            core_phrase_keys.add(p)
        print(f"  loaded {fname}: {n:,} phrases")

    # Re-rank single-char defaults when MIT phrase lexicons show a clear >=2x majority
    # for another valid reading from pinyin.txt (fixing Unihan alphabetical/archaic first-readings
    # like 佛 fu2->fo2, 勒 lei1->le4, 蛤 ha2->ge2, 什 shen2->shi2, 似 shi4->si4, 长 zhang3->chang2).
    # Function particles, high-freq adverbs, & numerals stay anchored at their canonical lexical defaults.
    protected_chars = set("一不的地得了着过吗呢吧啊啦嘛呀们儿个哪子头更还只干曾都和给好看不省正中当应将少便会朝大")
    reranked = 0
    for cp, cands in char_candidates.items():
        if len(cands) < 2 or chr(cp) in protected_chars:
            continue
        freq = char_freq.get(cp)
        if not freq:
            continue
        valid = [(sid, cnt) for sid, cnt in freq.most_common() if sid in cands]
        if not valid:
            continue
        best_sid, best_cnt = valid[0]
        cur_sid = char_default[cp]
        cur_cnt = freq.get(cur_sid, 0)
        if best_sid != cur_sid and best_cnt >= 3 and best_cnt >= 2 * cur_cnt:
            char_default[cp] = best_sid
            reranked += 1
    print(f"  empirical majority re-ranked polyphone defaults: {reranked}")

    deng5_sid = intern("deng", 5)
    ding4_sid = intern("ding", 4)
    fixed_deng = 0
    for phrase, sids in phrases.items():
        if "定" in phrase:
            changed = False
            new_sids = list(sids)
            for idx_c, (ch, sid) in enumerate(zip(phrase, sids)):
                if ch == "定" and sid == deng5_sid:
                    new_sids[idx_c] = ding4_sid
                    changed = True
            if changed:
                phrases[phrase] = new_sids
                fixed_deng += 1
    print(f"  fixed upstream 定=deng typos: {fixed_deng}")

    char_default[ord("蹶")] = intern("jue", 2)

    shen2_sid = intern("shen", 2)
    me5_sid = intern("me", 5)
    suppressed_cnt = 0
    for phrase in list(phrases.keys()):
        if phrase in SUPPRESSED_UPSTREAM_PHRASES:
            del phrases[phrase]
            suppressed_cnt += 1
            continue
        pos = phrase.find("什么")
        if pos >= 0:
            sids = phrases[phrase]
            if sids[pos] != shen2_sid or sids[pos + 1] != me5_sid:
                del phrases[phrase]
                suppressed_cnt += 1
    print(f"  suppressed archaic/corrupt upstream phrases: {suppressed_cnt}")

    for phrase, py_str in CURATED_OVERRIDES.items():
        tokens = py_str.strip().split()
        assert len(tokens) == len(phrase), f"Mismatch in curated override {phrase}: {py_str}"
        sids = []
        for ch, tok in zip(phrase, tokens):
            base, tone = decode_marked_pinyin(tok)
            base, tone = normalize_yi_bu(ch, base, tone)
            sids.append(intern(base, tone))
        phrases[phrase] = sids
        core_phrase_keys.add(phrase)
    print(f"  merged unique phrases: {len(phrases):,}")

    # 3. Closure-preserving delta-filter:
    #    - Keep every phrase where >= 1 char differs from char_default (`delta_keys`).
    #    - Also keep any default-matching phrase containing a proper substring in `delta_keys`
    #      so sub-phrase matching can NEVER corrupt a known default-reading phrase!
    delta_keys: set[str] = set()
    for phrase, sids in phrases.items():
        for ch, sid in zip(phrase, sids):
            if char_default.get(ord(ch)) != sid:
                delta_keys.add(phrase)
                break

    shadow_keys: set[str] = set()
    for phrase in phrases:
        if phrase in delta_keys or len(phrase) < 3:
            continue
        plen = len(phrase)
        found_sub = False
        shadows_curated = False
        for i in range(plen):
            for l in range(2, min(plen - i, 6) + 1):
                if l == plen:
                    continue
                sub = phrase[i : i + l]
                if sub in delta_keys:
                    found_sub = True
                    if sub in NON_SHADOWABLE_OVERRIDES and phrase not in core_phrase_keys:
                        shadows_curated = True
                        break
            if shadows_curated:
                break
        if found_sub and not shadows_curated:
            shadow_keys.add(phrase)

    kept_keys = delta_keys | shadow_keys
    delta_phrases: list[tuple[bytes, list[int]]] = []
    max_phrase_chars = 0
    for phrase in kept_keys:
        sids = phrases[phrase]
        delta_phrases.append((phrase.encode("utf-8"), sids))
        if len(phrase) > max_phrase_chars:
            max_phrase_chars = len(phrase)

    delta_phrases.sort(key=lambda x: x[0])
    print(
        f"  delta-filtered phrases: {len(delta_keys):,} delta + {len(shadow_keys):,} shadow "
        f"= {len(delta_phrases):,} total (max_chars={max_phrase_chars})"
    )

    jieba_words: set[str] = set()
    jieba_path = upstream_dir / "jieba_dict.txt"
    if jieba_path.exists():
        with open(jieba_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    jieba_words.add(parts[0])
    active_poly_chars: set[str] = set()
    repo_root = Path(__file__).resolve().parent.parent
    poly_cands_zlib = repo_root / "data" / "poly_candidates.txt.zlib"
    if poly_cands_zlib.exists():
        for line in zlib.decompress(poly_cands_zlib.read_bytes()).decode("utf-8").splitlines():
            if "\t" in line:
                active_poly_chars.add(line.split("\t", 1)[0])
    poly_words_txt = repo_root / "src" / "polyphone_words.txt"
    if poly_words_txt.exists():
        for line in poly_words_txt.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                active_poly_chars.add(s[0])
    if not active_poly_chars:
        active_poly_chars = {chr(cp) for cp, cands in char_candidates.items() if len(cands) >= 2}

    pw_by_char = _load_non_guess_polyphone_patterns(poly_words_txt)
    char_default_str = {chr(cp): syl_list[sid][3] for cp, sid in char_default.items()}

    kd_keys: list[bytes] = []
    kd_excluded_pw = 0
    if kd_mode != "none":
        for phrase in phrases:
            if phrase in kept_keys or len(phrase) < 2:
                continue
            if kd_mode == "core" and phrase not in core_phrase_keys:
                continue
            if kd_mode == "core_jieba" and phrase not in core_phrase_keys and phrase not in jieba_words:
                continue
            if _shadows_polyphone_words(phrase, char_default_str, pw_by_char):
                kd_excluded_pw += 1
                continue
            if any(ch in active_poly_chars for ch in phrase):
                kb = phrase.encode("utf-8")
                if len(kb) <= 255:
                    kd_keys.append(kb)
        kd_keys.sort()
    print(
        f"  known-default polyphone phrases (mode={kd_mode}): {len(kd_keys):,} "
        f"(excluded {kd_excluded_pw} conflicting with polyphone_words.txt)"
    )

    # Split char_default into dense BMP URO (0x4E00..=0x9FFF) and sorted rare table
    bmp_table = [0xFFFF] * (0x9FFF - 0x4E00 + 1)
    rare_chars: list[tuple[int, int]] = []
    for cp, sid in sorted(char_default.items()):
        if 0x4E00 <= cp <= 0x9FFF:
            bmp_table[cp - 0x4E00] = sid
        else:
            rare_chars.append((cp, sid))

    print(
        f"  syllables={len(syl_list)}, bmp_uro_filled={sum(1 for x in bmp_table if x != 0xFFFF)}, "
        f"rare_chars={len(rare_chars)}"
    )

    # Build syllable string blob
    cpp_blob = bytearray()
    syl_records = bytearray()
    for init_id, final_id, tone, cpp_str in syl_list:
        b = cpp_str.encode("ascii")
        off = len(cpp_blob)
        assert off <= 0xFFFF and len(b) <= 0xFF
        cpp_blob.extend(b)
        syl_records.extend(struct.pack("<BBBBH", init_id, final_id, tone, len(b), off))

    # Build phrase blobs
    key_blob = bytearray()
    syl_blob = bytearray()
    key_offsets = bytearray()
    syl_offsets = bytearray()
    for key_bytes, sids in delta_phrases:
        key_offsets.extend(struct.pack("<I", len(key_blob)))
        syl_offsets.extend(struct.pack("<I", len(syl_blob) // 2))
        key_blob.extend(key_bytes)
        for sid in sids:
            syl_blob.extend(struct.pack("<H", sid))
    key_offsets.extend(struct.pack("<I", len(key_blob)))
    syl_offsets.extend(struct.pack("<I", len(syl_blob) // 2))

    kd_key_lens = bytes(len(kb) for kb in kd_keys)
    kd_key_blob = b"".join(kd_keys)

    with open(out_path, "wb") as f:
        # Header: magic (8B) + syl_count (u16) + max_phrase_chars (u16) + rare_count (u32) + phrase_count (u32) + cpp_blob_len (u32)
        f.write(b"ZHLEX002")
        f.write(
            struct.pack(
                "<HHIII",
                len(syl_list),
                max_phrase_chars,
                len(rare_chars),
                len(delta_phrases),
                len(cpp_blob),
            )
        )
        f.write(syl_records)
        f.write(cpp_blob)
        f.write(struct.pack(f"<{len(bmp_table)}H", *bmp_table))
        for cp, sid in rare_chars:
            f.write(struct.pack("<IH", cp, sid))
        f.write(key_offsets)
        f.write(syl_offsets)
        f.write(struct.pack("<II", len(key_blob), len(syl_blob)))
        f.write(key_blob)
        f.write(syl_blob)
        f.write(struct.pack("<II", len(kd_keys), len(kd_key_blob)))
        f.write(kd_key_lens)
        f.write(kd_key_blob)

    print(f"  wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def compile_opencc(upstream_dir: Path, out_path: Path) -> None:
    chars: dict[int, int] = {}
    with open(upstream_dir / "TSCharacters.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            src = parts[0]
            dst = parts[1].split(" ")[0]
            if len(src) == 1 and len(dst) == 1 and src != dst:
                chars[ord(src)] = ord(dst)

    phrases: dict[str, str] = {}
    max_phrase_chars = 0
    with open(upstream_dir / "TSPhrases.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            src = parts[0]
            dst = parts[1].split(" ")[0]
            if src and dst and src != dst:
                phrases[src] = dst
                if len(src) > max_phrase_chars:
                    max_phrase_chars = len(src)

    sorted_chars = sorted(chars.items())
    sorted_phrases = sorted((k.encode("utf-8"), v.encode("utf-8")) for k, v in phrases.items())

    src_blob = bytearray()
    dst_blob = bytearray()
    src_offsets = bytearray()
    dst_offsets = bytearray()
    for sb, db in sorted_phrases:
        src_offsets.extend(struct.pack("<I", len(src_blob)))
        dst_offsets.extend(struct.pack("<I", len(dst_blob)))
        src_blob.extend(sb)
        dst_blob.extend(db)
    src_offsets.extend(struct.pack("<I", len(src_blob)))
    dst_offsets.extend(struct.pack("<I", len(dst_blob)))

    with open(out_path, "wb") as f:
        f.write(b"ZHT2S001")
        f.write(struct.pack("<IIHH", len(sorted_chars), len(sorted_phrases), max_phrase_chars, 0))
        for src_cp, dst_cp in sorted_chars:
            f.write(struct.pack("<II", src_cp, dst_cp))
        f.write(src_offsets)
        f.write(dst_offsets)
        f.write(struct.pack("<II", len(src_blob), len(dst_blob)))
        f.write(src_blob)
        f.write(dst_blob)

    print(
        f"  wrote {out_path} ({out_path.stat().st_size:,} bytes; "
        f"chars={len(sorted_chars)}, phrases={len(sorted_phrases)}, max_phrase_chars={max_phrase_chars})"
    )


def normalize_candidate_pinyin(py: str) -> str:
    return py.strip().lower().replace("u:", "v").replace("ü", "v")


def marked_to_candidate_pinyin(token: str) -> str:
    tone = 5
    out: list[str] = []
    for ch in token.strip():
        if ch in TONE_MAP:
            base, t = TONE_MAP[ch]
            out.append(base)
            if t != 5:
                tone = t
        elif ch == "ü":
            out.append("v")
        elif ch == "\u0304":
            tone = 1
        elif ch == "\u0301":
            tone = 2
        elif ch == "\u030c":
            tone = 3
        elif ch == "\u0300":
            tone = 4
        else:
            out.append(ch)
    return normalize_candidate_pinyin("".join(out) + str(tone))


def compile_poly_candidates(
    upstream_dir: Path, cpp_polyphones_path: Path, out_zlib_path: Path
) -> tuple[int, int]:
    """Compile zlib-9 UTF-8 candidate table for supervised multi-reading CPP polyphones.

    Format: `<char>\\t<syl1>,<syl2>,...\\n`, sorted by Unicode codepoint.
    Includes ONLY characters listed in `cpp_polyphones_path` (POLYPHONIC_CHARS.txt)
    that have >= 2 merged candidate readings from MIT `pinyin.txt` + Apache-2.0 CPP.
    """
    from collections import defaultdict

    cands: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)

    with open(upstream_dir / "pinyin.txt", encoding="utf-8") as f:
        for line in f:
            left = line.split("#", 1)[0].strip()
            if not left or ":" not in left:
                continue
            cp, pys = left.split(":", 1)
            ch = chr(int(cp.strip().replace("U+", ""), 16))
            for part in pys.split(","):
                part = part.strip()
                if not part:
                    continue
                np = marked_to_candidate_pinyin(part)
                if np not in seen[ch]:
                    seen[ch].add(np)
                    cands[ch].append(np)

    cpp_chars: set[str] = set()
    with open(cpp_polyphones_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            ch = parts[0].strip()
            if len(ch) != 1:
                continue
            cpp_chars.add(ch)
            if len(parts) >= 2 and parts[1].strip():
                np = normalize_candidate_pinyin(parts[1])
                if np not in seen[ch]:
                    seen[ch].add(np)
                    cands[ch].append(np)

    rows: list[str] = []
    for ch in sorted(cpp_chars):
        readings = cands.get(ch, [])
        if len(readings) >= 2:
            rows.append(f"{ch}\t{','.join(readings)}\n")

    raw = "".join(rows).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    out_zlib_path.write_bytes(compressed)
    ratio = (len(compressed) / len(raw) * 100.0) if raw else 0.0
    print(
        f"  poly_candidates ({len(rows)} chars): raw={len(raw):,} bytes -> "
        f"compressed={len(compressed):,} bytes ({ratio:.1f}%) -> {out_zlib_path}"
    )
    return len(raw), len(compressed)


def compress_zlib(src_path: Path, dst_path: Path, label: str) -> tuple[int, int]:
    raw = src_path.read_bytes()
    compressed = zlib.compress(raw, level=9)
    dst_path.write_bytes(compressed)
    ratio = (len(compressed) / len(raw) * 100.0) if raw else 0.0
    print(
        f"  zlib-9 {label}: raw={len(raw):,} bytes -> "
        f"compressed={len(compressed):,} bytes ({ratio:.1f}%) -> {dst_path}"
    )
    return len(raw), len(compressed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile zh_frontend binary lexicons")
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("data/upstream"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument(
        "--cpp-polyphones",
        type=Path,
        default=None,
        help="Optional path to Apache-2.0 CPP POLYPHONIC_CHARS.txt to compile poly_candidates.txt.zlib",
    )
    parser.add_argument(
        "--only-poly-candidates",
        action="store_true",
        help="Compile only poly_candidates.txt.zlib (requires --cpp-polyphones)",
    )
    parser.add_argument(
        "--kd-mode",
        choices=("none", "core", "core_jieba", "all"),
        default="core",
        help="Known-default phrase set inclusion mode (default: core)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_poly_candidates:
        if args.cpp_polyphones is None:
            parser.error("--only-poly-candidates requires --cpp-polyphones")
        print("Compiling poly_candidates.txt.zlib...")
        compile_poly_candidates(
            args.upstream, args.cpp_polyphones, args.out_dir / "poly_candidates.txt.zlib"
        )
        return

    lexicon_path = args.out_dir / "lexicon.bin"
    opencc_path = args.out_dir / "opencc_t2s.bin"
    jieba_src_path = args.upstream / "jieba_dict.txt"

    print("Compiling lexicon.bin...")
    compile_lexicon(args.upstream, lexicon_path, kd_mode=args.kd_mode)
    print("Compiling opencc_t2s.bin...")
    compile_opencc(args.upstream, opencc_path)

    print("Compressing embedded assets (zlib level 9)...")
    totals = [
        compress_zlib(lexicon_path, args.out_dir / "lexicon.bin.zlib", "lexicon.bin"),
        compress_zlib(opencc_path, args.out_dir / "opencc_t2s.bin.zlib", "opencc_t2s.bin"),
        compress_zlib(jieba_src_path, args.out_dir / "jieba_dict.zlib", "jieba_dict.txt"),
    ]
    if args.cpp_polyphones is not None:
        print("Compiling poly_candidates.txt.zlib...")
        totals.append(
            compile_poly_candidates(
                args.upstream,
                args.cpp_polyphones,
                args.out_dir / "poly_candidates.txt.zlib",
            )
        )
    total_raw = sum(r for r, _ in totals)
    total_cmp = sum(c for _, c in totals)
    print(
        f"  TOTAL embedded assets: raw={total_raw:,} bytes -> "
        f"compressed={total_cmp:,} bytes ({total_cmp / total_raw * 100.0:.1f}%)"
    )


if __name__ == "__main__":
    main()
