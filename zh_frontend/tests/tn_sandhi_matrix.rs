use std::collections::HashSet;

use zh_frontend::ZhFrontend;

fn py(fe: &ZhFrontend, text: &str) -> Vec<String> {
    fe.frontend(text).pinyin
}

/// Full Cartesian TN × right-context tone matrix across all 5 Mandarin tones + neutral-lex4 + clause-end.
#[test]
fn tn_times_right_context_tone_matrix() {
    let fe = ZhFrontend::new();

    // (tn_token, expected_isolated_pinyin)
    let tn_cases: &[(&str, &[&str])] = &[
        // Fractions
        ("1/4", &["si4", "fen1", "zhi1", "yi1"]),
        ("3/4", &["si4", "fen1", "zhi1", "san1"]),
        ("1/100", &["yi4", "bai3", "fen1", "zhi1", "yi1"]),
        ("1/1", &["yi1", "fen1", "zhi1", "yi1"]),
        ("100/100", &["yi4", "bai3", "fen1", "zhi1", "yi4", "bai3"]),
        ("101/4", &["si4", "fen1", "zhi1", "yi4", "bai3", "ling2", "yi1"]),
        ("-1/4", &["fu4", "si4", "fen1", "zhi1", "yi1"]),
        // Percentages
        ("1%", &["bai3", "fen1", "zhi1", "yi1"]),
        ("1.5%", &["bai3", "fen1", "zhi1", "yi1", "dian3", "wu3"]),
        ("11%", &["bai3", "fen1", "zhi1", "shi2", "yi1"]),
        ("100%", &["bai3", "fen1", "zhi1", "yi4", "bai3"]),
        ("123%", &["bai3", "fen1", "zhi1", "yi4", "bai3", "er4", "shi2", "san1"]),
        ("1000%", &["bai3", "fen1", "zhi1", "yi4", "qian1"]),
        ("10000%", &["bai3", "fen1", "zhi1", "yi2", "wan4"]),
        ("-1%", &["fu4", "bai3", "fen1", "zhi1", "yi1"]),
        // Decimals
        ("0.5", &["ling2", "dian3", "wu3"]),
        ("1.0", &["yi1", "dian3", "ling2"]),
        ("1.5", &["yi1", "dian3", "wu3"]),
        ("11.5", &["shi2", "yi1", "dian3", "wu3"]),
        ("100.5", &["yi4", "bai2", "dian3", "wu3"]),
        ("-1.5", &["fu4", "yi1", "dian3", "wu3"]),
        // Clock times
        ("01:00", &["yi1", "dian2", "zheng3"]),
        ("01:05", &["yi1", "dian3", "ling2", "wu3", "fen1"]),
        ("01:30", &["yi1", "dian3", "san1", "shi2", "fen1"]),
        ("11:01", &["shi2", "yi1", "dian3", "ling2", "yi1", "fen1"]),
        ("14:01", &["shi2", "si4", "dian3", "ling2", "yi1", "fen1"]),
        ("14:30:05", &["shi2", "si4", "dian3", "san1", "shi2", "fen1", "ling2", "wu2", "miao3"]),
        // Ratios
        ("1:2", &["yi1", "bi3", "er4"]),
        ("4:1", &["si4", "bi3", "yi1"]),
        ("1:1", &["yi1", "bi3", "yi1"]),
        ("100:1", &["yi4", "bai2", "bi3", "yi1"]),
        ("1:100", &["yi1", "bi3", "yi4", "bai3"]),
        // Dates
        ("2026-01-01", &["er4", "ling2", "er4", "liu4", "nian2", "yi1", "yue4", "yi1", "ri4"]),
        ("2026/1/4", &["er4", "ling2", "er4", "liu4", "nian2", "yi1", "yue4", "si4", "ri4"]),
        // Currency (quantifier bare-1 and trimmed-zero $1.0/¥1.00 sandhi to yi4; decimal ¥1.50 keeps yi1)
        ("¥1.50", &["yi1", "dian3", "wu3", "yuan2"]),
        ("$1.0", &["yi4", "mei3", "yuan2"]),
        ("¥1.00", &["yi4", "yuan2"]),
        ("€100", &["yi4", "bai3", "ou1", "yuan2"]),
        ("-¥1", &["fu4", "yi4", "yuan2"]),
        ("¥1", &["yi4", "yuan2"]),
        // Temperature (1℃ quantifier sandhis to yi2 before tone-4 摄; decimals keep yi1)
        ("-1.5℃", &["ling2", "xia4", "yi1", "dian3", "wu3", "she4", "shi4", "du4"]),
        ("1.0°C", &["yi1", "dian3", "ling2", "she4", "shi4", "du4"]),
        ("1℃", &["yi2", "she4", "shi4", "du4"]),
        // Units (1km/1GB quantifiers sandhi to yi4; 1.5GB decimal keeps yi1; 5g vs 5G case-sensitive)
        ("1km", &["yi4", "qian1", "mi3"]),
        ("1GB", &["yi4", "ji2", "zi4", "jie2"]),
        ("1.5GB", &["yi1", "dian3", "wu3", "ji2", "zi4", "jie2"]),
        ("100km/h", &["yi4", "bai3", "qian1", "mi2", "mei2", "xiao3", "shi2"]),
        ("5g", &["wu3", "ke4"]),
        ("5G", &["wu3", "ji4"]),
        // Phone / serial (no_sandhi + yao1)
        ("13800138000", &["yao1", "san1", "ba1", "ling2", "ling2", "yao1", "san1", "ba1", "ling2", "ling2", "ling2"]),
        ("010-12345678", &["ling2", "yao1", "ling2", "yao1", "er4", "san1", "si4", "wu3", "liu4", "qi1", "ba1"]),
    ];

    // All 5 tones (1=吃, 2=来, 3=买, 4=去, 5=的) + neutral-lex4 (个苹果) + multi-char tone-4 (部分) + clause-end
    let right_contexts: &[(&str, bool)] = &[
        ("", false),
        ("吃", false),
        ("来", false),
        ("买", true), // tone-3 onset may trigger cross-word 3-3 sandhi on a non-yi trailing tone-3 syllable
        ("去", false),
        ("的", false),
        ("个苹果", false),
        ("部分", false),
    ];

    for &(tok, want_base) in tn_cases {
        let isolated = py(&fe, tok);
        assert_eq!(isolated, want_base, "isolated TN output mismatch for {tok:?}");

        for &(ctx, ctx_starts_tone3) in right_contexts {
            let input = format!("{tok}{ctx}");
            let got = py(&fe, &input);
            assert!(
                got.len() >= want_base.len(),
                "prefix truncated for {input:?}: got={got:?}"
            );
            let prefix = &got[..want_base.len()];
            for (i, (&exp, act)) in want_base.iter().zip(prefix.iter()).enumerate() {
                if exp == act {
                    continue;
                }
                // The ONLY legal boundary difference is cross-word 3-3 sandhi on a non-yi/non-yao
                // final syllable when right context starts with tone 3 (e.g. 0.5买: wu3 -> wu2,
                // 100%买: bai3 -> bai2, 1km买: mi3 -> mi2).
                let is_last = i + 1 == want_base.len();
                let is_legal_33_boundary = ctx_starts_tone3
                    && is_last
                    && !exp.starts_with("yi")
                    && !exp.starts_with("yao")
                    && exp.ends_with('3')
                    && act.ends_with('2')
                    && &exp[..exp.len() - 1] == &act[..act.len() - 1];
                assert!(
                    is_legal_33_boundary,
                    "TN×context violation for input={input:?} at syl[{i}]: expected {exp:?}, got {act:?} (full={got:?})"
                );
            }
        }
    }
}

#[test]
fn bare_one_fractions_and_percents_keep_yi1_even_before_place_value_words() {
    let fe = ZhFrontend::new();
    let tokens = ["1/4", "-1/4", "1%", "-1%", "1/100", "1/1"];
    let place_value_suffixes = ["百姓", "千万别买", "万一", "亿万", "兆头"];
    for tok in tokens {
        let base = py(&fe, tok);
        assert_eq!(base.last().map(String::as_str), Some("yi1"), "base for {tok:?}");
        for suf in place_value_suffixes {
            let input = format!("{tok}{suf}");
            let got = py(&fe, &input);
            assert_eq!(
                &got[..base.len()],
                &base[..],
                "bare-1 fraction/percent mutated before place-value word in {input:?}: {got:?}"
            );
        }
    }
}

#[test]
fn bu_sandhi_observes_post_yi_sandhi_and_neutral_constructions() {
    let fe = ZhFrontend::new();
    let cases = [
        ("不一般", &["bu2", "yi4", "ban1"][..]),
        ("不一样", &["bu4", "yi2", "yang4"][..]),
        ("不一", &["bu4", "yi1"][..]),
        ("不吃", &["bu4", "chi1"][..]),
        ("不来", &["bu4", "lai2"][..]),
        ("不买", &["bu4", "mai3"][..]),
        ("不去", &["bu2", "qu4"][..]),
        ("是不是", &["shi4", "bu5", "shi4"][..]),
        ("看不见", &["kan4", "bu5", "jian4"][..]),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn z3_discovered_polyphone_bugs_stay_fixed() {
    let fe = ZhFrontend::new();
    let cases = [
        ("任主任", &["ren2", "zhu3", "ren4"][..]),
        ("守将将撤离", &["shou3", "jiang4", "jiang1", "che4", "li2"][..]),
        ("数量一量", &["shu4", "liang4", "yi2", "liang4"][..]),
        ("头发长长了", &["tou2", "fa4", "zhang3", "chang2", "le5"][..]),
        ("落在屋上", &["luo4", "zai4", "wu1", "shang5"][..]),
        ("落在屋里", &["la4", "zai4", "wu1", "li5"][..]),
        ("背着大家", &["bei4", "zhe5", "da4", "jia1"][..]),
        ("背着大包", &["bei1", "zhe5", "da4", "bao1"][..]),
        ("女将军", &["nu:3", "jiang1", "jun1"][..]),
        ("肾脏病", &["shen4", "zang4", "bing4"][..]),
        ("空降兵", &["kong1", "jiang4", "bing1"][..]),
        ("开发型", &["kai1", "fa1", "xing2"][..]),
        ("隐藏式", &["yin3", "cang2", "shi4"][..]),
        ("埋藏地", &["mai2", "cang2", "di4"][..]),
        ("拐角儿", &["guai2", "jiao3", "er5"][..]),
        ("长卷发", &["chang2", "juan3", "fa4"][..]),
        ("领教过", &["ling3", "jiao4", "guo4"][..]),
        ("老相识", &["lao3", "xiang1", "shi2"][..]),
        ("排长龙", &["pai2", "chang2", "long2"][..]),
        ("冷杉木", &["leng3", "shan1", "mu4"][..]),
        ("分散剂", &["fen1", "san4", "ji4"][..]),
        ("房间隔", &["fang2", "jian1", "ge2"][..]),
        ("大量出", &["da4", "liang4", "chu1"][..]),
        ("少量出", &["shao3", "liang4", "chu1"][..]),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

/// Count literal occurrences of `target` outside `[...]` character classes.
fn count_literal_target_occurrences(pattern: &str, target: char) -> usize {
    let mut count = 0usize;
    let mut in_class = false;
    for ch in pattern.chars() {
        match ch {
            '[' => in_class = true,
            ']' => in_class = false,
            _ if in_class => {}
            'N' | 'D' | '^' | '$' | '~' | '\'' | '?' | '*' => {}
            c if c == target => count += 1,
            _ => {}
        }
    }
    count
}

const AUDITED_SAME_READING_MULTI_OCCURRENCE: &[(char, &str, &str)] = &[
    ('为', "wei2", "为所欲为"), ('了', "le5", "知了知了"), ('了', "liao3", "一了百了"),
    ('了', "liao3", "不了了之"), ('了', "liao3", "不甚了了"), ('了', "liao3", "小时了了"),
    ('仆', "pu2", "风尘仆仆"), ('仔', "zi3", "仔仔细细"), ('任', "ren4", "任劳任怨"),
    ('伯', "bo2", "伯伯"), ('便', "pian2", "大腹便便"), ('倒', "dao3", "倒买倒卖"),
    ('倒', "dao3", "倒倒班"), ('兴', "xing4", "高高兴兴"), ('冲', "chong1", "兴冲冲"),
    ('冲', "chong1", "怒气冲冲"), ('冲', "chong1", "气冲冲"), ('切', "qie4", "切切"),
    ('切', "qie4", "真真切切"), ('刹', "sha1", "刹一刹"), ('单', "dan1", "单单"),
    ('卷', "juan3", "卷卷的"), ('吁', "xu1", "吁吁"), ('吁', "xu1", "气喘吁吁"),
    ('吐', "tu3", "吞吞吐吐"), ('吧', "ba1", "吧嗒吧嗒"), ('咋', "zha1", "咋咋呼呼"),
    ('和', "huo5", "暖暖和和"), ('和', "huo5", "热热和和"), ('和', "huo5", "软软和和"),
    ('咯', "ge1", "咯吱咯吱"), ('咯', "ge1", "咯咯"), ('咯', "ge1", "咯咯哒"),
    ('咯', "ge1", "咯咯笑"), ('咳', "hai1", "^咳咳[$我你你别这]?哎"), ('咳', "ke2", "咳咳"),
    ('咳', "ke2", "咳咳咳"), ('咽', "yan4", "吞吞咽咽"), ('咽', "ye4", "呜呜咽咽"),
    ('咽', "ye4", "哽哽咽咽"), ('咽', "ye4", "抽抽咽咽"), ('哄', "hong1", "乱乱哄哄"),
    ('哄', "hong1", "乱哄哄"), ('哄', "hong1", "暖哄哄"), ('哄', "hong1", "热哄哄"),
    ('哄', "hong1", "臭哄哄"), ('哄', "hong1", "闹哄哄"), ('哄', "hong1", "闹闹哄哄"),
    ('哈', "ha1", "哈哈"), ('哈', "ha1", "笑哈哈"), ('哗', "hua1", "哗哗"),
    ('哗', "hua1", "哗哗啦啦"), ('唠', "lao2", "唠唠叨叨"), ('唠', "lao4", "唠一唠"),
    ('啦', "la1", "呼啦啦"), ('啦', "la1", "哇啦哇啦"), ('啦', "la1", "哗哗啦啦"),
    ('啦', "la1", "哗啦啦"), ('啦', "la1", "哩哩啦啦"), ('啦', "la1", "啦啦操"),
    ('啦', "la1", "啦啦队"), ('喷', "pen1", "香喷喷"), ('喷', "pen4", "喷喷香"),
    ('喷', "pen4", "喷香喷香"), ('圈', "quan1", "圈圈"), ('地', "di4", "地地道道"),
    ('场', "chang2", "场场[雨雪风战]"), ('场', "chang3", "N场~主场"), ('场', "chang3", "N场~客场"),
    ('处', "chu4", "处处"), ('处', "chu4", "处处长"), ('奄', "yan3", "奄奄一息"),
    ('奄', "yan3", "气息奄奄"), ('好', "hao3", "好好学"), ('好', "hao4", "好酒好色"),
    ('将', "jiang1", "将信将疑"), ('少', "shao4", "少男少女"), ('少', "shao4", "老老少少"),
    ('尽', "jin4", "尽善尽美"), ('干', "gan1", "干不干净"), ('干', "gan1", "干干净净"),
    ('干', "gan1", "干干的"), ('干', "gan4", "说干就干"), ('应', "ying4", "应[$我他她]不应"),
    ('强', "qiang3", "勉勉强强"), ('强', "qiang3", "强买强卖"), ('当', "dang1", "叮叮当当"),
    ('当', "dang4", "稳稳当当"), ('悄', "qiao1", "悄悄"), ('悄', "qiao1", "悄悄地"),
    ('悄', "qiao1", "悄悄话"), ('悄', "qiao1", "静悄悄"), ('悄', "qiao1", "静悄悄的"),
    ('悄', "qiao3", "悄悄然"), ('扇', "shan1", "扇一扇"), ('扇', "shan1", "扇来扇去"),
    ('扎', "zha1", "扎扎实实"), ('折', "zhe1", "折来折去"), ('折', "zhe2", "朝折暮折"),
    ('担', "dan4", "担担面"), ('挑', "tiao1", "挑挑拣拣"), ('挑', "tiao1", "挑来挑去"),
    ('挑', "tiao3", "挑了挑眉"), ('挨', "ai1", "挨家挨户"), ('挨', "ai1", "挨挨挤挤"),
    ('挨', "ai1", "挨门挨户"), ('搂', "lou3", "搂搂抱抱"), ('撇', "pie3", "撇了撇嘴"),
    ('撇', "pie3", "撇撇嘴"), ('教', "jiao1", "教教"), ('教', "jiao4", "教育教学"),
    ('散', "san3", "松松散散"), ('散', "san3", "零零散散"), ('数', "shu3", "数一数"),
    ('数', "shu3", "数一数二"), ('数', "shu3", "数不胜数"), ('数', "shu3", "数也数不[清完]"),
    ('数', "shu3", "数都数不[清完]"), ('斗', "dou4", "斗智斗勇"), ('旋', "xuan4", "旋吃旋做"),
    ('晃', "huang3", "亮晃晃"), ('晃', "huang3", "明晃晃"), ('晃', "huang3", "白晃晃"),
    ('晃', "huang4", "摇摇晃晃"), ('晃', "huang4", "晃了晃"), ('晃', "huang4", "晃晃悠悠"),
    ('晃', "huang4", "晃晃荡荡"), ('晃', "huang4", "晃来晃去"), ('晕', "yun1", "晕晕乎乎"),
    ('晕', "yun1", "晕晕忽忽"), ('曲', "qu1", "弯弯曲曲"), ('曾', "zeng1", "曾曾"),
    ('朝', "chao2", "一朝天子一朝臣"), ('朝', "zhao1", "朝朝"), ('朝', "zhao1", "朝朝暮暮"),
    ('柏', "bo2", "柏柏尔"), ('查', "cha2", "查查"), ('泡', "pao1", "泡泡囊囊"),
    ('泡', "pao4", "泡泡"), ('泡', "pao4", "泡泡糖"), ('济', "ji3", "人才济济"),
    ('济', "ji3", "济济"), ('济', "ji3", "济济一堂"), ('济', "ji3", "济济有众"),
    ('混', "hun4", "混混"), ('溜', "liu1", "光溜溜"), ('溜', "liu1", "溜溜达达"),
    ('溜', "liu1", "酸溜溜"), ('漂', "piao4", "漂漂亮亮"), ('炸', "zha2", "炸一炸"),
    ('煞', "sha1", "煞一煞"), ('的', "di2", "的的确确"), ('看', "kan4", "帮我看看"),
    ('看', "kan4", "看看"), ('着', "zhao2", "着不着急"), ('磨', "mo2", "磨磨蹭蹭"),
    ('磨', "mo4", "磨磨叽叽"), ('种', "zhong3", "种种"), ('称', "chen4", "匀匀称称"),
    ('称', "cheng1", "称王称霸"), ('稍', "shao1", "稍稍"), ('答', "da1", "滴滴答答"),
    ('答', "da1", "滴答滴答"), ('答', "da1", "羞答答"), ('答', "da1", "羞羞答答"),
    ('粘', "nian2", "粘粘的"), ('糊', "hu1", "黑糊糊"), ('糊', "hu2", "糊里糊涂"),
    ('糊', "hu5", "含含糊糊"), ('糊', "hu5", "迷迷糊糊"), ('糊', "hu5", "黏黏糊糊"),
    ('累', "lei2", "果实累累"), ('累', "lei2", "硕果累累"), ('累', "lei2", "累累果实"),
    ('累', "lei2", "累累硕果"), ('累', "lei3", "伤痕累累"), ('累', "lei3", "欠债累累"),
    ('累', "lei3", "累累伤痕"), ('累', "lei3", "罪行累累"), ('累', "lei3", "血债累累"),
    ('累', "lei3", "负债累累"), ('累', "lei4", "累死累活"), ('纤', "xian1", "纤纤玉手"),
    ('结', "jie1", "结结实实"), ('结', "jie1", "结结巴巴"), ('绷', "beng1", "紧绷绷"),
    ('缝', "feng2", "缝缝补补"), ('翘', "qiao4", "翘翘板"), ('背', "bei4", "背对背"),
    ('脉', "mo4", "含情脉脉"), ('脉', "mo4", "温情脉脉"), ('脉', "mo4", "脉脉"),
    ('脏', "zang1", "脏脏"), ('茜', "xi1", "茜茜"), ('茜', "xi1", "茜茜公主"),
    ('落', "luo4", "大大落落"), ('落', "luo4", "落落大方"), ('蒙', "meng1", "蒙吃蒙喝"),
    ('蒙', "meng1", "蒙蒙亮"), ('蒙', "meng2", "灰蒙蒙"), ('蒙', "meng2", "白蒙蒙"),
    ('蒙', "meng2", "细雨蒙蒙"), ('蒙', "meng2", "蒙蒙细雨"), ('蒙', "meng2", "雾蒙蒙"),
    ('薄', "bao2", "薄薄"), ('薄', "bao2", "薄薄的"), ('行', "hang2", "D行行"),
    ('行', "hang2", "一行行泪"), ('观', "guan4", "[道本]观观主"), ('调', "diao4", "调调"),
    ('调', "tiao2", "调一调"), ('趟', "tang4", "趟趟"), ('踏', "ta1", "踏踏实实"),
    ('转', "zhuan4", "出去转转"), ('转', "zhuan4", "打转转"), ('转', "zhuan4", "转了转"),
    ('转', "zhuan4", "转来转去"), ('转', "zhuan4", "转转"), ('转', "zhuan4", "逛逛转转"),
    ('载', "zai4", "载歌载舞"), ('载', "zai4", "载驰载驱"), ('重', "chong2", "危机重重"),
    ('重', "chong2", "困难重重"), ('重', "chong2", "疑点重重"), ('重', "chong2", "矛盾重重"),
    ('重', "chong2", "重重"), ('重', "chong2", "重重包围"), ('重', "chong2", "重重困难"),
    ('重', "chong2", "顾虑重重"), ('重', "zhong4", "重情重义"), ('重', "zhong4", "重重[地有嘉奖赏罚打摔跌落砸压敲拍叹踩撞击]"),
    ('重', "zhong4", "重重一击"), ('重', "zhong4", "重重地"), ('重', "zhong4", "重重的"),
    ('量', "liang2", "量一量"), ('钻', "zuan1", "钻来钻去"), ('铛', "dang1", "响铛铛"),
    ('长', "chang2", "长不长"), ('长', "chang2", "长长"), ('长', "chang2", "长长的"),
    ('闷', "men1", "闷声闷气"), ('闷', "men4", "闷闷不乐"), ('难', "nan2", "难舍难分"),
    ('难', "nan4", "难兄难弟"), ('靡', "mi3", "靡靡之音"),
];

#[test]
fn polyphone_words_has_no_unmarked_poisoning_patterns() {
    let table = include_str!("../src/polyphone_words.txt");
    let allow: HashSet<(char, &str, &str)> = AUDITED_SAME_READING_MULTI_OCCURRENCE
        .iter()
        .copied()
        .collect();
    let mut violations = Vec::new();

    for (line_idx, raw_line) in table.lines().enumerate() {
        if raw_line.is_empty() || raw_line.starts_with('#') {
            continue;
        }
        let mut fields = raw_line.split(' ');
        let target = fields.next().and_then(|f| f.chars().next()).unwrap();
        let reading = fields.next().unwrap().trim_end_matches('?');
        for tok in fields {
            if tok.is_empty() || tok.contains('\'') {
                continue;
            }
            let occ = count_literal_target_occurrences(tok, target);
            if occ >= 2 && !allow.contains(&(target, reading, tok)) {
                violations.push(format!(
                    "L{} {target} {reading} `{tok}` (occ={occ}, missing `'` or audit)"
                    , line_idx + 1
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Unmarked multi-occurrence polyphone_words.txt patterns found:\n{}",
        violations.join("\n")
    );
}
