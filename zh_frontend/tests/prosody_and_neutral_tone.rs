use zh_frontend::ZhFrontend;

fn py(fe: &ZhFrontend, text: &str) -> Vec<String> {
    fe.frontend(text).pinyin
}

fn format_syl_stream(symbols: &[String], tones: &[u8]) -> String {
    symbols
        .iter()
        .zip(tones.iter())
        .map(|(s, &t)| if t > 0 { format!("{s}:{t}") } else { s.clone() })
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn grammatical_neutral_tone_classifier_ge_and_guards() {
    let fe = ZhFrontend::new();

    // Positive post-numeral / demonstrative classifier `个` -> `ge5` (preserving `一` -> `yi2`)
    for (text, want) in [
        ("一个苹果", &["yi2", "ge5", "ping2", "guo3"][..]),
        ("两个字", &["liang3", "ge5", "zi4"]),
        ("三个苹果", &["san1", "ge5", "ping2", "guo3"]),
        ("几个人", &["ji3", "ge5", "ren2"]),
        ("半个西瓜", &["ban4", "ge5", "xi1", "gua1"]),
        ("每个人", &["mei3", "ge5", "ren2"]),
        ("这个人", &["zhe4", "ge5", "ren2"]),
        ("那个人", &["na4", "ge5", "ren2"]),
        ("哪个人", &["na3", "ge5", "ren2"]),
        ("某个人", &["mou3", "ge5", "ren2"]),
        ("上个月", &["shang4", "ge5", "yue4"]),
        ("下个星期", &["xia4", "ge5", "xing1", "qi1"]),
        ("前个礼拜", &["qian2", "ge5", "li3", "bai4"]),
        ("后个星期", &["hou4", "ge5", "xing1", "qi1"]),
        ("整个屋子", &["zheng3", "ge5", "wu1", "zi5"]),
        ("一个个人都很开心", &["yi2", "ge5", "ge4", "ren2", "dou1", "hen3", "kai1", "xin1"]),
    ] {
        assert_eq!(py(&fe, text), want, "positive classifier 个 mismatch for {text:?}");
    }

    // Negative guards: full-tone lexical `个` compounds stay `ge4`
    for (text, want) in [
        ("个人", &["ge4", "ren2"][..]),
        ("个体", &["ge4", "ti3"]),
        ("个性", &["ge4", "xing4"]),
        ("个别", &["ge4", "bie2"]),
        ("个案", &["ge4", "an4"]),
        ("个头", &["ge4", "tou2"]),
        ("个子", &["ge4", "zi5"]),
        ("个数", &["ge4", "shu4"]),
        ("各个", &["ge4", "ge4"]),
        ("挨个", &["ai1", "ge4"]),
        ("逐个", &["zhu2", "ge4"]),
    ] {
        assert_eq!(py(&fe, text), want, "negative guard 个 mismatch for {text:?}");
    }
}

#[test]
fn grammatical_neutral_tone_locative_li_and_guards() {
    let fe = ZhFrontend::new();

    // Positive post-nominal locative `里` -> `li5` (and 3-3 sandhi does NOT raise before `li5`)
    for (text, want) in [
        ("屋里", &["wu1", "li5"][..]),
        ("客厅里", &["ke4", "ting1", "li5"]),
        ("客厅里荡开", &["ke4", "ting1", "li5", "dang4", "kai1"]),
        ("房间里", &["fang2", "jian1", "li5"]),
        ("手里", &["shou3", "li5"]),
        ("心里", &["xin1", "li5"]),
        ("眼里", &["yan3", "li5"]),
        ("嘴里", &["zui3", "li5"]),
        ("家里", &["jia1", "li5"]),
        ("城里", &["cheng2", "li5"]),
        ("村里", &["cun1", "li5"]),
        ("水里", &["shui3", "li5"]),
        ("雨里", &["yu3", "li5"]),
        ("梦里", &["meng4", "li5"]),
        ("兜里", &["dou1", "li5"]),
        ("锅里", &["guo1", "li5"]),
        ("碗里", &["wan3", "li5"]),
        ("书里", &["shu1", "li5"]),
        ("话里", &["hua4", "li5"]),
        ("怀里", &["huai2", "li5"]),
        ("夜里", &["ye4", "li5"]),
        ("口袋里", &["kou3", "dai5", "li5"]),
        ("包里", &["bao1", "li5"]),
        ("车里", &["che1", "li5"]),
        ("院子里", &["yuan4", "zi5", "li5"]),
        ("阳台里飘来", &["yang2", "tai2", "li5", "piao1", "lai2"]),
    ] {
        assert_eq!(py(&fe, text), want, "positive locative 里 mismatch for {text:?}");
    }

    // Negative guards: distance units, non-locative compounds, and demonstratives keep `li3`
    for (text, want) in [
        ("这里", &["zhe4", "li3"][..]),
        ("那里", &["na4", "li3"]),
        ("哪里", &["na2", "li3"]),
        ("十里", &["shi2", "li3"]),
        ("千里", &["qian1", "li3"]),
        ("万里", &["wan4", "li3"]),
        ("几里", &["ji2", "li3"]),
        ("公里", &["gong1", "li3"]),
        ("英里", &["ying1", "li3"]),
        ("海里", &["hai2", "li3"]),
        ("华里", &["hua2", "li3"]),
        ("故里", &["gu4", "li3"]),
        ("邻里", &["lin2", "li3"]),
        ("表里", &["biao2", "li3"]),
        ("里外", &["li3", "wai4"]),
        ("里面", &["li3", "mian4"]),
        ("里程", &["li3", "cheng2"]),
        ("里斯本", &["li3", "si1", "ben3"]),
    ] {
        assert_eq!(py(&fe, text), want, "negative guard 里 mismatch for {text:?}");
    }
}

#[test]
fn grammatical_neutral_tone_locative_shang_and_guards() {
    let fe = ZhFrontend::new();

    // Positive post-nominal locative `上` -> `shang5`
    for (text, want) in [
        ("台上", &["tai2", "shang5"][..]),
        ("水泥台上", &["shui3", "ni2", "tai2", "shang5"]),
        ("桌上", &["zhuo1", "shang5"]),
        ("书桌上", &["shu1", "zhuo1", "shang5"]),
        ("床上", &["chuang2", "shang5"]),
        ("地上", &["di4", "shang5"]),
        ("墙上", &["qiang2", "shang5"]),
        ("路上", &["lu4", "shang5"]),
        ("街上", &["jie1", "shang5"]),
        ("车上", &["che1", "shang5"]),
        ("船上", &["chuan2", "shang5"]),
        ("网上", &["wang3", "shang5"]),
        ("脸上", &["lian3", "shang5"]),
        ("身上", &["shen1", "shang5"]),
        ("手上", &["shou3", "shang5"]),
        ("头上", &["tou2", "shang5"]),
        ("心上", &["xin1", "shang5"]),
        ("嘴上", &["zui3", "shang5"]),
        ("脚上", &["jiao3", "shang5"]),
        ("肩上", &["jian1", "shang5"]),
        ("腿上", &["tui3", "shang5"]),
        ("趴在背上", &["pa1", "zai4", "bei4", "shang5"]),
        ("纸上", &["zhi3", "shang5"]),
        ("书上", &["shu1", "shang5"]),
        ("天上", &["tian1", "shang5"]),
        ("世上", &["shi4", "shang5"]),
        ("场上", &["chang3", "shang5"]),
        ("会上", &["hui4", "shang5"]),
        ("班上", &["ban1", "shang5"]),
        ("课上", &["ke4", "shang5"]),
        ("晚上", &["wan3", "shang5"]),
        ("早上", &["zao3", "shang5"]),
        ("窗台上", &["chuang1", "tai2", "shang5"]),
        ("屋檐上滴落", &["wu1", "yan2", "shang5", "di1", "luo4"]),
    ] {
        assert_eq!(py(&fe, text), want, "positive locative 上 mismatch for {text:?}");
    }

    // Negative guards: non-locative / verbal / adverbial `上` compounds keep `shang4`
    for (text, want) in [
        ("上海", &["shang4", "hai3"][..]),
        ("上午", &["shang4", "wu3"]),
        ("上班", &["shang4", "ban1"]),
        ("上学", &["shang4", "xue2"]),
        ("上升", &["shang4", "sheng1"]),
        ("上市", &["shang4", "shi4"]),
        ("上面", &["shang4", "mian4"]),
        ("以上", &["yi3", "shang4"]),
        ("之上", &["zhi1", "shang4"]),
        ("向上", &["xiang4", "shang4"]),
        ("至上", &["zhi4", "shang4"]),
        ("无上", &["wu2", "shang4"]),
        ("加上", &["jia1", "shang4"]),
        ("考上", &["kao3", "shang4"]),
        ("赶上", &["gan3", "shang4"]),
        ("爱上", &["ai4", "shang4"]),
        ("关上", &["guan1", "shang4"]),
        ("写上", &["xie3", "shang4"]),
        ("马上", &["ma3", "shang4"]),
        ("事实上", &["shi4", "shi2", "shang4"]),
        ("背上书包", &["bei1", "shang4", "shu1", "bao1"]),
    ] {
        assert_eq!(py(&fe, text), want, "negative guard 上 mismatch for {text:?}");
    }
}

#[test]
fn oov_leading_locative_split_and_kevin_passage_rules_only() {
    let fe = ZhFrontend::new();

    // Fix 3: `客厅里荡开` must detach `里(li5)` from OOV `里荡开(x)` so `客厅里 #1 荡开` has no break inside `客厅里` or `荡开`.
    let s2 = "封箱器咬断胶带的脆响在空荡的客厅里荡开，短促，刺耳。";
    let out2 = fe.frontend(s2);
    let stream2 = format_syl_stream(&out2.symbols, &out2.tones);
    assert!(
        stream2.contains("k e:4 t ing:1 l i:5 #1 d ang:4 k ai:1 ,"),
        "expected `客厅里(li5) #1 荡开 ,` in rules-only stream: {stream2}"
    );

    // Fix 1+2+3 on Kevin's full passage (rules-only)
    let s1 = "许知遥把合租屋里的最后一只瓦楞纸箱用胶带封死。";
    let out1 = fe.frontend(s1);
    let stream1 = format_syl_stream(&out1.symbols, &out1.tones);
    assert!(stream1.contains("x ü:3 zh ir:1 iao:2 #1 b a:3 #1"), "S1 许知遥 #1 把: {stream1}");
    assert!(stream1.contains("u:1 l i:5 d e:5 #1"), "S1 屋里的: {stream1}");
    assert!(stream1.contains("i:4 zh ir:1 #1 ua:3 l eng:2 zh ir:3 x iang:1 #1 iong:4 #1 j iao:1 d ai:4 #1"), "S1 一只 瓦楞纸箱 用 胶带: {stream1}");

    let s3 = "手机在飘窗的水泥台上震动，屏幕亮起，跳出“母亲”两个字。";
    let out3 = fe.frontend(s3);
    let stream3 = format_syl_stream(&out3.symbols, &out3.tones);
    assert!(stream3.contains("t ai:2 sh ang:5 #1 zh en:4 d ong:4 ,"), "S3 台上(shang5): {stream3}");
    assert!(stream3.contains("m u:3 q in:1 #1 l iang:3 g e:5 #1 z iz:4 ."), "S3 母亲 两个(ge5) 字: {stream3}");

    // Edge-case combined sentences
    let edge1 = "我马上要去上海十公里外的故里，一个个人都很开心。";
    assert_eq!(
        py(&fe, edge1),
        vec![
            "wo2", "ma3", "shang4", "yao4", "qu4", "shang4", "hai3", "shi2", "gong1", "li3",
            "wai4", "de5", "gu4", "li3", "yi2", "ge5", "ge4", "ren2", "dou1", "hen3", "kai1",
            "xin1"
        ]
    );
    let edge2 = "书桌上和口袋里还有两个苹果。";
    assert_eq!(
        py(&fe, edge2),
        vec![
            "shu1", "zhuo1", "shang5", "he2", "kou3", "dai5", "li5", "hai2", "you2", "liang3",
            "ge5", "ping2", "guo3"
        ]
    );

    // Colon (`…`) and enum-comma (`#2`) pauses preserved
    let punct_out = fe.frontend("要点：屋里、台上；两个苹果。");
    let puncts: Vec<&str> = punct_out
        .symbols
        .iter()
        .map(String::as_str)
        .filter(|s| matches!(*s, "…" | "#2" | "," | "."))
        .collect();
    assert_eq!(puncts, vec!["…", "#2", ",", "."]);
}

#[cfg(feature = "neural-yomi")]
#[test]
fn kevin_passage_with_live_yomi_fixes_all_prosody_and_neutral_tones() {
    use std::env;
    use std::path::Path;
    use zh_frontend::MiliYomiZh;

    let Ok(gguf_path) = env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("MILI_YOMI_ZH_GGUF not set; skipping live-GGUF Kevin passage test");
        return;
    };
    let yomi = MiliYomiZh::from_file(Path::new(&gguf_path))
        .unwrap_or_else(|e| panic!("failed to load {gguf_path}: {e}"));
    let fe = ZhFrontend::new();

    let s1 = "许知遥把合租屋里的最后一只瓦楞纸箱用胶带封死。";
    let s2 = "封箱器咬断胶带的脆响在空荡的客厅里荡开，短促，刺耳。";
    let s3 = "手机在飘窗的水泥台上震动，屏幕亮起，跳出“母亲”两个字。";

    // Both `to_zh_l1_with_neural` and `to_zh_l1_with_spans_and_neural` must stay 100% identical.
    for sent in [s1, s2, s3] {
        assert_eq!(
            fe.to_zh_l1_with_neural(sent, &yomi),
            fe.to_zh_l1_with_spans_and_neural(sent, &yomi)
        );
    }

    let out1 = fe.to_zh_l1_with_spans_and_neural(s1, &yomi);
    let st1 = format_syl_stream(&out1.symbols, &out1.tones);
    assert!(st1.contains("x ü:3 zh ir:1 iao:2 #1 b a:3 #1"), "neural S1 许知遥 #1 把: {st1}");
    assert!(st1.contains("u:1 l i:5 d e:5 #1"), "neural S1 屋里的(li5): {st1}");
    assert!(st1.contains("i:4 zh ir:1 #1 ua:3 l eng:2 zh ir:3 x iang:1 #1 iong:4 #1 j iao:1 d ai:4 #1"), "neural S1 一只 瓦楞纸箱 用 胶带: {st1}");

    let out2 = fe.to_zh_l1_with_spans_and_neural(s2, &yomi);
    let st2 = format_syl_stream(&out2.symbols, &out2.tones);
    assert!(st2.contains("j iao:1 d ai:4 d e:5 #1"), "neural S2 胶带的: {st2}");
    assert!(st2.contains("k e:4 t ing:1 l i:5 #1 d ang:4 k ai:1 ,"), "neural S2 客厅里(li5) #1 荡开: {st2}");

    let out3 = fe.to_zh_l1_with_spans_and_neural(s3, &yomi);
    let st3 = format_syl_stream(&out3.symbols, &out3.tones);
    assert!(st3.contains("t ai:2 sh ang:5 #1 zh en:4 d ong:4 ,"), "neural S3 台上(shang5): {st3}");
    assert!(st3.contains("p ing:2 m u:4 #1 l iang:4 q i:3 ,"), "neural S3 屏幕 #1 亮起: {st3}");
    assert!(st3.contains("m u:3 q in:1 #1 l iang:3 g e:5 #1 z iz:4 ."), "neural S3 母亲 两个(ge5) 字: {st3}");

    // Colon (`…`) and enum-comma (`#2`) pauses preserved in neural mode too
    let punct_out = fe.to_zh_l1_with_spans_and_neural("要点：屋里、台上；两个苹果。", &yomi);
    let puncts: Vec<&str> = punct_out
        .symbols
        .iter()
        .map(String::as_str)
        .filter(|s| matches!(*s, "…" | "#2" | "," | "."))
        .collect();
    assert_eq!(puncts, vec!["…", "#2", ",", "."]);
}
