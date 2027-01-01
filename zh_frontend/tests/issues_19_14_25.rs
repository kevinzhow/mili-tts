//! Regression tests for polyphone pronunciation issues:
//! - #19: `长按` (`chang2 an4`, not `zhang3 an4`) and exposed `长+V` words
//! - #14: `落下` defaults to `luo4 xia4` while preserving `la4 xia4` idioms
//! - #25: `银行的行长走在行人中间` (`yin2 hang2`, `hang2 zhang3` -> `zhang2` before `zou3`, `xing2 ren2`)

use zh_frontend::ZhFrontend;

fn py(fe: &ZhFrontend, text: &str) -> Vec<String> {
    fe.frontend(text).pinyin
}

#[test]
fn issue_19_chang_an_and_chang_v_rules_only() {
    let fe = ZhFrontend::new();
    for (text, want) in [
        (
            "请长按电源键三秒。",
            &["qing3", "chang2", "an4", "dian4", "yuan2", "jian4", "san1", "miao3"][..],
        ),
        ("长按此处", &["chang2", "an4", "ci3", "chu4"]),
        ("长按", &["chang2", "an4"]),
        ("校长按照规定办事。", &["xiao4", "zhang3", "an4", "zhao4", "gui1", "ding4", "ban4", "shi4"]),
        ("长跑", &["chang2", "pao3"]),
        ("长假", &["chang2", "jia4"]),
        ("长谈", &["chang2", "tan2"]),
        ("长存", &["chang2", "cun2"]),
        ("长传", &["chang2", "chuan2"]),
        ("长鸣", &["chang2", "ming2"]),
        ("长驻", &["chang2", "zhu4"]),
        ("长留", &["chang2", "liu2"]),
        ("成长", &["cheng2", "zhang3"]),
        ("行长", &["hang2", "zhang3"]),
        ("村长", &["cun1", "zhang3"]),
        ("长大", &["zhang3", "da4"]),
    ] {
        assert_eq!(py(&fe, text), want, "rules-only mismatch for {text:?}");
    }
}

#[test]
fn issue_14_luoxia_default_luo4_and_la4_idioms_rules_only() {
    let fe = ZhFrontend::new();

    for (text, want) in [
        (
            "听，那是树叶落下的声音。",
            &["ting1", "na4", "shi5", "shu4", "ye4", "luo4", "xia4", "de5", "sheng1", "yin1"][..],
        ),
        (
            "石头落下的声音。",
            &["shi2", "tou5", "luo4", "xia4", "de5", "sheng1", "yin1"],
        ),
        (
            "夜幕落下的时候。",
            &["ye4", "mu4", "luo4", "xia4", "de5", "shi2", "hou5"],
        ),
        ("帷幕缓缓落下。", &["wei2", "mu4", "huan2", "huan3", "luo4", "xia4"]),
        ("话音刚落。", &["hua4", "yin1", "gang1", "luo4"]),
        (
            "雨水从屋檐落下。",
            &["yu2", "shui3", "cong2", "wu1", "yan2", "luo4", "xia4"],
        ),
        (
            "阳光落在窗台上。",
            &["yang2", "guang1", "luo4", "zai4", "chuang1", "tai2", "shang5"],
        ),
    ] {
        assert_eq!(py(&fe, text), want, "expected luo4 for {text:?}");
    }

    for (text, want) in [
        ("别落下功课。", &["bie2", "la4", "xia4", "gong1", "ke4"][..]),
        (
            "他落下了很多功课。",
            &["ta1", "la4", "xia4", "le5", "hen3", "duo1", "gong1", "ke4"],
        ),
        (
            "别把东西落下了。",
            &["bie2", "ba3", "dong1", "xi5", "la4", "xia4", "le5"],
        ),
        ("落下了病根。", &["la4", "xia4", "le5", "bing4", "gen1"]),
        ("落下病根。", &["la4", "xia4", "bing4", "gen1"]),
        ("落下毛病。", &["la4", "xia4", "mao2", "bing4"]),
        ("落下残疾。", &["la4", "xia4", "can2", "ji2"]),
        ("落下话柄。", &["la4", "xia4", "hua4", "bing3"]),
        ("落下口实。", &["la4", "xia4", "kou3", "shi2"]),
        ("落下很远。", &["la4", "xia4", "hen2", "yuan3"]),
        ("落下好几课。", &["la4", "xia4", "hao2", "ji3", "ke4"]),
        ("落下几步。", &["la4", "xia4", "ji3", "bu4"]),
        ("生怕被落下。", &["sheng1", "pa4", "bei4", "la4", "xia4"]),
        ("落下一大截。", &["la4", "xia4", "yi2", "da4", "jie2"]),
        ("丢三落四。", &["diu1", "san1", "la4", "si4"]),
        ("没落下。", &["mei2", "la4", "xia4"]),
        ("不能落下。", &["bu4", "neng2", "la4", "xia4"]),
        ("千万别落下。", &["qian1", "wan4", "bie2", "la4", "xia4"]),
        ("落在家了。", &["la4", "zai4", "jia1", "le5"]),
    ] {
        assert_eq!(py(&fe, text), want, "expected la4 for {text:?}");
    }
}

#[test]
fn issue_25_bank_director_and_pedestrians_rules_only() {
    let fe = ZhFrontend::new();
    assert_eq!(
        py(&fe, "银行的行长走在行人中间。"),
        vec![
            "yin2", "hang2", "de5", "hang2", "zhang2", "zou3", "zai4", "xing2", "ren2", "zhong1",
            "jian1"
        ]
    );
}

#[cfg(feature = "neural-yomi")]
#[test]
fn issues_19_14_25_with_live_yomi() {
    use std::env;
    use std::path::Path;
    use zh_frontend::MiliYomiZh;

    let Ok(gguf_path) = env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("MILI_YOMI_ZH_GGUF not set; skipping live-GGUF regression test");
        return;
    };
    let yomi = MiliYomiZh::from_file(Path::new(&gguf_path)).expect("load mili-yomi-zh gguf");
    let fe = ZhFrontend::new();

    for (text, want) in [
        (
            "请长按电源键三秒。",
            &["qing3", "chang2", "an4", "dian4", "yuan2", "jian4", "san1", "miao3"][..],
        ),
        ("长按此处", &["chang2", "an4", "ci3", "chu4"]),
        ("长按", &["chang2", "an4"]),
        ("校长按照规定办事。", &["xiao4", "zhang3", "an4", "zhao4", "gui1", "ding4", "ban4", "shi4"]),
        ("成长", &["cheng2", "zhang3"]),
        ("行长", &["hang2", "zhang3"]),
        ("村长", &["cun1", "zhang3"]),
        ("长大", &["zhang3", "da4"]),
        (
            "听，那是树叶落下的声音。",
            &["ting1", "na4", "shi5", "shu4", "ye4", "luo4", "xia4", "de5", "sheng1", "yin1"],
        ),
        (
            "石头落下的声音。",
            &["shi2", "tou5", "luo4", "xia4", "de5", "sheng1", "yin1"],
        ),
        (
            "夜幕落下的时候。",
            &["ye4", "mu4", "luo4", "xia4", "de5", "shi2", "hou5"],
        ),
        ("帷幕缓缓落下。", &["wei2", "mu4", "huan2", "huan3", "luo4", "xia4"]),
        ("别落下功课。", &["bie2", "la4", "xia4", "gong1", "ke4"]),
        ("落下了病根。", &["la4", "xia4", "le5", "bing4", "gen1"]),
        ("生怕被落下。", &["sheng1", "pa4", "bei4", "la4", "xia4"]),
        ("落下一大截。", &["la4", "xia4", "yi2", "da4", "jie2"]),
        (
            "银行的行长走在行人中间。",
            &[
                "yin2", "hang2", "de5", "hang2", "zhang2", "zou3", "zai4", "xing2", "ren2",
                "zhong1", "jian1",
            ],
        ),
    ] {
        let out = fe.to_zh_l1_with_neural(text, &yomi);
        assert_eq!(out.pinyin, want, "live-yomi mismatch for {text:?}");
    }
}
