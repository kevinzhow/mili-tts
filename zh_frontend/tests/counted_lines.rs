//! `行` after a number, with the rules alone and, when `MILI_YOMI_ZH_GGUF` names a model, with it.

use zh_frontend::ZhFrontend;

/// The marked reading belongs to the first `行` of the sentence.
const CASES: &[(&str, &str)] = &[
    ("一行人去中国银行。", "xing2"),
    ("一行人去中国银行，行长出来迎接。", "xing2"),
    ("一行人走过银行门口。", "xing2"),
    ("一行五人去了工商银行。", "xing2"),
    ("一行二十余人抵达东京。", "xing2"),
    ("这一行动很及时。", "xing2"),
    ("金木水火土是五行。", "xing2"),
    ("周三行吗？", "xing2"),
    ("星期三行不行？", "xing2"),
    ("每行一步都很吃力。", "xing2"),
    ("他们一行人刚到上海。", "xing2"),
    ("写了一行字。", "hang2"),
    ("一行白鹭上青天。", "hang2"),
    ("请看第一行字。", "hang2"),
    ("第一行写着名字。", "hang2"),
    ("第五行写着名字。", "hang2"),
    ("第十五行写着名字。", "hang2"),
    ("读到第三行停下来。", "hang2"),
    ("两行眼泪流下来。", "hang2"),
    ("每行二十个字。", "hang2"),
    ("删掉最后一行代码。", "hang2"),
    ("他干这一行很多年了。", "hang2"),
    ("十二行省的旧址。", "xing2"),
    ("第一行宫在山上。", "xing2"),
    ("第二行车道封闭了。", "xing2"),
    ("这一行不通。", "xing2"),
    ("这一行得通吗？", "xing2"),
    ("天下第一行者。", "xing2"),
    ("第二行人马到了。", "xing2"),
    ("选二行了，别改了。", "xing2"),
    ("这一行不好干。", "hang2"),
    ("第一行内容是标题。", "hang2"),
    ("第二行会显示日期。", "hang2"),
    ("第三行至第五行空着。", "hang2"),
    ("第二行文本太长。", "hang2"),
    ("路边种着两行树。", "hang2"),
    ("才写了两行吗？", "hang2"),
];

fn first(text: &str, pinyin: &[String]) -> String {
    let at = text.chars().filter(|c| !"。，？".contains(*c)).position(|c| c == '行').unwrap();
    pinyin[at].clone()
}

fn check(read: impl Fn(&str) -> Vec<String>) {
    let wrong: Vec<_> = CASES
        .iter()
        .filter_map(|&(text, want)| {
            let got = first(text, &read(text));
            (got != want).then(|| format!("{text} {got}, not {want}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rules_tell_a_party_from_a_line() {
    let fe = ZhFrontend::new();
    check(|t| fe.frontend(t).pinyin);
}

#[cfg(feature = "neural-yomi")]
#[test]
fn a_model_does_not_replace_them() {
    let Ok(path) = std::env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("MILI_YOMI_ZH_GGUF not set; skipping");
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    let yomi = zh_frontend::MiliYomiZh::from_bytes(&bytes).unwrap();
    let fe = ZhFrontend::new();
    check(|t| fe.to_zh_l1_with_neural(t, &yomi).pinyin);
}
