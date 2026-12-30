use zh_frontend::ZhFrontend;

fn py(fe: &ZhFrontend, text: &str) -> String {
    fe.frontend(text).pinyin.join(" ")
}

#[test]
fn fractions_and_percentages_with_numerator_one_keep_yi1() {
    let fe = ZhFrontend::new();
    let cases = [
        (
            "拿出这里的1/4 吃了吧",
            "na2 chu1 zhe4 li3 de5 si4 fen1 zhi1 yi1 chi1 le5 ba5",
        ),
        (
            "拿出这里的四分之一吃了吧",
            "na2 chu1 zhe4 li3 de5 si4 fen1 zhi1 yi1 chi1 le5 ba5",
        ),
        ("1/4的人", "si4 fen1 zhi1 yi1 de5 ren2"),
        ("1/4杯水", "si4 fen1 zhi1 yi1 bei1 shui3"),
        ("1/4个苹果", "si4 fen1 zhi1 yi1 ge4 ping2 guo3"),
        ("1/100的几率", "yi4 bai3 fen1 zhi1 yi1 de5 ji1 lu:4"),
        ("1/1", "yi1 fen1 zhi1 yi1"),
        ("1%的人", "bai3 fen1 zhi1 yi1 de5 ren2"),
        ("1.5%的增长", "bai3 fen1 zhi1 yi1 dian3 wu3 de5 zeng1 zhang3"),
        ("万分之一的概率", "wan4 fen1 zhi1 yi1 de5 gai4 lu:4"),
        ("1/4部分", "si4 fen1 zhi1 yi1 bu4 fen4"),
        ("三分之一部分", "san1 fen1 zhi1 yi1 bu4 fen4"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn place_value_percentages_and_fractions_still_sandhi() {
    let fe = ZhFrontend::new();
    let cases = [
        ("100%", "bai3 fen1 zhi1 yi4 bai3"),
        ("100%确定", "bai3 fen1 zhi1 yi4 bai3 que4 ding4"),
        ("123%", "bai3 fen1 zhi1 yi4 bai3 er4 shi2 san1"),
        ("1000%", "bai3 fen1 zhi1 yi4 qian1"),
        ("10000%", "bai3 fen1 zhi1 yi2 wan4"),
        ("100/100", "yi4 bai3 fen1 zhi1 yi4 bai3"),
        ("101/4", "si4 fen1 zhi1 yi4 bai3 ling2 yi1"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn decimals_starting_with_one_keep_yi1_while_lexical_yidian_sandhis() {
    let fe = ZhFrontend::new();
    let cases = [
        ("1.0倍", "yi1 dian3 ling2 bei4"),
        ("1.5倍", "yi1 dian3 wu3 bei4"),
        ("-1.5℃", "ling2 xia4 yi1 dian3 wu3 she4 shi4 du4"),
        ("$1.5", "yi1 dian3 wu3 mei3 yuan2"),
        ("100.5倍", "yi4 bai2 dian3 wu3 bei4"),
        // Lexical 一点 still undergoes standard 一 sandhi (yi4 dian3)
        ("一点儿", "yi4 dian3 er5"),
        ("一点东西", "yi4 dian3 dong1 xi5"),
        ("一点一滴", "yi4 dian3 yi4 di1"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn clock_times_with_hour_one_keep_yi1() {
    let fe = ZhFrontend::new();
    let cases = [
        ("01:30", "yi1 dian3 san1 shi2 fen1"),
        ("01:00", "yi1 dian2 zheng3"),
        ("1:05", "yi1 dian3 ling2 wu3 fen1"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn ratios_with_one_keep_yi1_while_hundred_still_sandhis() {
    let fe = ZhFrontend::new();
    let cases = [
        ("1:2的比例", "yi1 bi3 er4 de5 bi3 li4"),
        ("4:1击败", "si4 bi3 yi1 ji1 bai4"),
        ("1:1", "yi1 bi3 yi1"),
        ("100:1", "yi4 bai2 bi3 yi1"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}

#[test]
fn negative_fractions_emit_fu4_and_keep_yi1() {
    let fe = ZhFrontend::new();
    let cases = [
        ("-1/4", "fu4 si4 fen1 zhi1 yi1"),
        ("-3/4", "fu4 si4 fen1 zhi1 san1"),
        ("-1/4 吃了吧", "fu4 si4 fen1 zhi1 yi1 chi1 le5 ba5"),
    ];
    for (text, want) in cases {
        assert_eq!(py(&fe, text), want, "for input {text:?}");
    }
}
