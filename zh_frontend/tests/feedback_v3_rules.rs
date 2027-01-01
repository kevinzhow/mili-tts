use zh_frontend::ZhFrontend;

fn py(fe: &ZhFrontend, text: &str) -> Vec<String> {
    fe.frontend(text).pinyin
}

fn assert_subseq(got: &[String], want: &[&str], text: &str) {
    let want_s: Vec<String> = want.iter().map(|s| s.to_string()).collect();
    let found = got.windows(want_s.len()).any(|w| w == want_s.as_slice());
    assert!(
        found,
        "for {text:?}: expected subsequence {want:?} inside {got:?}"
    );
}

#[test]
fn productive_erhua_vs_lexical_er2() {
    let fe = ZhFrontend::new();

    for (text, want) in [
        ("担儿", &["dan4", "er5"][..]),
        ("一担儿", &["yi2", "dan4", "er5"]),
        ("小摊儿", &["xiao3", "tan1", "er5"]),
        ("旧书摊儿", &["jiu4", "shu1", "tan1", "er5"]),
        ("书页儿", &["shu1", "ye4", "er5"]),
        ("两页儿", &["liang3", "ye4", "er5"]),
        ("药方儿", &["yao4", "fang1", "er5"]),
        ("茶碗儿", &["cha2", "wan3", "er5"]),
        ("青瓷碗儿", &["qing1", "ci2", "wan3", "er5"]),
        ("菜篮儿", &["cai4", "lan2", "er5"]),
        ("茶壶儿", &["cha2", "hu2", "er5"]),
        ("闺女儿", &["gui1", "nu:3", "er5"]),
        ("一点儿时间", &["yi4", "dian3", "er5", "shi2", "jian1"]),
        ("山坡儿上", &["shan1", "po1", "er5", "shang5"]),
        ("门缝儿往里钻", &["men2", "feng4", "er5", "wang2", "li3", "zuan1"]),
        ("儿媳妇儿", &["er2", "xi2", "fu4", "er5"]),
    ] {
        assert_eq!(py(&fe, text), want, "erhua mismatch for {text:?}");
    }

    for (text, want) in [
        ("儿童节", &["er2", "tong2", "jie2"][..]),
        ("女儿很聪明", &["nu:3", "er2"]),
        ("儿子去上学", &["er2", "zi5"]),
        ("孤儿院", &["gu1", "er2", "yuan4"]),
        ("新生儿", &["xin1", "sheng1", "er2"]),
        ("婴儿床", &["ying1", "er2", "chuang2"]),
        ("幼儿园", &["you4", "er2", "yuan2"]),
        ("少儿节目", &["shao4", "er2"]),
        ("奥运健儿", &["ao4", "yun4", "jian4", "er2"]),
        ("好男儿", &["hao3", "nan2", "er2"]),
        ("儿女情长", &["er2", "nu:3"]),
        ("唱儿歌", &["chang4", "er2", "ge1"]),
        ("去儿科", &["qu4", "er2", "ke1"]),
        ("市医院儿科", &["yi1", "yuan4", "er2", "ke1"]),
        ("如今儿孙满堂", &["ru2", "jin1", "er2", "sun1"]),
        ("不是儿戏", &["er2", "xi4"]),
        ("时代宠儿", &["chong3", "er2"]),
        ("育儿经", &["yu4", "er2", "jing1"]),
        ("混血儿", &["hun4", "xue4", "er2"]),
        ("幸运儿", &["xing4", "yun4", "er2"]),
        ("弄潮儿", &["nong4", "chao2", "er2"]),
        ("流浪儿", &["liu2", "lang4", "er2"]),
        ("孩儿们", &["hai2", "er2", "men5"]),
        ("帖木儿", &["mu4", "er2"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }
}

#[test]
fn industry_and_reduplicated_xing_vs_walk_and_capable() {
    let fe = ZhFrontend::new();

    for (text, want) in [
        ("干一行爱一行", &["gan4", "yi4", "hang2", "ai4", "yi4", "hang2"][..]),
        ("干一行行一行", &["gan4", "yi4", "hang2", "xing2", "yi4", "hang2"]),
        ("做这一行很辛苦", &["zuo4", "zhe4", "yi4", "hang2"]),
        ("他刚入行不久", &["gang1", "ru4", "hang2"]),
        ("今年打算转行", &["zhuan3", "hang2"]),
        ("决定改行做设计", &["gai3", "hang2"]),
        ("隔行如隔山", &["ge2", "hang2", "ru2", "ge2", "shan1"]),
        ("各行各业", &["ge4", "hang2", "ge4", "ye4"]),
        ("这行不好干", &["zhe4", "hang2", "bu4", "hao3", "gan4"]),
        ("哪行都行", &["na3", "hang2", "dou1", "xing2"]),
        ("本行专家", &["ben3", "hang2"]),
        ("外行看热闹", &["wai4", "hang2"]),
        ("内行看门道", &["nei4", "hang2"]),
        ("跨行转账", &["kua4", "hang2"]),
        ("行行出状元", &["hang2", "hang2", "chu1", "zhuang4", "yuan2"]),
        ("行行都通", &["hang2", "hang2", "dou1", "tong1"]),
        ("写下一行行字", &["yi4", "hang2", "hang2", "zi4"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }

    for (text, want) in [
        ("一行人出发了", &["yi4", "xing2", "ren2"][..]),
        ("采取行动", &["xing2", "dong4"]),
        ("这种行为不对", &["xing2", "wei2"]),
        ("这个办法行不通", &["xing2", "bu5", "tong1"]),
        ("安排行程", &["xing2", "cheng2"]),
        ("收拾行李", &["xing2", "li5"]),
        ("执行行动计划", &["zhi2", "xing2", "xing2", "dong4"]),
        ("行行好吧", &["xing2", "xing5", "hao3"]),
        ("那行，咱们下午见", &["na4", "xing2"]),
        ("这样写行吗", &["xing2", "ma5"]),
        ("这行不行", &["zhe4", "xing2", "bu5", "xing2"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }
}

#[test]
fn aspect_zhe_vs_resultative_zhao2_and_zhuo2() {
    let fe = ZhFrontend::new();

    for (text, want) in [
        ("他引着大家走进院子", &["yin3", "zhe5", "da4", "jia1"][..]),
        ("老汉引着客人往前走", &["yin3", "zhe5", "ke4", "ren2"]),
        ("蒙着眼睛猜东西", &["meng2", "zhe5", "yan3", "jing5"]),
        ("灶台熏着腊肉", &["xun1", "zhe5", "la4", "rou4"]),
        ("他点着头答应了", &["dian3", "zhe5", "tou2"]),
        ("老师点着名册", &["dian3", "zhe5", "ming2"]),
        ("领着孩子散步", &["ling3", "zhe5", "hai2", "zi5"]),
        ("提着菜篮儿回家", &["ti2", "zhe5", "cai4", "lan2", "er5"]),
        ("端着茶碗儿说话", &["duan1", "zhe5", "cha2", "wan3", "er5"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }

    for (text, want) in [
        ("孩子早就睡着了", &["shui4", "zhao2", "le5"][..]),
        ("钥匙终于找着了", &["zhao3", "zhao2", "le5"]),
        ("把柴火点着了", &["dian3", "zhao2", "le5"]),
        ("火星引着火堆", &["yin3", "zhao2", "huo3"]),
        ("厨房差点着火", &["zhao2", "huo3"]),
        ("别太着急", &["zhao2", "ji2"]),
        ("看书看得很着迷", &["zhao2", "mi2"]),
        ("晚上别着凉", &["zhao2", "liang2"]),
        ("伸手够不着", &["gou4", "bu4", "zhao2"]),
        ("摸得着看得见", &["mo1", "de5", "zhao2"]),
        ("这次真猜着了", &["cai1", "zhao2", "le5"]),
        ("被他蒙着了", &["meng1", "zhao2", "le5"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }

    for (text, want) in [
        ("着手准备", &["zhuo2", "shou2", "zhun3", "bei4"][..]),
        ("着力推进", &["zhuo2", "li4"]),
        ("着重说明", &["zhuo2", "zhong4"]),
        ("平稳着陆", &["zhuo2", "lu4"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }
}

#[test]
fn noun_classifier_dan4_vs_verb_dan1() {
    let fe = ZhFrontend::new();

    for (text, want) in [
        ("挑着一担水", &["yi2", "dan4", "shui3"][..]),
        ("砍了两担柴", &["liang3", "dan4", "chai2"]),
        ("他挑着担儿进村", &["tiao1", "zhe5", "dan4", "er5"]),
        ("路边歇下担儿", &["xie1", "xia4", "dan4", "er5"]),
        ("肩负重担", &["zhong4", "dan4"]),
        ("一根扁担", &["bian3", "dan4"]),
        ("放下担子", &["dan4", "zi5"]),
        ("挑担上山", &["tiao1", "dan4"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }

    for (text, want) in [
        ("不用担心", &["dan1", "xin1"][..]),
        ("担任班长", &["dan1", "ren4"]),
        ("承担责任", &["cheng2", "dan1"]),
        ("减轻负担", &["fu4", "dan1"]),
        ("敢于担当", &["dan1", "dang1"]),
        ("分担家务", &["fen1", "dan1"]),
        ("提供担保", &["dan1", "bao3"]),
        ("他担着很大风险", &["dan1", "zhe5"]),
    ] {
        assert_subseq(&py(&fe, text), want, text);
    }
}
