use zh_frontend::ZhFrontend;

const KONG4_CASES: &[&str] = &[
    "我有空",
    "你明天有空吗",
    "周末有空一起吃饭吗",
    "最近没空",
    "抽空来看看",
    "得空聊一聊",
    "你什么时候有空",
    "明天上午有空档",
    "空闲时间",
    "留个空位",
    "填个空",
    "空缺",
    "空白",
    "空房",
    "空地",
    "空余",
    "空隙",
    "有没有空",
    "今天有空儿吗",
    "留空",
    "抽个空来看看",
    "趁空当休息一下",
    "留个空儿",
    "空白处",
    "空格键",
    "钻空子",
    "我哪有空管这些",
];

const KONG1_CASES: &[&str] = &[
    "有没有空气",
    "没有空间",
    "只有空调",
    "空手而来",
    "天空很蓝",
    "航空航天",
    "真空包装",
    "太空站",
    "空中楼阁",
    "空前绝后",
    "空想",
    "空气清新",
    "没空间了",
    "有空调吗",
    "有没有空调",
    "有空间",
    "有空气",
    "没空调",
    "没空气",
    "空着肚子",
    "欧几里得空间",
    "使得空气清新",
    "空地导弹",
    "腾空而起",
    "那边有个空袋子",
    "车上有一个空水壶",
    "留一个空抽屉给我",
    "没有一个空盘子",
    "找个空罐头盒",
    "院子里有一个空水缸",
    "他两手空空地回来了",
    "太空里哪有空气",
    "民航有空管部门",
    "他走了以后我心里有点空",
    "冰箱有点空，该去买菜了",
    "房间里有一点空",
];

fn kong_indices(sent: &str) -> Vec<usize> {
    let out: Vec<usize> = sent
        .chars()
        .enumerate()
        .filter_map(|(i, c)| (c == '空').then_some(i))
        .collect();
    assert!(!out.is_empty(), "missing 空 in {sent:?}");
    out
}

#[test]
fn kong4_and_kong1_rule_only_regression() {
    let fe = ZhFrontend::new();
    let mut failures = Vec::new();
    for &sent in KONG4_CASES {
        let pys = fe.frontend(sent).pinyin;
        for idx in kong_indices(sent) {
            if pys[idx] != "kong4" {
                failures.push(format!("{sent}[{idx}]: expected kong4, got {}", pys[idx]));
            }
        }
    }
    for &sent in KONG1_CASES {
        let pys = fe.frontend(sent).pinyin;
        for idx in kong_indices(sent) {
            if pys[idx] != "kong1" {
                failures.push(format!("{sent}[{idx}]: expected kong1, got {}", pys[idx]));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "rule-only 空 failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "neural-yomi")]
#[test]
fn kong_compounds_resist_adversarial_neural_flip() {
    use zh_frontend::NeuralYomiPrediction;

    let fe = ZhFrontend::new();
    let mut failures = Vec::new();

    // Adversarial neural model predicting kong1 at 0.99 on every kong4 case.
    for &sent in KONG4_CASES {
        let n = sent.chars().count();
        let idxs = kong_indices(sent);
        let mut pinyin = vec![None; n];
        for &idx in &idxs {
            pinyin[idx] = Some("kong1".to_string());
        }
        let pred = NeuralYomiPrediction {
            pinyin,
            breaks: vec![0; n],
        };
        let confs = vec![0.99f32; n];
        let got_all = fe.predict_sentence_pre_sandhi_from_pred(sent, &pred, &confs);
        for idx in idxs {
            if got_all[idx] != "kong4" {
                failures.push(format!(
                    "{sent}[{idx}] (adv kong1@0.99): expected kong4, got {}",
                    got_all[idx]
                ));
            }
        }
    }

    // Adversarial neural model predicting kong4 at 0.99 on boundary-collision kong1 compounds.
    let boundary_kong1 = &[
        "有没有空气",
        "没有空间",
        "只有空调",
        "没空间了",
        "有空调吗",
        "有没有空调",
        "有空间",
        "有空气",
        "没空调",
        "没空气",
        "欧几里得空间",
        "使得空气清新",
        "空地导弹",
        "腾空而起",
        "空气清新",
        "天空很蓝",
        "航空航天",
        "真空包装",
        "太空站",
        "空中楼阁",
        "空前绝后",
        "空想",
        "空手而来",
        "他两手空空地回来了",
    ];
    for &sent in boundary_kong1 {
        let n = sent.chars().count();
        let idxs = kong_indices(sent);
        let mut pinyin = vec![None; n];
        for &idx in &idxs {
            pinyin[idx] = Some("kong4".to_string());
        }
        let pred = NeuralYomiPrediction {
            pinyin,
            breaks: vec![0; n],
        };
        let confs = vec![0.99f32; n];
        let got_all = fe.predict_sentence_pre_sandhi_from_pred(sent, &pred, &confs);
        for idx in idxs {
            if got_all[idx] != "kong1" {
                failures.push(format!(
                    "{sent}[{idx}] (adv kong4@0.99): expected kong1, got {}",
                    got_all[idx]
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "adversarial neural-override 空 failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "neural-yomi")]
#[test]
fn kong4_and_kong1_live_gguf_regression() {
    let Ok(gguf_path) = std::env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("MILI_YOMI_ZH_GGUF not set; skipping real-GGUF kong regression test");
        return;
    };
    let yomi = zh_frontend::MiliYomiZh::from_file(std::path::Path::new(&gguf_path))
        .unwrap_or_else(|e| panic!("failed to load {gguf_path}: {e}"));
    let fe = ZhFrontend::new();
    let mut failures = Vec::new();
    for &sent in KONG4_CASES {
        let pys = fe.to_zh_l1_with_neural(sent, &yomi).pinyin;
        for idx in kong_indices(sent) {
            if pys[idx] != "kong4" {
                failures.push(format!("{sent}[{idx}]: expected kong4, got {}", pys[idx]));
            }
        }
    }
    for &sent in KONG1_CASES {
        let pys = fe.to_zh_l1_with_neural(sent, &yomi).pinyin;
        for idx in kong_indices(sent) {
            if pys[idx] != "kong1" {
                failures.push(format!("{sent}[{idx}]: expected kong1, got {}", pys[idx]));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "live GGUF 空 failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
