use std::io::Write;
use std::process::{Command, Stdio};

use zh_frontend::ZhFrontend;

#[test]
fn zh_user_dict_multi_char_and_single_char_overrides() {
    let mut fe = ZhFrontend::new();
    let baseline_name = fe.frontend("主角许知遥走进重行大厦。");
    let baseline_xing = fe.frontend("一行人去中国银行。");

    assert_eq!(fe.user_dict_len(), 0);

    // Multi-char novel name and custom brand that jieba does not keep as one word.
    fe.add_pronunciation("许知遥", "xu3 zhi1 yao2").unwrap();
    fe.add_pronunciation("重行", "chong2 hang2").unwrap();
    assert_eq!(fe.user_dict_len(), 2);

    let out = fe.frontend("主角许知遥走进重行大厦。");
    assert_eq!(
        out.pinyin,
        vec![
            "zhu3", "jue2", "xu3", "zhi1", "yao2", "zou3", "jin4", "chong2", "hang2", "da4",
            "sha4"
        ]
    );
    assert_eq!(out.symbols.len(), out.tones.len());
    assert_eq!(out.symbols.len(), out.symbol_spans.len());

    // Single-char override beats lexicon phrases like `一行人` and `中国银行`.
    fe.add_pronunciation("行", "hang2").unwrap();
    let out_xing = fe.frontend("一行人去中国银行。");
    assert_eq!(out_xing.pinyin[1], "hang2");

    // Clear restores bit-identical default behavior.
    fe.clear_user_dict();
    assert_eq!(fe.user_dict_len(), 0);
    assert_eq!(fe.frontend("主角许知遥走进重行大厦。"), baseline_name);
    assert_eq!(fe.frontend("一行人去中国银行。"), baseline_xing);
}

#[test]
fn zh_user_dict_literal_mode_and_tsv_parsing() {
    let mut fe = ZhFrontend::new();
    let dict = "\
# Comment line
\t
你好\tni3 hao3\tliteral
一二三\tyi1 er4 san1!
长按\tchang2 an4
许知遥 xu3 zhi1 yao2
重行\tchong2 hang2\tno_sandhi
";
    let loaded = fe.load_user_dict(dict).unwrap();
    assert_eq!(loaded, 5);
    assert_eq!(fe.user_dict_len(), 5);

    // Literal mode suppresses 3-3 sandhi (`你好` stays `ni3 hao3`, not `ni2 hao3`).
    assert_eq!(fe.frontend("你好").pinyin, vec!["ni3", "hao3"]);
    assert_eq!(fe.frontend("一二三").pinyin, vec!["yi1", "er4", "san1"]);
    assert_eq!(fe.frontend("请长按").pinyin, vec!["qing3", "chang2", "an4"]);
    assert_eq!(fe.frontend("许知遥").pinyin, vec!["xu3", "zhi1", "yao2"]);
    assert_eq!(fe.frontend("重行").pinyin, vec!["chong2", "hang2"]);

    // Non-literal override still allows standard 3-3 sandhi when appropriate.
    fe.clear_user_dict();
    fe.add_pronunciation("你好", "ni3 hao3").unwrap();
    assert_eq!(fe.frontend("你好").pinyin, vec!["ni2", "hao3"]);

    fe.add_pronunciation_literal("你好", "ni3 hao3").unwrap();
    assert_eq!(fe.frontend("你好").pinyin, vec!["ni3", "hao3"]);

    // Traditional phrase input matches post-OpenCC text seamlessly (`请(3)` + `长(3)` sandhis to `qing2`).
    fe.clear_user_dict();
    fe.add_pronunciation("長按", "zhang3 an4").unwrap();
    assert_eq!(fe.frontend("请长按").pinyin, vec!["qing2", "zhang3", "an4"]);
    assert_eq!(fe.frontend("請長按").pinyin, vec!["qing2", "zhang3", "an4"]);
}

#[test]
fn zh_user_dict_longest_match_and_validation_errors() {
    let mut fe = ZhFrontend::new();
    fe.add_pronunciation("行", "xing2").unwrap();
    fe.add_pronunciation("重行", "chong2 hang2").unwrap();
    assert_eq!(fe.frontend("重行").pinyin, vec!["chong2", "hang2"]);

    // Atomicity: an invalid dictionary must return line-numbered error without mutating existing rules.
    let err = fe
        .load_user_dict("长按\tchang2 an4\n许知遥\txu3 zhi1\n")
        .unwrap_err();
    assert!(err.contains("line 2"), "expected line number in error: {err}");
    assert_eq!(fe.user_dict_len(), 2, "failed load must not partially apply");

    assert!(fe.add_pronunciation("", "chang2").is_err());
    assert!(fe.add_pronunciation("abc", "a1 b1 c1").is_err());
    assert!(fe.add_pronunciation("长按", "chang2").is_err());
    assert!(fe.add_pronunciation("长按", "chang2 zzz9").is_err());

    let bad_col = fe.load_user_dict("长按\tchang2 an4\tbogus\n").unwrap_err();
    assert!(bad_col.contains("line 1"), "expected line 1 in error: {bad_col}");
}

#[test]
fn zh_frontend_cli_user_dict_text_and_batch_jsonl() {
    let tmp_dir = std::env::temp_dir();
    let dict_path = tmp_dir.join(format!("zh_user_dict_test_{}.tsv", std::process::id()));
    std::fs::write(&dict_path, "重行\tchong2 hang2\n你好\tni3 hao3\tliteral\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_zh-frontend");

    let out_text = Command::new(bin)
        .args(["--user-dict", dict_path.to_str().unwrap(), "--text", "你好重行"])
        .output()
        .expect("run zh-frontend --text");
    assert!(
        out_text.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_text.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&out_text.stdout).expect("valid json output");
    assert_eq!(parsed["pinyin"], serde_json::json!(["ni3", "hao3", "chong2", "hang2"]));

    let mut child = Command::new(bin)
        .args(["--user-dict", dict_path.to_str().unwrap(), "--batch-jsonl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn zh-frontend --batch-jsonl");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all("{\"text\":\"重行你好\"}\n".as_bytes())
        .unwrap();
    let out_batch = child.wait_with_output().expect("wait batch-jsonl");
    assert!(out_batch.status.success());
    let batch_json: serde_json::Value =
        serde_json::from_slice(&out_batch.stdout).expect("valid batch json");
    assert_eq!(
        batch_json["pinyin"],
        serde_json::json!(["chong2", "hang2", "ni3", "hao3"])
    );

    let _ = std::fs::remove_file(&dict_path);
}

#[cfg(feature = "neural-yomi")]
#[test]
fn zh_user_dict_beats_live_neural_yomi() {
    let Ok(gguf_path) = std::env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("skipping zh_user_dict_beats_live_neural_yomi (MILI_YOMI_ZH_GGUF not set)");
        return;
    };
    let yomi = zh_frontend::MiliYomiZh::from_file(std::path::Path::new(&gguf_path))
        .expect("load mili-yomi-zh gguf");

    let mut fe = ZhFrontend::new();
    let baseline = fe.to_zh_l1_with_neural("重行去银行找行长，请长按电源键。", &yomi);

    // Override `重行`, `行长`, and `长按` to deliberate custom readings that neural yomi would never pick.
    fe.add_pronunciation("重行", "chong2 hang2").unwrap();
    fe.add_pronunciation("行长", "xing2 chang2").unwrap();
    fe.add_pronunciation_literal("长按", "zhang3 an4").unwrap();

    let overridden = fe.to_zh_l1_with_neural("重行去银行找行长，请长按电源键。", &yomi);
    assert_eq!(&overridden.pinyin[0..2], &["chong2", "hang2"]);
    assert_eq!(&overridden.pinyin[6..8], &["xing2", "chang2"]);
    assert_eq!(&overridden.pinyin[9..11], &["zhang3", "an4"]);

    // Verify CLI --user-dict + --yomi-gguf end-to-end as well.
    let tmp_dir = std::env::temp_dir();
    let dict_path = tmp_dir.join(format!("zh_user_dict_yomi_{}.tsv", std::process::id()));
    std::fs::write(&dict_path, "重行\tchong2 hang2\n").unwrap();
    let bin = env!("CARGO_BIN_EXE_zh-frontend");
    let out = Command::new(bin)
        .args([
            "--yomi-gguf",
            &gguf_path,
            "--user-dict",
            dict_path.to_str().unwrap(),
            "--text",
            "重行大厦",
        ])
        .output()
        .expect("run zh-frontend with yomi + user-dict");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["pinyin"][0], "chong2");
    assert_eq!(parsed["pinyin"][1], "hang2");
    let _ = std::fs::remove_file(&dict_path);

    // Clearing restores exact live-yomi baseline.
    fe.clear_user_dict();
    assert_eq!(
        fe.to_zh_l1_with_neural("重行去银行找行长，请长按电源键。", &yomi),
        baseline
    );
}
