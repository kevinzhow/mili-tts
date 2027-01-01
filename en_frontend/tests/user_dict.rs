use std::io::Write;
use std::process::{Command, Stdio};

use en_frontend::EnFrontend;

#[test]
fn en_user_dict_overrides_cmudict_tech_acronyms_and_oov() {
    let mut fe = EnFrontend::new();
    let baseline = fe.frontend("David runs CUDA and codex on zyxwvut.");
    assert_eq!(fe.user_dict_len(), 0);

    // Override CMUdict word, ALL-CAPS acronym, built-in TECH_OVERRIDES, hyphenated/alphanumeric, and OOV.
    fe.add_override("David", "D AA1 V IY0 D").unwrap();
    fe.add_override("CUDA", "K Y UW1 D AH0").unwrap();
    fe.add_override("codex", "K OW2 D EH1 K S").unwrap();
    fe.add_override("zyxwvut", "Z IH1 K S").unwrap();
    fe.add_override("my-brand", "M AY1 B R AE2 N D").unwrap();
    fe.add_override("GPT4", "JH IY1 P IY2 T IY2 F AO1 R").unwrap();
    assert_eq!(fe.user_dict_len(), 6);

    assert_eq!(fe.frontend("David").arpa, vec!["D", "AA1", "V", "IY0", "D"]);
    assert_eq!(fe.frontend("DAVID").arpa, vec!["D", "AA1", "V", "IY0", "D"]);
    assert_eq!(fe.frontend("CUDA").arpa, vec!["K", "Y", "UW1", "D", "AH0"]);
    assert_eq!(fe.frontend("codex").arpa, vec!["K", "OW2", "D", "EH1", "K", "S"]);

    let oov_out = fe.frontend("zyxwvut");
    assert_eq!(oov_out.arpa, vec!["Z", "IH1", "K", "S"]);
    assert!(oov_out.oov_words.is_empty(), "user override must not be marked OOV");

    assert_eq!(
        fe.frontend("my-brand").arpa,
        vec!["M", "AY1", "B", "R", "AE2", "N", "D"]
    );
    assert_eq!(
        fe.frontend("GPT4").arpa,
        vec!["JH", "IY1", "P", "IY2", "T", "IY2", "F", "AO1", "R"]
    );

    // Clearing restores bit-identical default output.
    fe.clear_user_dict();
    assert_eq!(fe.user_dict_len(), 0);
    assert_eq!(fe.frontend("David runs CUDA and codex on zyxwvut."), baseline);
}

#[test]
fn en_user_dict_load_and_validation_errors() {
    let mut fe = EnFrontend::new();
    let dict = "\
# English custom dictionary

mili\tM IH1 L IY0
API\tEY1 P IY0
";
    let loaded = fe.load_user_dict(dict).unwrap();
    assert_eq!(loaded, 2);
    assert_eq!(fe.user_dict_len(), 2);
    assert_eq!(fe.frontend("Mili API").arpa, vec!["M", "IH1", "L", "IY0", "EY1", "P", "IY0"]);

    // Invalid ARPAbet must return descriptive line-numbered errors and leave existing dict intact.
    let err_missing_stress = fe.load_user_dict("good\tG UH1 D\nbad\tAE P AH0 L\n").unwrap_err();
    assert!(
        err_missing_stress.contains("line 2"),
        "expected line 2 in error: {err_missing_stress}"
    );
    assert_eq!(fe.user_dict_len(), 2, "failed load must be atomic");

    assert!(fe.add_override("", "K AE1 T").is_err());
    assert!(fe.add_override("two words", "K AE1 T").is_err());
    assert!(fe.add_override("123", "W AH1 N").is_err());
    assert!(fe.add_override("cat", "").is_err());
    assert!(fe.add_override("cat", "K1 AE1 T").is_err());
    assert!(fe.add_override("cat", "K AE T").is_err());
    assert!(fe.add_override("cat", "K Q1 T").is_err());
}

#[test]
fn en_frontend_cli_user_dict_batch_jsonl_and_text() {
    let tmp_dir = std::env::temp_dir();
    let dict_path = tmp_dir.join(format!("en_user_dict_test_{}.tsv", std::process::id()));
    std::fs::write(&dict_path, "CUDA\tK Y UW1 D AH0\nMili\tM IH1 L IY0\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_en-frontend");

    let mut child = Command::new(bin)
        .args(["--user-dict", dict_path.to_str().unwrap(), "--batch-jsonl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn en-frontend --batch-jsonl");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all("{\"id\":1,\"text\":\"Mili CUDA\"}\n".as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait en-frontend");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        parsed["arpa"],
        serde_json::json!(["M", "IH1", "L", "IY0", "K", "Y", "UW1", "D", "AH0"])
    );

    let out_text = Command::new(bin)
        .args(["--user-dict", dict_path.to_str().unwrap(), "--text", "CUDA"])
        .output()
        .expect("run en-frontend --text");
    assert!(out_text.status.success());
    let parsed_text: serde_json::Value = serde_json::from_slice(&out_text.stdout).unwrap();
    assert_eq!(parsed_text["arpa"], serde_json::json!(["K", "Y", "UW1", "D", "AH0"]));

    let _ = std::fs::remove_file(&dict_path);
}
