#[cfg(feature = "neural-yomi")]
use zh_frontend::align_sentence_durations;
use zh_frontend::{align_durations, symbols, TextSpan, TimedSegment, ZhFrontend};

fn verify_spans_monotonic_and_exact(text: &str, symbol_spans: &[Option<TextSpan>], symbols_vec: &[String]) -> Vec<TimedSegment> {
    assert_eq!(symbol_spans.len(), symbols_vec.len());
    assert_eq!(symbol_spans[0], None);
    assert_eq!(*symbol_spans.last().unwrap(), None);

    for (sym, span) in symbols_vec.iter().zip(symbol_spans.iter()) {
        assert_ne!(sym, "<unk>", "unexpected <unk> for {text:?}");
        assert!(
            symbols::symbol_id(sym).is_some(),
            "symbol {sym:?} outside 72-symbol zh-l1-1 inventory"
        );
        if matches!(sym.as_str(), "<bos>" | "<eos>" | "#1" | "#2") {
            assert_eq!(*span, None, "break/edge symbol {sym:?} must have None span in {text:?}");
        } else {
            assert!(span.is_some(), "spoken/punct symbol {sym:?} must have Some span in {text:?}");
        }
    }

    let durs = vec![2usize; symbols_vec.len()];
    let segs = align_durations(text, symbol_spans, &durs, 24_000, 240)
        .expect("align_durations must succeed");
    let chars: Vec<char> = text.chars().collect();
    for (idx, seg) in segs.iter().enumerate() {
        let exp_u16_start: usize = chars[..seg.char_start].iter().map(|c| c.len_utf16()).sum();
        let exp_u16_end: usize = chars[..seg.char_end].iter().map(|c| c.len_utf16()).sum();
        assert_eq!(seg.utf16_start, exp_u16_start, "utf16_start mismatch in {text:?}");
        assert_eq!(seg.utf16_end, exp_u16_end, "utf16_end mismatch in {text:?}");
        let sliced: String = chars[seg.char_start..seg.char_end].iter().collect();
        assert_eq!(seg.text, sliced, "sliced text mismatch in {text:?}");
        assert!(seg.start_ms <= seg.end_ms);
        if idx > 0 {
            assert!(segs[idx - 1].end_ms <= seg.start_ms);
            assert!(segs[idx - 1].utf16_end <= seg.utf16_start);
        }
    }
    segs
}

#[test]
fn semicolon_maps_to_comma_dunhao_stays_pause_and_colon_maps_to_ellipsis() {
    let fe = ZhFrontend::new();

    for text in ["我喜欢看书；他也喜欢。", "我喜欢看书;他也喜欢。"] {
        let out = fe.frontend(text);
        assert!(
            out.symbols.iter().any(|s| s == ","),
            "expected `,` for semicolon in {text:?}, got {:?}",
            out.symbols
        );
        assert!(
            !out.symbols.iter().any(|s| s == "#2"),
            "semicolon should map to `,`, not `#2`, in {text:?}: {:?}",
            out.symbols
        );
        let segs = verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
        let punct_char = if text.contains('；') { "；" } else { ";" };
        assert!(
            segs.iter().any(|s| s.text == punct_char),
            "expected semicolon span in {text:?}: {segs:?}"
        );
    }

    let dunhao = "苹果、香蕉和橘子。";
    let out_dunhao = fe.frontend(dunhao);
    assert!(
        out_dunhao.symbols.iter().any(|s| s == "#2"),
        "expected `#2` for {dunhao:?}, got {:?}",
        out_dunhao.symbols
    );
    assert!(
        !out_dunhao.symbols.iter().any(|s| s == ","),
        "did not expect `,` for {dunhao:?}, got {:?}",
        out_dunhao.symbols
    );
    verify_spans_monotonic_and_exact(dunhao, &out_dunhao.symbol_spans, &out_dunhao.symbols);

    for text in ["他说：你好。", "时间:明天。"] {
        let out = fe.frontend(text);
        assert!(
            out.symbols.iter().any(|s| s == "…"),
            "expected `…` for colon in {text:?}, got {:?}",
            out.symbols
        );
        assert!(
            !out.symbols.iter().any(|s| s == "#2" || s == ","),
            "colon should map to `…`, not `#2`/`,`, in {text:?}: {:?}",
            out.symbols
        );
        let segs = verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
        let punct_char = if text.contains('：') { "：" } else { ":" };
        assert!(
            segs.iter().any(|s| s.text == punct_char),
            "expected colon span in {text:?}: {segs:?}"
        );
    }
}

#[test]
fn casual_tilde_emits_pause_outside_numeric_ranges() {
    let fe = ZhFrontend::new();

    for text in ["好呀～明天见哦！", "嗯～让我想想。", "好呀~明天见哦！"] {
        let out = fe.frontend(text);
        assert!(
            out.symbols.iter().any(|s| s == "#2"),
            "expected `#2` for casual tilde in {text:?}, got {:?}",
            out.symbols
        );
        verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
    }

    // Trailing tilde stripped before <eos>
    let trailing = fe.frontend("明天见哦～");
    assert_eq!(trailing.symbols.last().map(String::as_str), Some("<eos>"));
    assert_ne!(trailing.symbols[trailing.symbols.len() - 2], "#2");
    verify_spans_monotonic_and_exact("明天见哦～", &trailing.symbol_spans, &trailing.symbols);

    // Numeric ranges must NOT emit `#2`
    for text in ["10~20", "3～5天", "-5~10℃", "-10~-5℃"] {
        let out = fe.frontend(text);
        assert!(
            !out.symbols.iter().any(|s| s == "#2"),
            "numeric range {text:?} must not emit `#2`: {:?}",
            out.symbols
        );
        verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
    }

    // Clause-fallback splitter can split long casual-tilde sentences without splitting `10~20`
    let long_tilde = "今天早上我们去了公园玩了好久～下午又去海边看日落和晚霞～晚上一起吃了顿大餐真开心。";
    let chunks = fe.split_sentences(long_tilde, 20);
    assert!(chunks.len() >= 2);
    assert!(chunks[0].ends_with('～'), "expected split at `～`, got {chunks:?}");

    let long_num = "今天我们测了一下这个项目的最终预算大概是10~20万元左右吧。";
    let num_chunks = fe.split_sentences(long_num, 22);
    assert!(
        !num_chunks.iter().any(|c| c.ends_with("10~")),
        "must not split numeric range 10~20: {num_chunks:?}"
    );
}

#[test]
fn parenthetical_asides_emit_pause_with_edge_guards_and_quotes_stay_fluent() {
    let fe = ZhFrontend::new();

    // Mid-sentence aside -> two `#2` pauses
    let mid = "明天的会议（原定九点）改到十点了。";
    let out_mid = fe.frontend(mid);
    let pause_count = out_mid.symbols.iter().filter(|s| s.as_str() == "#2").count();
    assert_eq!(pause_count, 2, "expected 2 `#2` pauses in {mid:?}, got {:?}", out_mid.symbols);
    verify_spans_monotonic_and_exact(mid, &out_mid.symbol_spans, &out_mid.symbols);

    // ASCII parentheses behave identically
    let mid_ascii = "明天的会议(原定九点)改到十点了。";
    let out_ascii = fe.frontend(mid_ascii);
    assert_eq!(out_ascii.symbols, out_mid.symbols);
    verify_spans_monotonic_and_exact(mid_ascii, &out_ascii.symbol_spans, &out_ascii.symbols);

    // Leading `（注）开始。` -> leading `#2` dropped, single `#2` after 注
    let lead = "（注）开始。";
    let out_lead = fe.frontend(lead);
    assert_ne!(out_lead.symbols[1], "#2", "leading `#2` must be dropped: {:?}", out_lead.symbols);
    assert_eq!(out_lead.symbols.iter().filter(|s| s.as_str() == "#2").count(), 1);
    verify_spans_monotonic_and_exact(lead, &out_lead.symbol_spans, &out_lead.symbols);

    // `#2` after punctuation: `，（原定九点）` -> `,` without following `#2`
    let after_punct = "好的，（原定九点）改到十点。";
    let out_after = fe.frontend(after_punct);
    assert!(
        !out_after.symbols.windows(2).any(|w| w == [",", "#2"]),
        "must not emit `, #2` in {after_punct:?}: {:?}",
        out_after.symbols
    );
    assert_eq!(out_after.symbols.iter().filter(|s| s.as_str() == "#2").count(), 1);
    verify_spans_monotonic_and_exact(after_punct, &out_after.symbol_spans, &out_after.symbols);

    // `#2` before punctuation: `（原定九点），` -> `#2` before `,` popped
    let before_punct = "明天的会议（原定九点），改到十点。";
    let out_before = fe.frontend(before_punct);
    assert!(
        !out_before.symbols.windows(2).any(|w| w == ["#2", ","]),
        "must not emit `#2 ,` in {before_punct:?}: {:?}",
        out_before.symbols
    );
    assert_eq!(out_before.symbols.iter().filter(|s| s.as_str() == "#2").count(), 1);
    verify_spans_monotonic_and_exact(before_punct, &out_before.symbol_spans, &out_before.symbols);

    // Trailing `#2` before terminal punctuation: `好的（谢谢）！` -> `好的 #2 谢谢 !`
    let before_excl = "好的（谢谢）！";
    let out_excl = fe.frontend(before_excl);
    assert!(
        !out_excl.symbols.windows(2).any(|w| w == ["#2", "!"]),
        "must not emit `#2 !` in {before_excl:?}: {:?}",
        out_excl.symbols
    );
    assert_eq!(out_excl.symbols.iter().filter(|s| s.as_str() == "#2").count(), 1);
    verify_spans_monotonic_and_exact(before_excl, &out_excl.symbol_spans, &out_excl.symbols);

    // Quotation marks and book-title marks must NOT emit `#2`
    for quoted in ["这个“算法”很好用。", "这个「算法」很好用。", "我喜欢《三体》这本书。"] {
        let out = fe.frontend(quoted);
        assert!(
            !out.symbols.iter().any(|s| s == "#2"),
            "quotes must stay fluent without `#2` in {quoted:?}: {:?}",
            out.symbols
        );
        verify_spans_monotonic_and_exact(quoted, &out.symbol_spans, &out.symbols);
    }
}

#[test]
fn inter_hanzi_whitespace_emits_pause_without_affecting_latin_or_punct() {
    let fe = ZhFrontend::new();

    for text in ["你吃饭了吗 外面下雨了", "我先走了 明天见", "好的\u{3000}没问题", "好的   没问题"] {
        let out = fe.frontend(text);
        assert_eq!(
            out.symbols.iter().filter(|s| s.as_str() == "#2").count(),
            1,
            "expected exactly 1 `#2` for inter-Hanzi space in {text:?}, got {:?}",
            out.symbols
        );
        verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
    }

    // Latin / digits / punctuation spaces must emit ZERO `#2`
    for text in [
        "App Store",
        "iOS 18",
        "AI Agent",
        "Wi-Fi 7",
        "打开 App Store",
        "升级到 iOS 18 系统",
        "你好， 世界",
        "你好 ，世界",
        "  你好  ",
    ] {
        let out = fe.frontend(text);
        assert!(
            !out.symbols.iter().any(|s| s == "#2"),
            "must not emit `#2` for {text:?}, got {:?}",
            out.symbols
        );
        verify_spans_monotonic_and_exact(text, &out.symbol_spans, &out.symbols);
    }
}

#[cfg(feature = "neural-yomi")]
#[test]
fn neural_yomi_handles_all_dialogue_punctuation_patterns() {
    let Ok(gguf_path) = std::env::var("MILI_YOMI_ZH_GGUF") else {
        eprintln!("MILI_YOMI_ZH_GGUF not set; skipping neural dialogue punctuation test");
        return;
    };
    let yomi = zh_frontend::MiliYomiZh::from_file(std::path::Path::new(&gguf_path))
        .unwrap_or_else(|e| panic!("failed to load {gguf_path}: {e}"));
    let fe = ZhFrontend::new();

    let cases = [
        "我喜欢看书；他也喜欢。",
        "好呀～明天见哦！",
        "嗯～让我想想。",
        "明天的会议（原定九点）改到十点了。",
        "（注）开始。",
        "好的，（原定九点），改到十点了。",
        "好的（谢谢）！",
        "你吃饭了吗 外面下雨了",
        "好的\u{3000}没问题",
        "嗯，好",
        "他说：“你吃饭了吗？”我点点头。",
        "打开 App Store 升级 iOS 18",
        "预算大概10~20万元。",
    ];

    for text in cases {
        let single = fe.to_zh_l1_with_neural(text, &yomi);
        assert!(!single.symbols.is_empty(), "empty output for {text:?}");
        verify_spans_monotonic_and_exact(text, &single.symbol_spans, &single.symbols);

        let sents = fe.frontend_sentences_with_neural(text, 60, &yomi);
        assert!(!sents.is_empty(), "empty sentence outputs for {text:?}");
        let durs: Vec<Vec<usize>> = sents.iter().map(|s| vec![2usize; s.symbols.len()]).collect();
        let pairs: Vec<(&[Option<TextSpan>], &[usize])> = sents
            .iter()
            .zip(durs.iter())
            .map(|(s, d)| (s.symbol_spans.as_slice(), d.as_slice()))
            .collect();
        let segs = align_sentence_durations(text, &pairs, 24_000, 240)
            .unwrap_or_else(|e| panic!("align_sentence_durations failed for {text:?}: {e}"));
        assert!(!segs.is_empty());
    }

    // Verify specific neural behaviors on key dialogue patterns
    let semi = fe.to_zh_l1_with_neural("我喜欢看书；他也喜欢。", &yomi);
    assert!(semi.symbols.iter().any(|s| s == ","));

    let paren = fe.to_zh_l1_with_neural("明天的会议（原定九点）改到十点了。", &yomi);
    assert!(paren.symbols.iter().filter(|s| s.as_str() == "#2").count() >= 2);

    let excl = fe.to_zh_l1_with_neural("好的（谢谢）！", &yomi);
    assert!(!excl.symbols.windows(2).any(|w| w == ["#2", "!"]));

    let app = fe.to_zh_l1_with_neural("App Store", &yomi);
    assert!(!app.symbols.iter().any(|s| s == "#2"));

    let range = fe.to_zh_l1_with_neural("10~20", &yomi);
    assert!(!range.symbols.iter().any(|s| s == "#2"));
}
