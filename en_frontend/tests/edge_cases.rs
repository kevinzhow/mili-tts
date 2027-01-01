use std::io::Write;
use std::process::{Command, Stdio};

use en_frontend::homograph::{NeuralYomiEn, ResolutionSource};
use en_frontend::oov::NeuralOovG2p;
use en_frontend::symbols::{
    is_consonant, is_non_phone, is_vowel, parse_arpa_seq, symbol_id, Phone, NOT_PHONES,
    PITCH_VALUES, SYMBOL_COUNT, VOWELS,
};
use en_frontend::{align_durations, align_sentence_durations, EnFrontend};

fn assert_valid_en_l1(fe: &EnFrontend, text: &str) {
    let out = fe.frontend(text);
    assert!(!out.symbols.is_empty(), "empty symbols for {text:?}");
    assert_eq!(out.symbols.len(), out.stress.len());
    assert_eq!(out.symbols.len(), out.spans.len());
    assert_eq!(out.symbols.first().map(|s| s.as_str()), Some("<bos>"));
    assert_eq!(out.symbols.last().map(|s| s.as_str()), Some("<eos>"));
    for (sym, &st) in out.symbols.iter().zip(out.stress.iter()) {
        assert_ne!(sym, "<unk>", "unexpected <unk> in {text:?}: {:?}", out.symbols);
        let id = symbol_id(sym).unwrap_or_else(|| panic!("unknown symbol {sym:?} in {text:?}"));
        if is_vowel(id) {
            assert!((1..=3).contains(&st), "vowel {sym} has invalid stress {st} in {text:?}");
        } else {
            assert_eq!(st, 0, "non-vowel {sym} has non-zero stress {st} in {text:?}");
            assert!(is_consonant(id) || is_non_phone(id));
        }
    }
    // Check that all spans slice cleanly via `align_durations`.
    let durs = vec![4usize; out.symbols.len()];
    let segs = align_durations(text, &out.spans, &durs, 24_000, 256)
        .unwrap_or_else(|e| panic!("span alignment failed for {text:?}: {e}"));
    assert!(!segs.is_empty());
}

fn word_arpa(fe: &EnFrontend, text: &str, lookup: &str) -> Vec<String> {
    let det = fe.frontend_detailed(text);
    det.words
        .into_iter()
        .find(|w| w.lookup == lookup)
        .unwrap_or_else(|| panic!("word {lookup:?} not found in {text:?}"))
        .arpa
}

fn all_word_arpa(fe: &EnFrontend, text: &str, lookup: &str) -> Vec<Vec<String>> {
    let det = fe.frontend_detailed(text);
    det.words
        .into_iter()
        .filter(|w| w.lookup == lookup)
        .map(|w| w.arpa)
        .collect()
}

#[test]
fn cat0_inventory_constants_exact() {
    assert_eq!(SYMBOL_COUNT, 52);
    assert_eq!(PITCH_VALUES, 4);
    assert_eq!(NOT_PHONES.len(), 12);
    assert_eq!(VOWELS.len(), 15);
}

#[test]
fn cat1_homographs_contextual() {
    let fe = EnFrontend::new();

    // read: present vs past
    assert_eq!(word_arpa(&fe, "I will read the book.", "read"), vec!["R", "IY1", "D"]);
    assert_eq!(word_arpa(&fe, "I read the book yesterday.", "read"), vec!["R", "EH1", "D"]);
    assert_eq!(word_arpa(&fe, "She has read it already.", "read"), vec!["R", "EH1", "D"]);

    // lead: verb/front vs metal
    assert_eq!(word_arpa(&fe, "She will lead the team.", "lead"), vec!["L", "IY1", "D"]);
    assert_eq!(word_arpa(&fe, "The old lead pipes were heavy.", "lead"), vec!["L", "EH1", "D"]);

    // live: verb vs adjective
    assert_eq!(word_arpa(&fe, "We live in Tokyo.", "live"), vec!["L", "IH1", "V"]);
    assert_eq!(word_arpa(&fe, "Watch the live broadcast tonight.", "live"), vec!["L", "AY1", "V"]);

    // close: verb vs adjective
    assert_eq!(word_arpa(&fe, "Please close the door.", "close"), vec!["K", "L", "OW1", "Z"]);
    assert_eq!(word_arpa(&fe, "Stay very close to me.", "close"), vec!["K", "L", "OW1", "S"]);

    // wind: air vs coil
    assert_eq!(word_arpa(&fe, "The cold wind blew hard.", "wind"), vec!["W", "IH1", "N", "D"]);
    assert_eq!(word_arpa(&fe, "Remember to wind up the clock.", "wind"), vec!["W", "AY1", "N", "D"]);

    // tear: rip vs drop
    assert_eq!(word_arpa(&fe, "Do not tear down the wall.", "tear"), vec!["T", "EH1", "R"]);
    assert_eq!(word_arpa(&fe, "She shed a single tear.", "tear"), vec!["T", "IH1", "R"]);

    // minute: time vs tiny
    assert_eq!(word_arpa(&fe, "Wait just a minute please.", "minute"), vec!["M", "IH1", "N", "AH0", "T"]);
    assert_eq!(word_arpa(&fe, "Examine it in minute detail.", "minute"), vec!["M", "AY0", "N", "UW1", "T"]);

    // use: noun vs verb
    assert_eq!(word_arpa(&fe, "Make good use of your time.", "use"), vec!["Y", "UW1", "S"]);
    assert_eq!(word_arpa(&fe, "We use Rust every day.", "use"), vec!["Y", "UW1", "Z"]);

    // house: noun vs verb
    assert_eq!(word_arpa(&fe, "The old house was quiet.", "house"), vec!["HH", "AW1", "S"]);
    assert_eq!(word_arpa(&fe, "The museum will house the artifacts.", "house"), vec!["HH", "AW1", "Z"]);

    // Polish vs polish
    assert_eq!(word_arpa(&fe, "I love Polish dumplings.", "polish"), vec!["P", "OW1", "L", "IH0", "SH"]);
    assert_eq!(word_arpa(&fe, "Use fresh shoe polish.", "polish"), vec!["P", "AA1", "L", "IH0", "SH"]);

    // bow, bass, row, wound
    assert_eq!(word_arpa(&fe, "She tied a silk bow.", "bow"), vec!["B", "OW1"]);
    assert_eq!(word_arpa(&fe, "Take a deep bow.", "bow"), vec!["B", "AW1"]);
    assert_eq!(word_arpa(&fe, "He plays the electric bass guitar.", "bass"), vec!["B", "EY1", "S"]);
    assert_eq!(word_arpa(&fe, "We caught a striped bass in the lake.", "bass"), vec!["B", "AE1", "S"]);
    assert_eq!(word_arpa(&fe, "Sit in the front row.", "row"), vec!["R", "OW1"]);
    assert_eq!(word_arpa(&fe, "They had a bitter row over money.", "row"), vec!["R", "AW1"]);
    assert_eq!(word_arpa(&fe, "The deep wound healed slowly.", "wound"), vec!["W", "UW1", "N", "D"]);
    assert_eq!(word_arpa(&fe, "He tightly wound up the rope.", "wound"), vec!["W", "AW1", "N", "D"]);
}

#[test]
fn cat1_live_adverbial_and_verb_guards() {
    let fe = EnFrontend::new();
    let verb = vec!["L", "IH1", "V"];
    let adv_adj = vec!["L", "AY1", "V"];

    // Multi-occurrence sentences: 1st "live" is VERB (/lɪv/), 2nd "live" is adverbial (/laɪv/)
    for sent in [
        "I live in your browser, and you can hear me live.",
        "I live in your browser, and now you can hear me live!",
        "I live in your browser, so you can hear me live.",
    ] {
        assert_eq!(
            all_word_arpa(&fe, sent, "live"),
            vec![verb.clone(), adv_adj.clone()],
            "failed on {sent:?}"
        );
    }

    // Sibling adverbial / object-complement /laɪv/ patterns
    for sent in [
        "You can watch it live.",
        "Try it live in your browser.",
        "We broadcast the concert live from Tokyo.",
        "She performed live on stage.",
    ] {
        assert_eq!(
            word_arpa(&fe, sent, "live"),
            adv_adj,
            "expected /laɪv/ on {sent:?}"
        );
    }

    // Anti-overfitting guard sentences: MUST stay VERB (/lɪv/)
    for sent in [
        "Let me live.",
        "Help it live.",
        "Watch them live their lives.",
        "This is where people like me live.",
        "They live on stage six months a year.",
    ] {
        assert_eq!(
            word_arpa(&fe, sent, "live"),
            verb,
            "expected /lɪv/ on {sent:?}"
        );
    }
}

#[test]
fn cat2_noun_verb_stress_shift() {
    let fe = EnFrontend::new();

    // Same sentence with verb + noun ("to present a present")
    let presents = all_word_arpa(&fe, "I want to present a present.", "present");
    assert_eq!(presents.len(), 2);
    assert_eq!(presents[0], vec!["P", "R", "IH0", "Z", "EH1", "N", "T"]); // verb
    assert_eq!(presents[1], vec!["P", "R", "EH1", "Z", "AH0", "N", "T"]); // noun

    // record
    let records = all_word_arpa(&fe, "We will record a new record.", "record");
    assert_eq!(records[0], vec!["R", "IH0", "K", "AO1", "R", "D"]);
    assert_eq!(records[1], vec!["R", "EH1", "K", "ER0", "D"]);

    // project
    let projects = all_word_arpa(&fe, "They project the project will finish.", "project");
    assert_eq!(projects[0], vec!["P", "R", "AH0", "JH", "EH1", "K", "T"]);
    assert_eq!(projects[1], vec!["P", "R", "AA1", "JH", "EH0", "K", "T"]);

    // object, permit, contract, refuse, desert
    assert_eq!(word_arpa(&fe, "I object to that ruling.", "object"), vec!["AH0", "B", "JH", "EH1", "K", "T"]);
    assert_eq!(word_arpa(&fe, "A bright object appeared.", "object"), vec!["AA1", "B", "JH", "EH0", "K", "T"]);
    assert_eq!(word_arpa(&fe, "They will permit entry.", "permit"), vec!["P", "ER0", "M", "IH1", "T"]);
    assert_eq!(word_arpa(&fe, "Get a parking permit.", "permit"), vec!["P", "ER1", "M", "IH0", "T"]);
    assert_eq!(word_arpa(&fe, "Metals contract in the cold.", "contract"), vec!["K", "AH0", "N", "T", "R", "AE1", "K", "T"]);
    assert_eq!(word_arpa(&fe, "Sign the legal contract.", "contract"), vec!["K", "AA1", "N", "T", "R", "AE2", "K", "T"]);
    assert_eq!(word_arpa(&fe, "They refuse to leave.", "refuse"), vec!["R", "IH0", "F", "Y", "UW1", "Z"]);
    assert_eq!(word_arpa(&fe, "The household refuse bin is full.", "refuse"), vec!["R", "EH1", "F", "Y", "UW0", "S"]);
    assert_eq!(word_arpa(&fe, "Never desert your post.", "desert"), vec!["D", "IH0", "Z", "ER1", "T"]);
    assert_eq!(word_arpa(&fe, "The desert was quiet.", "desert"), vec!["D", "EH1", "Z", "ER0", "T"]);
}

#[test]
fn cat3_acronyms_case_sensitive_and_pronounceable() {
    let fe = EnFrontend::new();

    // Pronounceable acronyms
    assert_eq!(word_arpa(&fe, "NASA launched a rocket.", "nasa"), vec!["N", "AE1", "S", "AH0"]);
    assert_eq!(word_arpa(&fe, "Parse the JSON with CUDA and WASM.", "json"), vec!["JH", "EY1", "S", "AA0", "N"]);
    assert_eq!(word_arpa(&fe, "Parse the JSON with CUDA and WASM.", "cuda"), vec!["K", "UW1", "D", "AH0"]);
    assert_eq!(word_arpa(&fe, "Parse the JSON with CUDA and WASM.", "wasm"), vec!["W", "AA1", "Z", "AH0", "M"]);

    // Letter-spelled acronyms
    assert_eq!(word_arpa(&fe, "Call the API on a GPU.", "api"), vec!["EY2", "P", "IY2", "AY1"]);
    assert_eq!(word_arpa(&fe, "Call the API on a GPU.", "gpu"), vec!["JH", "IY2", "P", "IY2", "Y", "UW1"]);
    assert_eq!(word_arpa(&fe, "An LED blinked.", "led"), vec!["EH2", "L", "IY2", "D", "IY1"]);

    // Plural acronyms with voicing assimilation
    let apis = word_arpa(&fe, "Modern APIs scale.", "apis");
    assert_eq!(apis.last().map(|s| s.as_str()), Some("Z"));

    // Case-sensitive guards: US vs us, IT vs it, AM vs am, PM
    assert_eq!(word_arpa(&fe, "Made in the US.", "us"), vec!["Y", "UW2", "EH1", "S"]);
    assert_eq!(word_arpa(&fe, "Come with us.", "us"), vec!["AH1", "S"]);
    assert_eq!(word_arpa(&fe, "She works in IT.", "it"), vec!["AY2", "T", "IY1"]);
    assert_eq!(word_arpa(&fe, "Look at it.", "it"), vec!["IH1", "T"]);
    assert_eq!(word_arpa(&fe, "Wake up at 8 AM.", "am"), vec!["EY2", "EH1", "M"]);
    assert_eq!(word_arpa(&fe, "I am ready.", "am"), vec!["AE1", "M"]);
    assert_eq!(word_arpa(&fe, "Meet at 3:05 PM.", "pm"), vec!["P", "IY2", "EH1", "M"]);
}

#[test]
fn cat4_oov_morphology_voicing_and_tech_overrides() {
    let fe = EnFrontend::new();

    // Tech overrides
    for sent in [
        "Claude and Anthropic built Cursor on macOS and iOS.",
        "Run PyTorch on Nvidia CUDA with Kubernetes and PostgreSQL.",
        "Export GGUF and ONNX models for Mili and Oyomi over Wi-Fi.",
        "Miyazaki founded Studio Ghibli.",
    ] {
        assert_valid_en_l1(&fe, sent);
    }
    let det = fe.frontend_detailed("Anthropic Kubernetes PostgreSQL Ghibli Oyomi");
    for w in &det.words {
        assert!(w.is_override, "expected override for {:?}", w.surface);
    }

    // Morphological voicing assimilation on OOV tech/novel words
    let det_s = fe.frontend_detailed("reblits rebligs reblishes");
    assert_valid_en_l1(&fe, "reblits rebligs reblishes");
    assert!(!det_s.output.oov_words.is_empty());

    // Prefix + suffix + possessive on known/override stems
    let det_m = fe.frontend_detailed("unquantized kubernetes's pretokenizing");
    for w in &det_m.words {
        assert_eq!(w.source, ResolutionSource::OovMorph, "expected OovMorph for {:?}", w.surface);
    }
    // Check `kubernetes's` ends with `IH0 Z` (sibilant `Z` + `'s` -> `IH0 Z`)
    let kube_poss = &det_m.words[1].arpa;
    assert_eq!(&kube_poss[kube_poss.len() - 2..], &["IH0", "Z"]);

    // Arbitrary novel OOV word hits NRL fallback with 0 <unk>
    let det_nrl = fe.frontend_detailed("The florbulation of zorbification worked.");
    assert_valid_en_l1(&fe, "The florbulation of zorbification worked.");
    assert!(det_nrl
        .words
        .iter()
        .any(|w| w.lookup == "zorbification" && w.source == ResolutionSource::OovRule));
}

#[test]
fn cat5_complex_english_tn() {
    let fe = EnFrontend::new();

    let lookups = |s: &str| -> Vec<String> {
        fe.frontend_detailed(s).words.into_iter().map(|w| w.lookup).collect()
    };

    // Years vs $1,998 currency
    assert_eq!(lookups("In 1998 and 2005 and 2026."), vec!["in", "nineteen", "ninety", "eight", "and", "two", "thousand", "five", "and", "twenty", "twenty", "six"]);
    assert_eq!(lookups("The 1900s cost $1,998."), vec!["the", "nineteen", "hundreds", "cost", "one", "thousand", "nine", "hundred", "ninety", "eight", "dollars"]);

    // Currencies, percentages, tech symbols
    assert_eq!(lookups("$12.50, £5, €20, $1.5M, 100%."), vec!["twelve", "dollars", "and", "fifty", "cents", "five", "pounds", "twenty", "euros", "one", "point", "five", "million", "dollars", "one", "hundred", "percent"]);
    assert_eq!(lookups("C++ and C# ranked #1."), vec!["c", "plus", "plus", "and", "c", "sharp", "ranked", "number", "one"]);

    // Dates, times, versions, fractions, ordinals, decimals
    assert_eq!(lookups("2026-12-29"), vec!["december", "twenty", "ninth", "twenty", "twenty", "six"]);
    assert_eq!(lookups("Dec. 29, 2026"), vec!["december", "twenty", "ninth", "twenty", "twenty", "six"]);
    assert_eq!(lookups("3:05 PM and 14:30"), vec!["three", "oh", "five", "pm", "and", "fourteen", "thirty"]);
    assert_eq!(lookups("v2.14.1"), vec!["version", "two", "point", "fourteen", "point", "one"]);
    assert_eq!(lookups("3/4 of the 21st pie is 3.14"), vec!["three", "quarters", "of", "the", "twenty", "first", "pie", "is", "three", "point", "one", "four"]);

    // URLs, emails, file paths
    let url_l = lookups("Visit https://example.com/docs or email dev@example.com for /usr/bin/app.");
    assert!(url_l.contains(&"https".to_string()));
    assert!(url_l.contains(&"dot".to_string()));
    assert!(url_l.contains(&"at".to_string()));
    assert!(url_l.contains(&"slash".to_string()));

    // Roman numerals without mangling pronoun I
    assert_eq!(lookups("I read Chapter IV on World War II and Henry VIII."), vec!["i", "read", "chapter", "four", "on", "world", "war", "two", "and", "henry", "the", "eighth"]);

    // Abbreviations, St. Louis vs Main St., units, diacritics, contractions
    assert_eq!(lookups("Dr. Smith met Prof. Lee in St. Louis near Main St."), vec!["doctor", "smith", "met", "professor", "lee", "in", "saint", "louis", "near", "main", "street"]);
    assert_eq!(lookups("100 km/h at 25°C and 16 GB."), vec!["one", "hundred", "kilometers", "per", "hour", "at", "twenty", "five", "degrees", "celsius", "and", "sixteen", "gigabytes"]);
    assert_valid_en_l1(&fe, "Don't forget café, naïve, résumé, jalapeño, I'll, we've, o'clock, James's, and dogs'.");
}

#[test]
fn cat6_the_phoneme_based_allomorphy() {
    let fe = EnFrontend::new();

    // Prevocalic (first PHONEME is vowel) -> DH IY0
    for phrase in [
        "the apple",
        "the hour",
        "the honest man",
        "the MBA program",
        "the LED indicator",
    ] {
        assert_eq!(
            word_arpa(&fe, phrase, "the"),
            vec!["DH", "IY0"],
            "expected prevocalic DH IY0 for {phrase:?}"
        );
    }

    // Preconsonantal (first PHONEME is consonant) -> DH AH0
    for phrase in [
        "the book",
        "the university",
        "the one",
        "the European union",
        "the US market",
    ] {
        assert_eq!(
            word_arpa(&fe, phrase, "the"),
            vec!["DH", "AH0"],
            "expected preconsonantal DH AH0 for {phrase:?}"
        );
    }
}

#[test]
fn cat7_weak_forms_and_strong_form_guards() {
    let fe = EnFrontend::new();

    // Non-clause-final weak form vs clause-final strong form vs ALL-CAPS strong form
    assert_eq!(word_arpa(&fe, "I can go now.", "can"), vec!["K", "AH0", "N"]);
    assert_eq!(word_arpa(&fe, "Yes, I can.", "can"), vec!["K", "AE1", "N"]);
    assert_eq!(word_arpa(&fe, "Yes, I CAN go.", "can"), vec!["K", "AE1", "N"]);

    // a / an weak forms
    assert_eq!(word_arpa(&fe, "A book and an apple.", "a"), vec!["AH0"]);
    assert_eq!(word_arpa(&fe, "A book and an apple.", "an"), vec!["AH0", "N"]);

    // to before vowel vs consonant vs clause-final
    assert_eq!(word_arpa(&fe, "Ready to eat.", "to"), vec!["T", "UW0"]);
    assert_eq!(word_arpa(&fe, "Ready to go.", "to"), vec!["T", "AH0"]);
    assert_eq!(word_arpa(&fe, "I want to.", "to"), vec!["T", "UW1"]);
}

#[test]
fn cat8_spans_prosodic_restraint_hooks_and_cli() {
    let fe = EnFrontend::new();

    // Prosodic break restraint: NO `#1` inserted between every word!
    let out = fe.frontend("The quick brown fox jumps over the lazy dog.");
    assert!(
        !out.symbols.contains(&"#1".to_string()),
        "must not insert #1 between every English word: {:?}",
        out.symbols
    );
    assert_valid_en_l1(&fe, "The quick brown fox jumps over the lazy dog.");

    // Colon pause maps to `…`, spaced hyphen maps to `—` (never a word)
    let colon_out = fe.frontend("Remember this: stay calm.");
    assert!(colon_out.symbols.contains(&"…".to_string()));
    assert!(!colon_out.symbols.contains(&"#2".to_string()));
    let dash_det = fe.frontend_detailed("Factors - In this mode you find factors.");
    assert!(dash_det.output.symbols.contains(&"—".to_string()));
    assert!(!dash_det.words.iter().any(|w| w.lookup == "-"));

    // UTF-16 span accuracy with emojis (surrogate pairs) + accented chars across multiple sentences
    let para = "Hi 😀 café! Dr. Smith went to St. Louis.";
    let sents = fe.frontend_sentences(para, 200);
    assert_eq!(sents.len(), 2);
    let durs0 = vec![5usize; sents[0].symbols.len()];
    let durs1 = vec![5usize; sents[1].symbols.len()];
    let segs = align_sentence_durations(
        para,
        &[(&sents[0].spans, &durs0), (&sents[1].spans, &durs1)],
        24_000,
        256,
    )
    .unwrap();
    let cafe_seg = segs.iter().find(|s| s.text == "café").expect("café span");
    // "Hi " = 3 utf16, "😀" = 2 utf16, " " = 1 utf16 -> "café" starts at utf16 6, char 5!
    assert_eq!(cafe_seg.char_start, 5);
    assert_eq!(cafe_seg.utf16_start, 6);
    assert_eq!(cafe_seg.utf16_end, 10);

    // Neural hooks test
    struct MockYomi;
    impl NeuralYomiEn for MockYomi {
        fn disambiguate(&self, words: &[&str]) -> Vec<Option<Vec<Phone>>> {
            words
                .iter()
                .map(|&w| {
                    if w == "read" {
                        parse_arpa_seq("R EH1 D")
                    } else {
                        None
                    }
                })
                .collect()
        }
    }
    struct MockOov;
    impl NeuralOovG2p for MockOov {
        fn predict(&self, word: &str) -> Option<Vec<Phone>> {
            if word == "zorbix" {
                parse_arpa_seq("Z AO1 R B IH0 K S")
            } else {
                None
            }
        }
    }
    let hooked = fe.frontend_with_hooks("I read zorbix.", Some(&MockYomi), Some(&MockOov));
    assert_eq!(hooked.words[1].source, ResolutionSource::NeuralYomi);
    assert_eq!(hooked.words[1].arpa, vec!["R", "EH1", "D"]);
    assert_eq!(hooked.words[2].source, ResolutionSource::NeuralYomi);
    assert_eq!(hooked.words[2].arpa, vec!["Z", "AO1", "R", "B", "IH0", "K", "S"]);

    // CLI `--batch-jsonl` and `--mfa-dict` smoke test
    let bin = env!("CARGO_BIN_EXE_en-frontend");
    let input = "{\"id\":\"s1\",\"text\":\"The apple and the book.\"}\n{\"id\":2,\"text\":\"NASA uses CUDA.\"}\n";

    let mut child = Command::new(bin)
        .arg("--batch-jsonl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn en-frontend --batch-jsonl");
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let res = child.wait_with_output().unwrap();
    assert!(res.status.success());
    let stdout = String::from_utf8(res.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2);
    let j0: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(j0["id"], "s1");
    assert_eq!(j0["symbols"][0], "<bos>");
    let j1: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(j1["id"], 2);

    let mut child_mfa = Command::new(bin)
        .arg("--mfa-dict")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn en-frontend --mfa-dict");
    child_mfa.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let res_mfa = child_mfa.wait_with_output().unwrap();
    assert!(res_mfa.status.success());
    let mfa_out = String::from_utf8(res_mfa.stdout).unwrap();
    assert!(mfa_out.contains("apple\tAE1 P AH0 L\n"), "mfa_out:\n{mfa_out}");
    assert!(mfa_out.contains("the\tDH AH0\n"), "mfa_out:\n{mfa_out}");
    assert!(mfa_out.contains("the\tDH IY0\n"), "mfa_out:\n{mfa_out}");
    assert!(mfa_out.contains("cuda\tK UW1 D AH0\n"), "mfa_out:\n{mfa_out}");
}

#[test]
fn issue_15_codex_stress_and_common_names() {
    let fe = EnFrontend::new();

    let codex = fe.frontend("codex");
    assert_eq!(codex.arpa, vec!["K", "OW1", "D", "EH2", "K", "S"]);

    let codices = fe.frontend("codices");
    assert_eq!(
        codices.arpa,
        vec!["K", "OW1", "D", "IH0", "S", "IY2", "Z"]
    );

    let david = fe.frontend("David");
    assert_eq!(david.arpa, vec!["D", "EY1", "V", "IH0", "D"]);

    let michael = fe.frontend("Michael");
    assert_eq!(michael.arpa, vec!["M", "AY1", "K", "AH0", "L"]);

    let meeting = fe.frontend("meeting");
    assert_eq!(meeting.arpa, vec!["M", "IY1", "T", "IH0", "NG"]);
}
