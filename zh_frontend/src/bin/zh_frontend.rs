use std::collections::HashMap;
use std::fs::File;
use std::hint::black_box;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
#[cfg(feature = "neural-yomi")]
use std::path::Path;
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;

#[cfg(feature = "neural-yomi")]
use zh_frontend::MiliYomiZh;
use zh_frontend::ZhFrontend;

#[cfg(feature = "neural-yomi")]
fn run_batch_jsonl(fe: &ZhFrontend, yomi: Option<&MiliYomiZh>) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        let text = if trimmed.starts_with('{') {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
                map.get("text")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| trimmed.to_string())
            } else {
                trimmed.to_string()
            }
        } else {
            trimmed.to_string()
        };

        let result = match yomi {
            Some(m) => fe.to_zh_l1_with_neural(&text, m),
            None => fe.frontend(&text),
        };
        serde_json::to_writer(&mut out, &result)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}

#[cfg(not(feature = "neural-yomi"))]
fn run_batch_jsonl(fe: &ZhFrontend) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        let text = if trimmed.starts_with('{') {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
                map.get("text")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| trimmed.to_string())
            } else {
                trimmed.to_string()
            }
        } else {
            trimmed.to_string()
        };

        let result = fe.frontend(&text);
        serde_json::to_writer(&mut out, &result)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}

/// Parse one CPP sentence line containing `▁<target_char>▁` into `(clean_sent, char_idx, target_char)`.
fn parse_cpp_line(line: &str) -> Option<(String, usize, char)> {
    const MARKER: char = '▁';
    let chars: Vec<char> = line.chars().collect();
    let first = chars.iter().position(|&c| c == MARKER)?;
    let target = *chars.get(first + 1)?;
    let second = first + 2;
    if chars.get(second) != Some(&MARKER) {
        return None;
    }
    let mut clean = String::with_capacity(line.len());
    for (idx, &c) in chars.iter().enumerate() {
        if idx != first && idx != second {
            clean.push(c);
        }
    }
    Some((clean, first, target))
}

#[derive(Serialize)]
struct ErrorPattern {
    character: char,
    gold: String,
    pred: String,
    count: usize,
    examples: Vec<String>,
}

#[derive(Serialize)]
struct CppEvalReport {
    total: usize,
    correct: usize,
    errors: usize,
    accuracy: f64,
    elapsed_ms: f64,
    top_errors: Vec<ErrorPattern>,
}

fn run_cpp_eval(fe: &ZhFrontend, sent_path: &str, lb_path: &str, top_n: usize) -> io::Result<()> {
    let sents: Vec<String> = BufReader::new(File::open(sent_path)?)
        .lines()
        .collect::<io::Result<_>>()?;
    let labels: Vec<String> = BufReader::new(File::open(lb_path)?)
        .lines()
        .collect::<io::Result<_>>()?;

    assert_eq!(
        sents.len(),
        labels.len(),
        "sent ({}) and label ({}) line counts differ",
        sents.len(),
        labels.len()
    );

    let start = Instant::now();
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut err_map: HashMap<(char, String, String), (usize, Vec<String>)> = HashMap::new();

    for (sent_raw, gold_raw) in sents.iter().zip(labels.iter()) {
        let gold = gold_raw.trim();
        let Some((clean, char_idx, target_char)) = parse_cpp_line(sent_raw.trim()) else {
            continue;
        };
        total += 1;
        let pred = fe.predict_char_pinyin_cpp(&clean, char_idx);
        if pred == gold {
            correct += 1;
        } else {
            let entry = err_map
                .entry((target_char, gold.to_string(), pred))
                .or_insert_with(|| (0, Vec::new()));
            entry.0 += 1;
            if entry.1.len() < 3 {
                let chars: Vec<char> = clean.chars().collect();
                let lo = char_idx.saturating_sub(8);
                let hi = (char_idx + 9).min(chars.len());
                let ctx: String = chars[lo..hi].iter().collect();
                entry.1.push(ctx);
            }
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let mut patterns: Vec<ErrorPattern> = err_map
        .into_iter()
        .map(|((ch, gold, pred), (count, examples))| ErrorPattern {
            character: ch,
            gold,
            pred,
            count,
            examples,
        })
        .collect();
    patterns.sort_by(|a, b| b.count.cmp(&a.count));
    patterns.truncate(top_n);

    let report = CppEvalReport {
        total,
        correct,
        errors: total - correct,
        accuracy: if total > 0 {
            (correct as f64) * 100.0 / (total as f64)
        } else {
            0.0
        },
        elapsed_ms,
        top_errors: patterns,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Serialize)]
struct BenchRun {
    run: usize,
    iters: usize,
    total_ms: f64,
    mean_us: f64,
    median_us: f64,
    p95_us: f64,
    total_symbols: usize,
    total_pinyin: usize,
    errors: usize,
}

#[derive(Serialize)]
struct BenchReport {
    init_ms: f64,
    sentences_loaded: usize,
    warmup: usize,
    iters: usize,
    runs: usize,
    per_run: Vec<BenchRun>,
    median_of_medians_us: f64,
    median_range_us: [f64; 2],
    median_of_means_us: f64,
    mean_range_us: [f64; 2],
    median_of_p95_us: f64,
    p95_range_us: [f64; 2],
    total_errors: usize,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_bench(
    fe: &ZhFrontend,
    init_ms: f64,
    text_path: &str,
    warmup: usize,
    iters: usize,
    runs: usize,
) -> io::Result<()> {
    let raw_lines: Vec<String> = BufReader::new(File::open(text_path)?)
        .lines()
        .collect::<io::Result<_>>()?;
    let sentences: Vec<String> = raw_lines
        .into_iter()
        .map(|l| l.replace('▁', "").trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!sentences.is_empty(), "benchmark input file is empty");

    for i in 0..warmup {
        let s = &sentences[i % sentences.len()];
        black_box(fe.frontend(s));
    }

    let mut per_run = Vec::with_capacity(runs);
    let mut total_errors = 0usize;

    for r in 0..runs {
        let mut lat_us: Vec<f64> = Vec::with_capacity(iters);
        let mut total_symbols = 0usize;
        let mut total_pinyin = 0usize;
        let mut errors = 0usize;

        let run_start = Instant::now();
        for i in 0..iters {
            let s = &sentences[i % sentences.len()];
            let t0 = Instant::now();
            let out = black_box(fe.frontend(black_box(s)));
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            lat_us.push(dt);
            if out.symbols.len() != out.tones.len() || out.symbols.is_empty() {
                errors += 1;
            }
            total_symbols += out.symbols.len();
            total_pinyin += out.pinyin.len();
        }
        let total_ms = run_start.elapsed().as_secs_f64() * 1000.0;
        let mean_us = (total_ms * 1000.0) / (iters as f64);
        lat_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_us = percentile(&lat_us, 0.50);
        let p95_us = percentile(&lat_us, 0.95);
        total_errors += errors;

        per_run.push(BenchRun {
            run: r + 1,
            iters,
            total_ms,
            mean_us,
            median_us,
            p95_us,
            total_symbols,
            total_pinyin,
            errors,
        });
    }

    let mut medians: Vec<f64> = per_run.iter().map(|r| r.median_us).collect();
    let mut means: Vec<f64> = per_run.iter().map(|r| r.mean_us).collect();
    let mut p95s: Vec<f64> = per_run.iter().map(|r| r.p95_us).collect();
    medians.sort_by(|a, b| a.partial_cmp(b).unwrap());
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    p95s.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let report = BenchReport {
        init_ms,
        sentences_loaded: sentences.len(),
        warmup,
        iters,
        runs,
        per_run,
        median_of_medians_us: percentile(&medians, 0.5),
        median_range_us: [medians[0], *medians.last().unwrap()],
        median_of_means_us: percentile(&means, 0.5),
        mean_range_us: [means[0], *means.last().unwrap()],
        median_of_p95_us: percentile(&p95s, 0.5),
        p95_range_us: [p95s[0], *p95s.last().unwrap()],
        total_errors,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(feature = "neural-yomi")]
#[derive(Serialize)]
struct YomiEvalReport {
    total: usize,
    standalone_correct: usize,
    standalone_acc_pct: f64,
    live_correct: usize,
    live_acc_pct: f64,
    rule_correct: usize,
    rule_acc_pct: f64,
    by_category: std::collections::BTreeMap<String, [usize; 4]>,
    standalone_preds: Vec<String>,
    live_preds: Vec<String>,
    errors_live: Vec<(String, usize, char, String, String, String)>,
}

#[cfg(feature = "neural-yomi")]
fn run_yomi_eval(fe: &ZhFrontend, yomi: &MiliYomiZh, jsonl_path: &str) -> io::Result<()> {
    let reader = BufReader::new(File::open(jsonl_path)?);
    let mut total = 0usize;
    let mut sa_ok = 0usize;
    let mut live_ok = 0usize;
    let mut rule_ok = 0usize;
    let mut by_cat: std::collections::BTreeMap<String, [usize; 4]> =
        std::collections::BTreeMap::new();
    let mut sa_preds = Vec::new();
    let mut live_preds = Vec::new();
    let mut errors_live = Vec::new();

    for line_res in reader.lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(&line)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let text = val["text"].as_str().unwrap_or("");
        let cat = val
            .get("category")
            .and_then(|v| v.as_str())
            .unwrap_or("all")
            .to_string();
        let Some(polys) = val.get("polyphones").and_then(|v| v.as_array()) else {
            continue;
        };

        let (pred, confs, dists) = yomi.predict_with_cand_probs(text);
        let live_out =
            fe.predict_sentence_pre_sandhi_from_cand_probs(text, &pred, &confs, &dists);
        let chars: Vec<char> = text.chars().collect();

        for entry in polys {
            let pos = entry[0].as_u64().unwrap() as usize;
            let ch = entry[1].as_str().unwrap().chars().next().unwrap();
            let gold = entry[2].as_str().unwrap();
            if chars.get(pos) != Some(&ch) {
                continue;
            }
            let norm_gold = gold.replace("u:", "v");
            let rule_py = fe.predict_char_pinyin_cpp(text, pos).replace("u:", "v");
            let sa_py = pred
                .pinyin
                .get(pos)
                .and_then(|o| o.as_deref())
                .map(|s| s.replace("u:", "v"))
                .unwrap_or_else(|| rule_py.clone());
            let live_py = live_out
                .get(pos)
                .cloned()
                .unwrap_or_else(|| rule_py.clone())
                .replace("u:", "v");

            total += 1;
            let e = by_cat.entry(cat.clone()).or_insert([0, 0, 0, 0]);
            e[0] += 1;
            if sa_py == norm_gold {
                sa_ok += 1;
                e[1] += 1;
            }
            if live_py == norm_gold {
                live_ok += 1;
                e[2] += 1;
            } else if errors_live.len() < 40 {
                errors_live.push((
                    text.to_string(),
                    pos,
                    ch,
                    norm_gold.clone(),
                    sa_py.clone(),
                    live_py.clone(),
                ));
            }
            if rule_py == norm_gold {
                rule_ok += 1;
                e[3] += 1;
            }
            sa_preds.push(sa_py);
            live_preds.push(live_py);
        }
    }

    let pct = |c: usize| if total > 0 { c as f64 * 100.0 / total as f64 } else { 0.0 };
    let report = YomiEvalReport {
        total,
        standalone_correct: sa_ok,
        standalone_acc_pct: pct(sa_ok),
        live_correct: live_ok,
        live_acc_pct: pct(live_ok),
        rule_correct: rule_ok,
        rule_acc_pct: pct(rule_ok),
        by_category: by_cat,
        standalone_preds: sa_preds,
        live_preds,
        errors_live,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn build_frontend(user_dict_path: Option<&str>) -> ZhFrontend {
    let mut fe = ZhFrontend::new();
    if let Some(p) = user_dict_path {
        let content = std::fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("Failed to read --user-dict {p}: {e}");
            std::process::exit(2);
        });
        fe.load_user_dict(&content).unwrap_or_else(|e| {
            eprintln!("Failed to parse --user-dict {p}: {e}");
            std::process::exit(2);
        });
    }
    fe
}

fn main() -> io::Result<()> {
    let raw_args: Vec<String> = std::env::args().collect();
    let mut yomi_gguf: Option<String> = None;
    let mut user_dict: Option<String> = None;
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut idx = 0;
    while idx < raw_args.len() {
        if idx > 0 && raw_args[idx] == "--yomi-gguf" {
            if idx + 1 >= raw_args.len() {
                eprintln!("--yomi-gguf requires <path>");
                std::process::exit(2);
            }
            yomi_gguf = Some(raw_args[idx + 1].clone());
            idx += 2;
        } else if idx > 0 && raw_args[idx] == "--user-dict" {
            if idx + 1 >= raw_args.len() {
                eprintln!("--user-dict requires <path>");
                std::process::exit(2);
            }
            user_dict = Some(raw_args[idx + 1].clone());
            idx += 2;
        } else {
            args.push(raw_args[idx].clone());
            idx += 1;
        }
    }

    if args.len() < 2 {
        eprintln!(
            "Usage:\n  zh-frontend [--yomi-gguf <model.gguf>] [--user-dict <dict.tsv>] --batch-jsonl\n  zh-frontend [--yomi-gguf <model.gguf>] [--user-dict <dict.tsv>] --text <text>\n  zh-frontend [--user-dict <dict.tsv>] --cpp-eval <test.sent> <test.lb> [--top-errors N]\n  zh-frontend [--user-dict <dict.tsv>] --bench <text_file> [--warmup N] [--iters N] [--runs N]"
        );
        std::process::exit(2);
    }

    #[cfg(not(feature = "neural-yomi"))]
    if yomi_gguf.is_some() {
        eprintln!("--yomi-gguf requires building zh-frontend with --features neural-yomi");
        std::process::exit(2);
    }

    #[cfg(feature = "neural-yomi")]
    let yomi_model = match yomi_gguf.as_deref() {
        Some(p) => Some(MiliYomiZh::from_file(Path::new(p)).unwrap_or_else(|e| {
            eprintln!("Failed to load --yomi-gguf {p}: {e}");
            std::process::exit(2);
        })),
        None => None,
    };

    match args[1].as_str() {
        "--batch-jsonl" => {
            let fe = build_frontend(user_dict.as_deref());
            #[cfg(feature = "neural-yomi")]
            {
                run_batch_jsonl(&fe, yomi_model.as_ref())
            }
            #[cfg(not(feature = "neural-yomi"))]
            {
                run_batch_jsonl(&fe)
            }
        }
        "--text" => {
            if args.len() < 3 {
                eprintln!("--text requires <text>");
                std::process::exit(2);
            }
            let fe = build_frontend(user_dict.as_deref());
            #[cfg(feature = "neural-yomi")]
            let result = match yomi_model.as_ref() {
                Some(m) => fe.to_zh_l1_with_neural(&args[2], m),
                None => fe.frontend(&args[2]),
            };
            #[cfg(not(feature = "neural-yomi"))]
            let result = fe.frontend(&args[2]);
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        "--yomi-eval" => {
            if args.len() < 3 {
                eprintln!("--yomi-eval requires <jsonl_path> and --yomi-gguf <model.gguf>");
                std::process::exit(2);
            }
            #[cfg(feature = "neural-yomi")]
            {
                let Some(m) = yomi_model.as_ref() else {
                    eprintln!("--yomi-eval requires --yomi-gguf <model.gguf>");
                    std::process::exit(2);
                };
                let fe = build_frontend(user_dict.as_deref());
                run_yomi_eval(&fe, m, &args[2])
            }
            #[cfg(not(feature = "neural-yomi"))]
            {
                eprintln!("--yomi-eval requires building with --features neural-yomi");
                std::process::exit(2);
            }
        }
        "--cpp-eval" => {
            if args.len() < 4 {
                eprintln!("--cpp-eval requires <test.sent> <test.lb>");
                std::process::exit(2);
            }
            let mut top_n = 15usize;
            let mut i = 4;
            while i + 1 < args.len() {
                if args[i] == "--top-errors" {
                    top_n = args[i + 1].parse().unwrap_or(15);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let fe = build_frontend(user_dict.as_deref());
            run_cpp_eval(&fe, &args[2], &args[3], top_n)
        }
        "--bench" => {
            if args.len() < 3 {
                eprintln!("--bench requires <text_file>");
                std::process::exit(2);
            }
            let mut warmup = 100usize;
            let mut iters = 1000usize;
            let mut runs = 7usize;
            let mut i = 3;
            while i + 1 < args.len() {
                match args[i].as_str() {
                    "--warmup" => {
                        warmup = args[i + 1].parse().unwrap_or(100);
                        i += 2;
                    }
                    "--iters" => {
                        iters = args[i + 1].parse().unwrap_or(1000);
                        i += 2;
                    }
                    "--runs" => {
                        runs = args[i + 1].parse().unwrap_or(7);
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            let init_start = Instant::now();
            let fe = build_frontend(user_dict.as_deref());
            let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
            run_bench(&fe, init_ms, &args[2], warmup, iters, runs)
        }
        other => {
            eprintln!("Unknown option: {other}");
            std::process::exit(2);
        }
    }
}
