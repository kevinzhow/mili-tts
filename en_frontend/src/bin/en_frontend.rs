use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

use serde::Serialize;
use serde_json::Value;

use en_frontend::homograph::ResolutionSource;
use en_frontend::{AuditStats, EnFrontend, TextSpan};

#[derive(Serialize)]
struct BatchRow {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    text: String,
    symbols: Vec<String>,
    stress: Vec<u8>,
    arpa: Vec<String>,
    oov_words: Vec<String>,
    spans: Vec<Option<TextSpan>>,
}

#[derive(Serialize)]
struct AuditReport {
    #[serde(flatten)]
    stats: AuditStats,
    sample_oov_morph_words: Vec<String>,
    sample_oov_rule_words: Vec<String>,
}

fn parse_input_line(trimmed: &str) -> (Option<Value>, String) {
    if trimmed.starts_with('{') {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
            let id = map.get("id").cloned();
            if let Some(text) = map.get("text").and_then(|v| v.as_str()) {
                return (id, text.to_string());
            }
        }
    }
    (None, trimmed.to_string())
}

fn read_lines(path: Option<&str>) -> io::Result<Box<dyn BufRead>> {
    if let Some(p) = path {
        Ok(Box::new(BufReader::new(File::open(p)?)))
    } else {
        Ok(Box::new(BufReader::new(io::stdin())))
    }
}

fn run_batch_jsonl(fe: &EnFrontend) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let (id, text) = parse_input_line(trimmed);
        let res = fe.frontend(&text);
        let row = BatchRow {
            id,
            text,
            symbols: res.symbols,
            stress: res.stress,
            arpa: res.arpa,
            oov_words: res.oov_words,
            spans: res.spans,
        };
        serde_json::to_writer(&mut out, &row)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}

fn run_mfa_dict(fe: &EnFrontend, path: Option<&str>) -> io::Result<()> {
    let reader = read_lines(path)?;
    let mut entries: BTreeSet<(String, String)> = BTreeSet::new();

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let (_id, text) = parse_input_line(trimmed);
        let detailed = fe.frontend_detailed(&text);
        for w in detailed.words {
            if w.lookup.is_empty() || w.arpa.is_empty() {
                continue;
            }
            entries.insert((w.lookup, w.arpa.join(" ")));
        }
    }

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (word, pron) in entries {
        writeln!(out, "{word}\t{pron}")?;
    }
    out.flush()
}

fn run_audit_jsonl(fe: &EnFrontend, path: Option<&str>) -> io::Result<()> {
    let reader = read_lines(path)?;
    let mut stats = AuditStats::default();
    let mut morph_samples: BTreeSet<String> = BTreeSet::new();
    let mut rule_samples: BTreeSet<String> = BTreeSet::new();

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let (_id, text) = parse_input_line(trimmed);
        let detailed = fe.frontend_detailed(&text);
        for w in &detailed.words {
            match w.source {
                ResolutionSource::OovMorph if morph_samples.len() < 40 => {
                    morph_samples.insert(w.surface.clone());
                }
                ResolutionSource::OovRule if rule_samples.len() < 40 => {
                    rule_samples.insert(w.surface.clone());
                }
                _ => {}
            }
        }
        stats.record(&detailed);
    }

    let report = AuditReport {
        stats,
        sample_oov_morph_words: morph_samples.into_iter().collect(),
        sample_oov_rule_words: rule_samples.into_iter().collect(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn build_frontend(user_dict_path: Option<&str>) -> EnFrontend {
    let mut fe = EnFrontend::new();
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
    let mut user_dict: Option<String> = None;
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut idx = 0;
    while idx < raw_args.len() {
        if idx > 0 && raw_args[idx] == "--user-dict" {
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
            "Usage:\n  en-frontend [--user-dict <dict.tsv>] --batch-jsonl\n  en-frontend [--user-dict <dict.tsv>] --text <text>\n  en-frontend [--user-dict <dict.tsv>] --mfa-dict [input.jsonl]\n  en-frontend [--user-dict <dict.tsv>] --audit-jsonl [input.jsonl]"
        );
        std::process::exit(2);
    }

    let fe = build_frontend(user_dict.as_deref());
    match args[1].as_str() {
        "--batch-jsonl" => run_batch_jsonl(&fe),
        "--text" => {
            if args.len() < 3 {
                eprintln!("--text requires <text>");
                std::process::exit(2);
            }
            let result = fe.frontend(&args[2]);
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        "--mfa-dict" => run_mfa_dict(&fe, args.get(2).map(|s| s.as_str())),
        "--audit-jsonl" => run_audit_jsonl(&fe, args.get(2).map(|s| s.as_str())),
        other => {
            eprintln!("Unknown option: {other}");
            std::process::exit(2);
        }
    }
}
