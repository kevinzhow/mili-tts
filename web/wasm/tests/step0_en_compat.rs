use std::env;
use std::fs;

use chibi_core::memory;
use chibi_tts::model::{Model, Options};
use mili_web::{build_symbols_to_id, resolve_symbol_ids};

fn default_en_utterance() -> (Vec<String>, Vec<usize>) {
    let symbols = ["<bos>", "HH", "AH", "L", "OW", "W", "ER", "L", "D", ".", "<eos>"]
        .into_iter()
        .map(String::from)
        .collect();
    let stress = vec![0, 0, 1, 0, 2, 0, 2, 0, 0, 0, 0];
    (symbols, stress)
}

fn load_input_utterance() -> (Vec<String>, Vec<usize>) {
    let raw = match env::var("EN_COMPAT_INPUT_JSON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => return default_en_utterance(),
    };

    let trimmed = raw.trim();
    let json_text = if trimmed.starts_with('{') {
        trimmed.to_string()
    } else {
        fs::read_to_string(trimmed)
            .unwrap_or_else(|e| panic!("failed to read EN_COMPAT_INPUT_JSON file {trimmed}: {e}"))
    };

    let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap_or_else(|first_err| {
        let first_line = json_text
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or_else(|| panic!("EN_COMPAT_INPUT_JSON is empty ({first_err})"));
        serde_json::from_str(first_line)
            .unwrap_or_else(|e| panic!("failed to parse EN_COMPAT_INPUT_JSON: {e}"))
    });

    let symbols: Vec<String> = parsed["symbols"]
        .as_array()
        .expect("EN_COMPAT_INPUT_JSON missing 'symbols' array")
        .iter()
        .map(|v| v.as_str().expect("symbol entry must be a string").to_string())
        .collect();

    let stress_value = parsed
        .get("stress")
        .or_else(|| parsed.get("tones"))
        .expect("EN_COMPAT_INPUT_JSON missing 'stress' or 'tones' array");
    let stress: Vec<usize> = stress_value
        .as_array()
        .expect("stress/tones must be an array")
        .iter()
        .map(|v| v.as_u64().expect("stress entry must be an unsigned integer") as usize)
        .collect();

    assert!(!symbols.is_empty(), "input symbols must be non-empty");
    assert_eq!(symbols.len(), stress.len(), "symbols and stress length mismatch");
    (symbols, stress)
}

#[test]
fn step0_en_compat_gguf_synthesis() {
    let gguf_path = match env::var("EN_COMPAT_GGUF_PATH") {
        Ok(path) if !path.trim().is_empty() => path,
        _ => {
            eprintln!("step0_en_compat_gguf_synthesis: skipping (EN_COMPAT_GGUF_PATH not set)");
            return;
        }
    };

    let raw_bytes = fs::read(&gguf_path)
        .unwrap_or_else(|e| panic!("failed to read EN_COMPAT_GGUF_PATH {gguf_path}: {e}"));
    let aligned = memory::leak_aligned(&raw_bytes);
    let file = chibi_core::gguf::read(aligned)
        .unwrap_or_else(|e| panic!("chibi_core::gguf::read failed for {gguf_path}: {e}"));
    let model = Model::new(&file)
        .unwrap_or_else(|e| panic!("chibi_tts::model::Model::new failed for {gguf_path}: {e}"));

    assert_eq!(model.config.symbols.len(), 52, "expected 52 en-l1-1 symbols");
    assert_eq!(model.config.pitch_values, 4, "expected pitch_values == 4");
    assert_eq!(
        model.config.vowels.iter().filter(|&&v| v).count(),
        15,
        "expected 15 ARPAbet vowel symbols"
    );
    assert_eq!(model.config.symbols[4], "<unk>");
    assert!(model.config.phones[4], "expected <unk> (id 4) to have phones[4] == true");
    assert_eq!(model.config.sample_rate as u32, 24_000, "expected 24 kHz sample rate");

    let symbols_to_id = build_symbols_to_id(&model.config.symbols);
    let (symbols, stress) = load_input_utterance();
    let ids = resolve_symbol_ids(&symbols_to_id, &symbols)
        .unwrap_or_else(|e| panic!("resolve_symbol_ids failed: {e}"));

    let options = Options {
        voice: 0,
        speed: 1.0,
        pitch_shift: 0.0,
        pitch_range: 1.0,
        seed: 0,
    };
    let out = model
        .synthesize::<String>(&ids, &stress, &options, None, None, Ok)
        .unwrap_or_else(|e| panic!("model.synthesize failed: {e}"));

    let total_frames: usize = out.durations.iter().sum();
    assert!(!out.audio.is_empty(), "synthesized audio must be non-empty");
    assert_eq!(
        out.audio.len(),
        total_frames * model.config.hop,
        "audio length must equal total_frames * hop"
    );

    let audio_nan = out.audio.iter().filter(|x| x.is_nan()).count();
    let audio_inf = out.audio.iter().filter(|x| x.is_infinite()).count();
    let f0_nan = out.f0.iter().filter(|x| x.is_nan()).count();
    let f0_inf = out.f0.iter().filter(|x| x.is_infinite()).count();
    let nan_count = audio_nan + f0_nan;
    let inf_count = audio_inf + f0_inf;

    assert_eq!(nan_count, 0, "expected zero NaN in audio ({audio_nan}) and f0 ({f0_nan})");
    assert_eq!(inf_count, 0, "expected zero Inf in audio ({audio_inf}) and f0 ({f0_inf})");

    let max_abs = out.audio.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
    let duration_sec = out.audio.len() as f64 / model.config.sample_rate as f64;

    let summary = serde_json::json!({
        "sample_rate": model.config.sample_rate as u32,
        "hop": model.config.hop,
        "tokens": ids.len(),
        "total_frames": total_frames,
        "samples": out.audio.len(),
        "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
        "max_abs": max_abs,
        "nan_count": nan_count,
        "inf_count": inf_count,
    });
    println!("{summary}");
}
