//! Bilingual ZH-EN text-to-24 kHz speech in one WebAssembly module:
//! `zh_frontend` + `en_frontend` + `mili-yomi-zh`, one frozen `zh-en-l1-1` trunk,
//! and hot-swappable `126 KiB` `.film.gguf` voice adapters.

pub mod bilingual;
pub mod singing;

use std::collections::HashMap;

use chibi_core::memory;
use chibi_tts::film::FilmAdapter;
use chibi_tts::model::{Model, Options};
use en_frontend::EnFrontend;
use wasm_bindgen::prelude::*;
use zh_frontend::{MiliYomiZh, ZhFrontend};

use crate::bilingual::{BilingualSentence, read_sentences};

pub const PEAK_LIMIT: f32 = 0.99;

fn error(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

/// Builds a symbol-to-id lookup table from a loaded model's `config.symbols`.
pub fn build_symbols_to_id(symbols: &[String]) -> HashMap<String, usize> {
    symbols.iter().enumerate().map(|(id, sym)| (sym.clone(), id)).collect()
}

/// Resolves input symbol strings against a per-model `symbols_to_id` map.
pub fn resolve_symbol_ids(symbols_to_id: &HashMap<String, usize>, symbols: &[String]) -> Result<Vec<usize>, String> {
    symbols
        .iter()
        .map(|s| symbols_to_id.get(s).copied().ok_or_else(|| format!("unknown symbol {s}")))
        .collect()
}

/// Verifies every sample is finite and scales down only when peak exceeds `PEAK_LIMIT` (`0.99`).
pub fn limit_peak(audio: &mut [f32]) -> Result<(), String> {
    let mut loudest = 0.0f32;
    for &sample in audio.iter() {
        if !sample.is_finite() {
            return Err("synthesized audio contained a non-finite sample".to_string());
        }
        let abs = sample.abs();
        if abs > loudest {
            loudest = abs;
        }
    }
    if loudest > PEAK_LIMIT {
        let scale = PEAK_LIMIT / loudest;
        for sample in audio.iter_mut() {
            *sample *= scale;
        }
    }
    Ok(())
}

struct LoadedTrunk {
    model: Model<'static>,
    symbols_to_id: HashMap<String, usize>,
}

impl LoadedTrunk {
    fn from_model(model: Model<'static>) -> Self {
        let symbols_to_id = build_symbols_to_id(&model.config.symbols);
        Self { model, symbols_to_id }
    }
}

/// One spoken sentence: its audio, and what the model chose for every token and frame.
#[wasm_bindgen]
pub struct Speech {
    audio: Vec<f32>,
    durations: Vec<u32>,
    f0: Vec<f32>,
}

#[wasm_bindgen]
impl Speech {
    pub fn audio(&self) -> Vec<f32> {
        self.audio.clone()
    }

    /// Frames of each token.
    pub fn durations(&self) -> Vec<u32> {
        self.durations.clone()
    }

    /// Pitch of each frame in Hz, 0 where the frame is unvoiced.
    pub fn f0(&self) -> Vec<f32> {
        self.f0.clone()
    }
}

#[wasm_bindgen]
pub struct Mili {
    zh_frontend: ZhFrontend,
    en_frontend: EnFrontend,
    yomi: Option<MiliYomiZh>,
    trunk: Option<LoadedTrunk>,
    adapters: Vec<FilmAdapter<'static>>,
}

impl Default for Mili {
    fn default() -> Self {
        Self::new()
    }
}

impl Mili {
    /// Pure Rust helper usable on native targets without `JsError` traps.
    pub fn load_yomi_bytes(&mut self, gguf: &[u8]) -> Result<(), String> {
        self.yomi = Some(MiliYomiZh::from_bytes(gguf)?);
        Ok(())
    }

    pub fn load_trunk_static(&mut self, bytes: &'static [u8]) -> Result<(), String> {
        let file = chibi_core::gguf::read(bytes)?;
        let model = Model::new(&file)?;
        self.trunk = Some(LoadedTrunk::from_model(model));
        Ok(())
    }

    pub fn load_adapter_static(&mut self, bytes: &'static [u8]) -> Result<usize, String> {
        let trunk = self.trunk.as_ref().ok_or_else(|| "call load_trunk first".to_string())?;
        let file = chibi_core::gguf::read(bytes)?;
        let adapter = FilmAdapter::new(&file, &trunk.model.config)?;
        self.adapters.push(adapter);
        Ok(self.adapters.len() - 1)
    }

    pub fn read_bilingual(&self, text: &str) -> Vec<BilingualSentence> {
        read_sentences(&self.zh_frontend, &self.en_frontend, self.yomi.as_ref(), text)
    }

    /// Pure-Rust helper replacing the Mandarin runtime user pronunciation dictionary.
    pub fn set_user_dict_zh_str(&mut self, text: &str) -> Result<usize, String> {
        self.zh_frontend.replace_user_dict(text)
    }

    /// Pure-Rust helper replacing the English runtime user pronunciation dictionary.
    pub fn set_user_dict_en_str(&mut self, text: &str) -> Result<usize, String> {
        self.en_frontend.replace_user_dict(text)
    }

    pub fn synthesize_with_adapter(
        &self,
        symbols: &[String],
        tones: &[u8],
        adapter: usize,
        speed: f32,
        pitch_shift: f32,
        seed: u32,
    ) -> Result<Speech, String> {
        let trunk = self.trunk.as_ref().ok_or_else(|| "call load_trunk first".to_string())?;
        let film = self
            .adapters
            .get(adapter)
            .ok_or_else(|| "call load_adapter first".to_string())?;
        let ids = resolve_symbol_ids(&trunk.symbols_to_id, symbols)?;
        let stress: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options {
            voice: 0,
            speed,
            pitch_shift,
            pitch_range: 1.0,
            seed,
        };
        let mut out = trunk
            .model
            .synthesize_with_film::<String>(&ids, &stress, &options, Some(film), None, None, Ok)?;
        limit_peak(&mut out.audio)?;
        Ok(Speech {
            audio: out.audio,
            durations: out.durations.iter().map(|&d| d as u32).collect(),
            f0: out.f0,
        })
    }

    /// Pure-Rust singing synthesis helper usable on native targets without `JsError`.
    #[allow(clippy::too_many_arguments)]
    pub fn sing_notes_raw(
        &self,
        text: &str,
        midi_notes: &[i32],
        beats: &[f32],
        bpm: f32,
        adapter: usize,
        vibrato: f32,
        seed: u32,
    ) -> Result<Speech, String> {
        let trunk = self.trunk.as_ref().ok_or_else(|| "call load_trunk first".to_string())?;
        let film = self
            .adapters
            .get(adapter)
            .ok_or_else(|| "call load_adapter first".to_string())?;
        singing::synthesize_sing_notes(
            &self.zh_frontend,
            &self.en_frontend,
            self.yomi.as_ref(),
            &trunk.model,
            &trunk.symbols_to_id,
            film,
            text,
            midi_notes,
            beats,
            bpm,
            vibrato,
            seed,
        )
    }

    /// Pure-Rust rhythm-locked rap synthesis helper usable on native targets without `JsError`.
    pub fn rap_lines_raw(
        &self,
        text: &str,
        bpm: f32,
        adapter: usize,
        seed: u32,
    ) -> Result<Speech, String> {
        let trunk = self.trunk.as_ref().ok_or_else(|| "call load_trunk first".to_string())?;
        let film = self
            .adapters
            .get(adapter)
            .ok_or_else(|| "call load_adapter first".to_string())?;
        singing::synthesize_rap_lines(
            &self.zh_frontend,
            &self.en_frontend,
            self.yomi.as_ref(),
            &trunk.model,
            &trunk.symbols_to_id,
            film,
            text,
            bpm,
            seed,
        )
    }
}

#[wasm_bindgen]
impl Mili {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Mili {
        Mili {
            zh_frontend: ZhFrontend::new(),
            en_frontend: EnFrontend::new(),
            yomi: None,
            trunk: None,
            adapters: Vec::new(),
        }
    }

    /// Adds the polyphone and pause model; without it the Mandarin frontend reads by rules alone.
    pub fn load_yomi(&mut self, gguf: &[u8]) -> Result<(), JsError> {
        self.load_yomi_bytes(gguf).map_err(error)
    }

    /// Loads the frozen `zh-en-l1-1` trunk from the buffer allocated with `reserve`.
    pub fn load_trunk(&mut self) -> Result<(), JsError> {
        let bytes = memory::take_reserved().ok_or_else(|| error("call reserve first"))?;
        self.load_trunk_static(bytes).map_err(error)
    }

    /// Loads a `126 KiB` `.film.gguf` voice adapter from the buffer allocated with `reserve`
    /// and returns its adapter handle for `speak`.
    pub fn load_adapter(&mut self) -> Result<usize, JsError> {
        let bytes = memory::take_reserved().ok_or_else(|| error("call reserve first"))?;
        self.load_adapter_static(bytes).map_err(error)
    }

    /// Replaces the Mandarin runtime user pronunciation dictionary from TSV/whitespace text.
    /// Returns the number of loaded rules or throws on invalid syntax/pinyin.
    pub fn set_user_dict_zh(&mut self, text: &str) -> Result<usize, JsError> {
        self.set_user_dict_zh_str(text).map_err(error)
    }

    /// Replaces the English runtime user pronunciation dictionary from TSV/whitespace text.
    /// Returns the number of loaded rules or throws on invalid syntax/ARPAbet.
    pub fn set_user_dict_en(&mut self, text: &str) -> Result<usize, JsError> {
        self.set_user_dict_en_str(text).map_err(error)
    }

    /// Clears both Mandarin and English runtime user pronunciation dictionaries.
    pub fn clear_user_dicts(&mut self) {
        self.zh_frontend.clear_user_dict();
        self.en_frontend.clear_user_dict();
    }

    /// Splits and phonemizes `text` (ZH, EN, or ZH-EN code-switching) into JSON:
    /// `[{symbols, tones, pinyin, symbol_spans, language, default_speed}]`.
    pub fn read(&self, text: &str) -> Result<String, JsError> {
        let sentences = self.read_bilingual(text);
        serde_json::to_string(&sentences).map_err(|e| error(e.to_string()))
    }

    /// Speaks one sentence returned by `read` using the hot-swapped FiLM `adapter`.
    pub fn speak(
        &self,
        symbols: Vec<String>,
        tones: &[u8],
        adapter: usize,
        speed: f32,
        pitch_shift: f32,
        seed: u32,
    ) -> Result<Speech, JsError> {
        self.synthesize_with_adapter(&symbols, tones, adapter, speed, pitch_shift, seed)
            .map_err(error)
    }

    /// Sings `text` aligned syllable-by-syllable to `midi_notes` and `beats` at `bpm`.
    #[allow(clippy::too_many_arguments)]
    pub fn sing_notes(
        &self,
        text: &str,
        midi_notes: &[i32],
        beats: &[f32],
        bpm: f32,
        adapter: usize,
        vibrato: f32,
        seed: u32,
    ) -> Result<Speech, JsError> {
        self.sing_notes_raw(text, midi_notes, beats, bpm, adapter, vibrato, seed)
            .map_err(error)
    }

    /// Raps `text` locked to a 16th-note beat grid at `bpm` while preserving Mandarin tones.
    pub fn rap_lines(
        &self,
        text: &str,
        bpm: f32,
        adapter: usize,
        seed: u32,
    ) -> Result<Speech, JsError> {
        self.rap_lines_raw(text, bpm, adapter, seed).map_err(error)
    }

    pub fn sample_rate(&self) -> u32 {
        self.trunk.as_ref().map_or(24_000, |t| t.model.config.sample_rate as u32)
    }

    /// Samples of one frame.
    pub fn hop(&self) -> u32 {
        self.trunk.as_ref().map_or(256, |t| t.model.config.hop as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bilingual::{CALIBRATED_SPEED_CS, CALIBRATED_SPEED_EN, CALIBRATED_SPEED_ZH};

    fn zh_en_l1_1_inventory() -> Vec<String> {
        let mut syms: Vec<String> = zh_frontend::symbols::SYMBOLS
            .iter()
            .map(|&s| s.to_string())
            .collect();
        for &s in &en_frontend::symbols::SYMBOLS[13..] {
            syms.push(s.to_string());
        }
        syms
    }

    fn slice_utf16(text: &str, start: usize, end: usize) -> String {
        let units: Vec<u16> = text.encode_utf16().collect();
        String::from_utf16(&units[start..end]).expect("valid utf-16 slice")
    }

    #[test]
    fn resolve_symbol_ids_supports_zh_en_l1_1_111_symbols() {
        let syms = zh_en_l1_1_inventory();
        assert_eq!(syms.len(), 111);
        let map = build_symbols_to_id(&syms);
        assert_eq!(map.len(), 111);
        let ids = resolve_symbol_ids(&map, &syms).expect("all 111 zh-en-l1-1 symbols must resolve");
        assert_eq!(ids, (0..111).collect::<Vec<_>>());
    }

    #[test]
    fn pure_zh_colon_enumeration_and_polyphone_emit_valid_zh_en_tokens() {
        let mili = Mili::new();
        let map = build_symbols_to_id(&zh_en_l1_1_inventory());

        let text = "我们的太阳系有八大行星：水星、金星、地球。";
        let sents = mili.read_bilingual(text);
        assert_eq!(sents.len(), 1);
        let s = &sents[0];
        assert_eq!(s.language, "zh");
        assert!((s.default_speed - CALIBRATED_SPEED_ZH).abs() < 1e-6);
        assert!(resolve_symbol_ids(&map, &s.symbols).is_ok());
        assert!(s.symbols.iter().any(|x| x == "…"), "colon must emit …: {:?}", s.symbols);
        assert!(s.symbols.iter().any(|x| x == "#2"), "dunhao must emit #2: {:?}", s.symbols);
        assert_eq!(s.symbols.len(), s.tones.len());
        assert_eq!(s.symbols.len(), s.symbol_spans.len());
        assert_eq!(
            s.pinyin.len(),
            s.tones.iter().filter(|&&t| (1..=5).contains(&t)).count()
        );
        assert!(s.tones.iter().all(|&t| t <= 5));

        let poly = "一行人去中国银行，行长出来迎接。";
        let poly_sents = mili.read_bilingual(poly);
        assert_eq!(poly_sents.len(), 1);
        assert!(resolve_symbol_ids(&map, &poly_sents[0].symbols).is_ok());
    }

    #[test]
    fn pure_en_yes_no_question_matches_zh_en_l1_1_parity() {
        let mili = Mili::new();
        let map = build_symbols_to_id(&zh_en_l1_1_inventory());
        let text = "Have you ever noticed how quiet the city feels right after an evening summer rain?";
        let sents = mili.read_bilingual(text);
        assert_eq!(sents.len(), 1, "82-char EN question must stay a single sentence");
        let s = &sents[0];
        assert_eq!(s.language, "en");
        assert!((s.default_speed - CALIBRATED_SPEED_EN).abs() < 1e-6);
        assert!(resolve_symbol_ids(&map, &s.symbols).is_ok());
        assert!(s.pinyin.is_empty());

        let expected_symbols = [
            "<bos>", "HH", "AH", "V", "#1", "Y", "UW", "#1", "EH", "V", "ER", "#1",
            "N", "OW", "T", "AH", "S", "T", "#1", "HH", "AW", "#1", "K", "W", "AY", "AH", "T", "#1",
            "DH", "AH", "#1", "S", "IH", "T", "IY", "#1", "F", "IY", "L", "Z", "#1",
            "R", "AY", "T", "#1", "AE", "F", "T", "ER", "#1", "AH", "N", "#1",
            "IY", "V", "N", "IH", "NG", "#1", "S", "AH", "M", "ER", "#1", "R", "EY", "N", "?", "<eos>",
        ];
        let expected_tones: [u8; 69] = [
            0, 0, 6, 0, 0, 0, 7, 0, 7, 0, 6, 0,
            0, 7, 0, 6, 0, 0, 0, 0, 7, 0, 0, 0, 7, 6, 0, 0,
            0, 6, 0, 0, 7, 0, 6, 0, 0, 7, 0, 0, 0,
            0, 7, 0, 0, 7, 0, 0, 6, 0, 6, 0, 0,
            7, 0, 0, 6, 0, 0, 0, 7, 0, 6, 0, 0, 7, 0, 0, 0,
        ];
        assert_eq!(s.symbols, expected_symbols);
        assert_eq!(s.tones, expected_tones);

        for sp in s.symbol_spans.iter().flatten() {
            let sub = slice_utf16(text, sp.utf16_start, sp.utf16_end);
            assert!(!sub.is_empty());
        }

        // Colon -> ellipsis, semicolon -> comma, clock time untouched.
        let colon_en = mili.read_bilingual("Note: meet at 12:30; bring coffee.");
        assert_eq!(colon_en.len(), 1);
        let puncts: Vec<&str> = colon_en[0]
            .symbols
            .iter()
            .map(String::as_str)
            .filter(|x| matches!(*x, "…" | "," | "."))
            .collect();
        assert_eq!(puncts, vec!["…", ",", "."]);
    }

    #[test]
    fn zh_en_code_switching_preserves_punctuation_boundaries_and_spans() {
        let mili = Mili::new();
        let map = build_symbols_to_id(&zh_en_l1_1_inventory());

        let text = "这个 audio pipeline 的 latency 非常低：不仅支持离线推理，还能实时切换三个不同的 voice。";
        let sents = mili.read_bilingual(text);
        assert_eq!(sents.len(), 1);
        let s = &sents[0];
        assert_eq!(s.language, "cs");
        assert!((s.default_speed - CALIBRATED_SPEED_CS).abs() < 1e-6);
        assert!(resolve_symbol_ids(&map, &s.symbols).is_ok());
        assert_eq!(s.symbols.first().map(String::as_str), Some("<bos>"));
        assert_eq!(s.symbols.last().map(String::as_str), Some("<eos>"));
        assert_eq!(s.symbols[s.symbols.len() - 2], ".", "trailing period after English word must be preserved");
        assert!(s.symbols.iter().any(|x| x == "…"), "interior colon must emit …");
        assert!(s.symbols.iter().any(|x| x == ","), "interior comma must emit ,");
        assert!(s.tones.iter().any(|&t| (1..=5).contains(&t)), "must have ZH tones");
        assert!(s.tones.iter().any(|&t| (6..=8).contains(&t)), "must have EN stresses");
        assert_eq!(s.symbols.len(), s.tones.len());
        assert_eq!(s.symbols.len(), s.symbol_spans.len());
        assert_eq!(
            s.pinyin.len(),
            s.tones.iter().filter(|&&t| (1..=5).contains(&t)).count()
        );
        for sp in s.symbol_spans.iter().flatten() {
            let sub = slice_utf16(text, sp.utf16_start, sp.utf16_end);
            assert!(!sub.is_empty());
        }

        // Comma immediately following an English word must be preserved too.
        let cs2 = "别忘了先做 Backup，千万不要直接在 Production Server 上删数据！";
        let sents2 = mili.read_bilingual(cs2);
        assert_eq!(sents2.len(), 1);
        let s2 = &sents2[0];
        assert!(resolve_symbol_ids(&map, &s2.symbols).is_ok());
        assert!(s2.symbols.iter().any(|x| x == ","), "comma after Backup must be preserved: {:?}", s2.symbols);
        assert_eq!(s2.symbols[s2.symbols.len() - 2], "!");
    }

    #[test]
    fn limit_peak_behaves_correctly() {
        let mut quiet = [0.2f32, -0.5, 0.8];
        limit_peak(&mut quiet).unwrap();
        assert_eq!(quiet, [0.2, -0.5, 0.8]);

        let mut loud = [0.5f32, -1.98, 0.99];
        limit_peak(&mut loud).unwrap();
        assert!((loud[1].abs() - PEAK_LIMIT).abs() < 1e-6);
        assert!((loud[0] - 0.25).abs() < 1e-6);

        let mut bad = [0.1f32, f32::NAN];
        assert!(limit_peak(&mut bad).is_err());
    }

    #[test]
    fn bilingual_user_dicts_apply_to_zh_and_en_and_clear_cleanly() {
        let mut mili = Mili::new();
        let map = build_symbols_to_id(&zh_en_l1_1_inventory());
        let text = "重行正在调试 CUDA 和 Mili。";
        let baseline = mili.read_bilingual(text);

        assert_eq!(mili.set_user_dict_zh_str("重行\tchong2 hang2\n").unwrap(), 1);
        assert_eq!(
            mili.set_user_dict_en_str("CUDA\tK Y UW1 D AH0\nMili\tM IH1 L IY0\n").unwrap(),
            2
        );

        let updated = mili.read_bilingual(text);
        assert_eq!(updated.len(), 1);
        let s = &updated[0];
        assert_eq!(s.language, "cs");
        assert!(resolve_symbol_ids(&map, &s.symbols).is_ok());
        assert_eq!(&s.pinyin[0..2], &["chong2", "hang2"]);

        // Verify EN overrides appear in the zh-en-l1-1 symbol stream (`K Y UW D AH` for CUDA, `M IH L IY` for Mili).
        let joined = s.symbols.join(" ");
        assert!(joined.contains("K Y UW D AH"), "expected CUDA override in {joined}");
        assert!(joined.contains("M IH L IY"), "expected Mili override in {joined}");

        // Invalid dictionary update must fail without wiping active overrides.
        assert!(mili.set_user_dict_zh_str("重行\tinvalid9\n").is_err());
        assert!(mili.set_user_dict_en_str("CUDA\tK UW D AH\n").is_err());
        assert_eq!(mili.read_bilingual(text), updated);

        // Clearing both restores bit-identical baseline output.
        mili.clear_user_dicts();
        assert_eq!(mili.read_bilingual(text), baseline);
    }

    #[test]
    fn real_v030_trunk_and_three_film_adapters_hotswap() {
        let Ok(release_dir) = std::env::var("MILI_V030_RELEASE_DIR") else {
            eprintln!("skipping real_v030_trunk_and_three_film_adapters_hotswap (MILI_V030_RELEASE_DIR not set)");
            return;
        };
        let release = std::path::PathBuf::from(release_dir);
        let trunk_path = release.join("trunk/mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf");
        let adapter_paths = [
            ("suqing", release.join("adapters_lufs18p8/mili-tts-zh-en-v0.3.0-suqing-pn1p0-q8_0.film.gguf")),
            ("linxi", release.join("adapters_lufs18p8/mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf")),
            ("luchuan", release.join("adapters_lufs18p8/mili-tts-zh-en-v0.3.0-luchuan-pn1p0-q8_0.film.gguf")),
        ];

        let mut mili = Mili::new();
        if let Ok(yomi_path) = std::env::var("MILI_YOMI_PATH") {
            let yomi_bytes = std::fs::read(&yomi_path).expect("read yomi gguf");
            mili.load_yomi_bytes(&yomi_bytes).expect("load yomi");
        }

        let trunk_bytes = memory::leak_aligned(&std::fs::read(&trunk_path).expect("read trunk gguf"));
        mili.load_trunk_static(trunk_bytes).expect("load trunk");
        assert_eq!(mili.sample_rate(), 24_000);
        assert_eq!(mili.hop(), 256);

        let mut handles = Vec::new();
        for (name, path) in &adapter_paths {
            let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let leaked = memory::leak_aligned(&raw);
            let idx = mili.load_adapter_static(leaked).unwrap_or_else(|e| panic!("load {name}: {e}"));
            handles.push((*name, idx));
        }

        let prompts = [
            ("zh", "我们的太阳系有八大行星：水星、金星、地球。"),
            ("en", "Have you ever noticed how quiet the city feels right after an evening summer rain?"),
            ("cs", "这个 audio pipeline 的 latency 非常低：不仅支持离线推理，还能实时切换三个不同的 voice。"),
        ];

        for (tag, text) in prompts {
            let sents = mili.read_bilingual(text);
            assert_eq!(sents.len(), 1, "{tag} should be 1 sentence");
            let s = &sents[0];
            assert_eq!(s.language, tag);

            let mut per_voice_audio: Vec<(&str, Vec<f32>)> = Vec::new();
            for &(vname, handle) in &handles {
                let speech = mili
                    .synthesize_with_adapter(&s.symbols, &s.tones, handle, s.default_speed, 0.0, 0)
                    .unwrap_or_else(|e| panic!("synth {tag}/{vname}: {e}"));
                assert!(!speech.audio.is_empty());
                assert!(speech.audio.iter().all(|v| v.is_finite()));
                let peak = speech.audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let rms = (speech.audio.iter().map(|v| v * v).sum::<f32>() / speech.audio.len() as f32).sqrt();
                assert!(peak <= PEAK_LIMIT + 1e-6, "{tag}/{vname} peak {peak} > {PEAK_LIMIT}");
                assert!(rms > 0.01, "{tag}/{vname} audio too quiet: rms={rms}");
                per_voice_audio.push((vname, speech.audio));
            }
            // All three voices must produce distinct audio.
            assert_ne!(per_voice_audio[0].1, per_voice_audio[1].1);
            assert_ne!(per_voice_audio[0].1, per_voice_audio[2].1);
            assert_ne!(per_voice_audio[1].1, per_voice_audio[2].1);

            // Bit-exact hot-swap check back to suqing after linxi + luchuan.
            let repeat = mili
                .synthesize_with_adapter(&s.symbols, &s.tones, handles[0].1, s.default_speed, 0.0, 0)
                .expect("repeat suqing");
            assert_eq!(repeat.audio, per_voice_audio[0].1, "{tag} suqing hot-swap not bit-exact");
        }
    }
}
