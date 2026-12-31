//! Text to 24 kHz Mandarin speech in one WebAssembly module: `zh_frontend`, `mili-yomi-zh` and the voice model.

use std::collections::HashMap;

use chibi_core::memory;
use chibi_tts::model::{Model, Options};
use wasm_bindgen::prelude::*;
use zh_frontend::{MiliYomiZh, ZhFrontend};

/// Longest sentence, in characters, given to the voice model at once.
const MAX_CHARS: usize = 60;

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

struct LoadedVoice {
    model: Model<'static>,
    symbols_to_id: HashMap<String, usize>,
}

impl LoadedVoice {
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
    frontend: ZhFrontend,
    yomi: Option<MiliYomiZh>,
    voices: Vec<LoadedVoice>,
}

impl Default for Mili {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Mili {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Mili {
        Mili { frontend: ZhFrontend::new(), yomi: None, voices: Vec::new() }
    }

    /// Adds the polyphone and pause model; without it the frontend reads by its rules alone.
    pub fn load_yomi(&mut self, gguf: &[u8]) -> Result<(), JsError> {
        self.yomi = Some(MiliYomiZh::from_bytes(gguf).map_err(error)?);
        Ok(())
    }

    /// Adds the voice model in the GGUF file written where `reserve` pointed, and gives its place among those that are loaded.
    /// `reserve` and `wasm_memory` are chibi-tts's exports.
    pub fn load_voice(&mut self) -> Result<usize, JsError> {
        let bytes = memory::take_reserved().ok_or_else(|| error("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(error)?;
        let model = Model::new(&file).map_err(error)?;
        self.voices.push(LoadedVoice::from_model(model));
        Ok(self.voices.len() - 1)
    }

    /// The sentences of `text` as JSON: `[{symbols, tones, pinyin, symbol_spans}]`.
    pub fn read(&self, text: &str) -> Result<String, JsError> {
        let sentences = match &self.yomi {
            Some(yomi) => self.frontend.frontend_sentences_with_neural(text, MAX_CHARS, yomi),
            None => self.frontend.frontend_sentences(text, MAX_CHARS),
        };
        serde_json::to_string(&sentences).map_err(|e| error(e.to_string()))
    }

    /// Speaks one sentence that `read` gave, with voice `who` of the model that `load_voice` called `model`.
    #[allow(clippy::too_many_arguments)]
    pub fn speak(&self, symbols: Vec<String>, tones: &[u8], model: usize, who: usize, speed: f32, pitch_shift: f32, seed: u32) -> Result<Speech, JsError> {
        let voice = self.voices.get(model).ok_or_else(|| error("call load_voice first"))?;
        let ids = resolve_symbol_ids(&voice.symbols_to_id, &symbols).map_err(error)?;
        let tones: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options { voice: who, speed, pitch_shift, pitch_range: 1.0, seed };
        let out = voice.model.synthesize::<String>(&ids, &tones, &options, None, None, Ok).map_err(error)?;
        Ok(Speech { audio: out.audio, durations: out.durations.iter().map(|&d| d as u32).collect(), f0: out.f0 })
    }

    pub fn sample_rate(&self) -> u32 {
        self.voices.first().map_or(24_000, |v| v.model.config.sample_rate as u32)
    }

    /// Samples of one frame.
    pub fn hop(&self) -> u32 {
        self.voices.first().map_or(256, |v| v.model.config.hop as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EN_L1_1_SYMBOLS: [&str; 52] = [
        "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
        "#1", "#2", ",", ".", "?", "!", "—", "…",
        "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
        "T", "TH", "V", "W", "Y", "Z", "ZH",
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    ];

    #[test]
    fn resolve_symbol_ids_supports_zh_l1_1_72_symbols() {
        let zh_symbols: Vec<String> = zh_frontend::symbols::SYMBOLS.iter().map(|&s| s.to_string()).collect();
        assert_eq!(zh_symbols.len(), 72);
        let map = build_symbols_to_id(&zh_symbols);
        assert_eq!(map.len(), 72);

        let all_ids = resolve_symbol_ids(&map, &zh_symbols).expect("all 72 zh symbols must resolve");
        assert_eq!(all_ids, (0..72).collect::<Vec<_>>());
        for (idx, sym) in zh_symbols.iter().enumerate() {
            assert_eq!(zh_frontend::symbols::symbol_id(sym), Some(idx as u8));
        }

        let sample: Vec<String> = ["<bos>", "n", "i", "h", "ao", ".", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let expected: Vec<usize> = sample
            .iter()
            .map(|s| usize::from(zh_frontend::symbols::symbol_id(s).unwrap()))
            .collect();
        assert_eq!(resolve_symbol_ids(&map, &sample).unwrap(), expected);

        let unknown = vec!["<bos>".to_string(), "AA".to_string()];
        let err = resolve_symbol_ids(&map, &unknown).unwrap_err();
        assert_eq!(err, "unknown symbol AA");
    }

    #[test]
    fn resolve_symbol_ids_supports_en_l1_1_52_symbols() {
        let en_symbols: Vec<String> = EN_L1_1_SYMBOLS.iter().map(|&s| s.to_string()).collect();
        assert_eq!(en_symbols.len(), 52);
        let map = build_symbols_to_id(&en_symbols);
        assert_eq!(map.len(), 52);

        let all_ids = resolve_symbol_ids(&map, &en_symbols).expect("all 52 en symbols must resolve");
        assert_eq!(all_ids, (0..52).collect::<Vec<_>>());

        let sample: Vec<String> = ["<bos>", "HH", "AH", "L", "OW", "W", "ER", "L", "D", ".", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(
            resolve_symbol_ids(&map, &sample).unwrap(),
            vec![1, 19, 39, 22, 48, 33, 44, 22, 15, 8, 2]
        );

        let unknown = vec!["<bos>".to_string(), "ü".to_string()];
        let err = resolve_symbol_ids(&map, &unknown).unwrap_err();
        assert_eq!(err, "unknown symbol ü");
    }
}
