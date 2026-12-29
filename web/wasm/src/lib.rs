//! Text to 24 kHz Mandarin speech in one WebAssembly module: `zh_frontend`, `mili-yomi-zh` and the voice model.

use chibi_core::memory;
use chibi_tts::model::{Model, Options};
use wasm_bindgen::prelude::*;
use zh_frontend::symbols::symbol_id;
use zh_frontend::{MiliYomiZh, ZhFrontend};

/// Longest sentence, in characters, given to the voice model at once.
const MAX_CHARS: usize = 60;

fn error(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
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
    voices: Vec<Model<'static>>,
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
        self.voices.push(Model::new(&file).map_err(error)?);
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
        let ids = symbols
            .iter()
            .map(|s| symbol_id(s).map(usize::from).ok_or_else(|| error(format!("unknown symbol {s}"))))
            .collect::<Result<Vec<_>, _>>()?;
        let tones: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options { voice: who, speed, pitch_shift, pitch_range: 1.0, seed };
        let out = voice.synthesize::<String>(&ids, &tones, &options, None, None, Ok).map_err(error)?;
        Ok(Speech { audio: out.audio, durations: out.durations.iter().map(|&d| d as u32).collect(), f0: out.f0 })
    }

    pub fn sample_rate(&self) -> u32 {
        self.voices.first().map_or(24_000, |v| v.config.sample_rate as u32)
    }

    /// Samples of one frame.
    pub fn hop(&self) -> u32 {
        self.voices.first().map_or(256, |v| v.config.hop as u32)
    }
}
