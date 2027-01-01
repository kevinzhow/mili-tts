//! Zero-retrain singing and rhythm-locked rap synthesis on top of `chibi-tts`.
//!
//! Uses `Model::synthesize_with_film_and_controls` so the acoustic network always stays on its
//! own predicted prosody while the harmonic vocoder receives a smooth, syllable-aligned musical
//! pitch contour (portamento, delayed vibrato, and crisp unvoiced consonants).

use std::f32::consts::PI;

use chibi_tts::film::FilmAdapter;
use chibi_tts::model::{Model, Options};
use en_frontend::EnFrontend;
use zh_frontend::{MiliYomiZh, ZhFrontend};

use crate::bilingual::read_sentences;
use crate::{limit_peak, resolve_symbol_ids, Speech};
use std::collections::HashMap;

/// Fixed `<bos>` and `<eos>` frame counts so multi-voice harmonies stay frame-locked.
pub const SING_LEAD_FRAMES: usize = 4;
pub const SING_TRAIL_FRAMES: usize = 8;

/// Maximum frames synthesized in a single `chibi-tts` call (trunk `max_frames` is 3000).
const MAX_CHUNK_FRAMES: usize = 2400;
/// Maximum tokens synthesized in a single `chibi-tts` call (trunk `max_tokens` is 512).
const MAX_CHUNK_TOKENS: usize = 440;

const VIBRATO_RATE_START_HZ: f32 = 4.9;
const VIBRATO_RATE_END_HZ: f32 = 5.5;
const VIBRATO_DEPTH_LONG_CENTS: f32 = 25.0;
const VIBRATO_DEPTH_MED_CENTS: f32 = 14.0;
const VIBRATO_DELAY_SEC: f32 = 0.235;
const VIBRATO_RAMP_SEC: f32 = 0.26;
const MICRO_DRIFT_CENTS: f32 = 4.0;
const MICRO_DRIFT_HZ: f32 = 1.3;

/// A single pronounceable Mandarin or English syllable extracted from lyrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Syllable {
    /// `(symbol, tone_or_stress)` pairs belonging to this syllable.
    pub tokens: Vec<(String, u8)>,
    /// Index in `tokens` of the primary vowel nucleus that stretches across the note beat.
    pub nucleus: usize,
    /// `true` for Mandarin syllables (`tone` 1..=5), `false` for English (`stress` 6..=8).
    pub is_zh: bool,
    /// `true` when this syllable begins a new word (used for 0-frame `#1` encoder boundaries and
    /// to distinguish word-initial from word-internal English obstruents).
    pub word_start: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenRole {
    Edge,
    Boundary,
    Rest,
    UnvoicedConsonant,
    VoicedConsonant,
    VowelNucleus,
}

#[derive(Debug, Clone)]
struct PlannedToken {
    symbol: String,
    tone: u8,
    role: TokenRole,
    midi: i32,
    word_initial: bool,
}

#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}

#[inline]
fn is_non_phone(sym: &str) -> bool {
    matches!(
        sym,
        "<pad>" | "<bos>" | "<eos>" | "<sp>" | "<unk>" | "#1" | "#2" | "," | "." | "?" | "!" | "—" | "…"
    )
}

#[inline]
fn is_en_phone(sym: &str) -> bool {
    !sym.is_empty() && sym.bytes().all(|b| b.is_ascii_uppercase())
}

#[inline]
fn is_en_vowel(sym: &str) -> bool {
    matches!(
        sym,
        "AA" | "AE" | "AH" | "AO" | "AW" | "AY" | "EH" | "ER" | "EY" | "IH" | "IY" | "OW" | "OY" | "UH" | "UW"
    )
}

#[inline]
fn is_zh_unvoiced_obstruent(sym: &str) -> bool {
    matches!(
        sym,
        "b" | "p" | "f" | "d" | "t" | "g" | "k" | "h" | "j" | "q" | "x" | "zh" | "ch" | "sh" | "z" | "c" | "s"
    )
}

#[inline]
fn is_en_unvoiced_obstruent(sym: &str) -> bool {
    matches!(sym, "P" | "T" | "K" | "F" | "TH" | "S" | "SH" | "HH" | "CH")
}

#[inline]
fn is_sonorant_consonant(sym: &str) -> bool {
    matches!(sym, "m" | "n" | "l" | "r" | "M" | "N" | "NG" | "L" | "R" | "W" | "Y")
}

/// Extracts a flat list of Mandarin and English syllables from arbitrary lyrics text.
pub fn extract_syllables(
    zh: &ZhFrontend,
    en: &EnFrontend,
    yomi: Option<&MiliYomiZh>,
    text: &str,
) -> Vec<Syllable> {
    let sentences = read_sentences(zh, en, yomi, text);
    let mut syllables = Vec::new();

    for sent in &sentences {
        let mut i = 0usize;
        let n = sent.symbols.len();
        let mut at_word_start = true;
        while i < n {
            let sym = sent.symbols[i].as_str();
            let tone = sent.tones[i];
            if is_non_phone(sym) {
                at_word_start = true;
                i += 1;
                continue;
            }
            if is_en_phone(sym) {
                // Collect one contiguous English word (phones until a non-phone or ZH phone).
                let start = i;
                while i < n && is_en_phone(sent.symbols[i].as_str()) {
                    i += 1;
                }
                let word: Vec<(String, u8)> = (start..i)
                    .map(|k| (sent.symbols[k].clone(), sent.tones[k]))
                    .collect();
                append_en_word_syllables(&word, &mut syllables);
                at_word_start = true;
            } else if (1..=5).contains(&tone) {
                // Bare Mandarin final (no initial).
                syllables.push(Syllable {
                    tokens: vec![(sym.to_string(), tone)],
                    nucleus: 0,
                    is_zh: true,
                    word_start: at_word_start,
                });
                at_word_start = false;
                i += 1;
            } else {
                // Mandarin initial followed by its final.
                if i + 1 < n && (1..=5).contains(&sent.tones[i + 1]) {
                    syllables.push(Syllable {
                        tokens: vec![
                            (sym.to_string(), 0),
                            (sent.symbols[i + 1].clone(), sent.tones[i + 1]),
                        ],
                        nucleus: 1,
                        is_zh: true,
                        word_start: at_word_start,
                    });
                    at_word_start = false;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
    }

    syllables
}

/// Splits one English word's ARPAbet phone sequence into syllables around its vowel nuclei
/// using maximal-onset splitting for intervocalic consonant clusters.
fn append_en_word_syllables(word: &[(String, u8)], out: &mut Vec<Syllable>) {
    let vowels: Vec<usize> = word
        .iter()
        .enumerate()
        .filter_map(|(idx, (sym, tone))| {
            if (6..=8).contains(tone) || is_en_vowel(sym) {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    if vowels.is_empty() {
        return;
    }

    let mut bounds = Vec::with_capacity(vowels.len() + 1);
    bounds.push(0usize);
    for pair in vowels.windows(2) {
        let (v0, v1) = (pair[0], pair[1]);
        let between = v1 - v0 - 1;
        let split = match between {
            0 => v1,
            1 => v0 + 1,
            _ => v0 + 2,
        };
        bounds.push(split);
    }
    bounds.push(word.len());

    for (k, &v_idx) in vowels.iter().enumerate() {
        let start = bounds[k];
        let end = bounds[k + 1];
        out.push(Syllable {
            tokens: word[start..end].to_vec(),
            nucleus: v_idx - start,
            is_zh: false,
            word_start: k == 0,
        });
    }
}

fn default_pad_syllable() -> Syllable {
    Syllable {
        tokens: vec![("l".to_string(), 0), ("a".to_string(), 1)],
        nucleus: 1,
        is_zh: true,
        word_start: true,
    }
}

/// Computes exact beat-grid frame counts for each note in `beats`, eliminating cumulative drift.
pub fn beat_grid_frames(beats: &[f32], bpm: f32, sample_rate: f32, hop: usize) -> Vec<usize> {
    let frames_per_beat = (60.0 / bpm) * (sample_rate / hop as f32);
    let mut out = Vec::with_capacity(beats.len());
    let mut cum_beats = 0.0f64;
    let mut cur_frame = 0usize;
    for &b in beats {
        cum_beats += f64::from(b.max(0.05));
        let target = (cum_beats * f64::from(frames_per_beat)).round() as usize;
        let count = target.saturating_sub(cur_frame).max(2);
        out.push(count);
        cur_frame += count;
    }
    out
}

/// Synthesizes singing audio for `text` aligned to `(midi_notes, beats)` at `bpm`.
///
/// - `midi_notes[i] <= 0` inserts a musical rest of `beats[i]` beats.
/// - Leading and trailing rests are rendered as exact digital silence for clean canon/chorus alignment.
/// - If `text` has fewer syllables than sung notes, extra notes are padded with `啦` (`l a1`).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_sing_notes(
    zh: &ZhFrontend,
    en: &EnFrontend,
    yomi: Option<&MiliYomiZh>,
    model: &Model<'_>,
    symbols_to_id: &HashMap<String, usize>,
    film: &FilmAdapter<'_>,
    text: &str,
    midi_notes: &[i32],
    beats: &[f32],
    bpm: f32,
    vibrato: f32,
    seed: u32,
) -> Result<Speech, String> {
    if midi_notes.is_empty() || midi_notes.len() != beats.len() {
        return Err("midi_notes and beats must be non-empty and the same length".to_string());
    }
    if !(30.0..=260.0).contains(&bpm) || !bpm.is_finite() {
        return Err("bpm must be finite and between 30 and 260".to_string());
    }
    if !(0.0..=2.5).contains(&vibrato) || !vibrato.is_finite() {
        return Err("vibrato must be finite and between 0 and 2.5".to_string());
    }

    let sample_rate = model.config.sample_rate;
    let hop = model.config.hop;
    let note_frames = beat_grid_frames(beats, bpm, sample_rate, hop);

    // Separate exact leading and trailing rests so canons start cleanly without acoustic noise.
    let first_sung = midi_notes.iter().position(|&m| m > 0);
    let Some(first_sung) = first_sung else {
        let total_frames: usize = note_frames.iter().sum();
        return Ok(Speech {
            audio: vec![0.0f32; total_frames * hop],
            durations: vec![total_frames as u32],
            f0: vec![0.0f32; total_frames],
        });
    };
    let last_sung = midi_notes.iter().rposition(|&m| m > 0).unwrap();

    let lead_rest_frames: usize = note_frames[..first_sung].iter().sum();
    let trail_rest_frames: usize = note_frames[last_sung + 1..].iter().sum();

    let active_midi = &midi_notes[first_sung..=last_sung];
    let active_frames = &note_frames[first_sung..=last_sung];
    let active_beats = &beats[first_sung..=last_sung];

    let mut syllables = extract_syllables(zh, en, yomi, text);
    let sung_count = active_midi.iter().filter(|&&m| m > 0).count();
    while syllables.len() < sung_count {
        syllables.push(default_pad_syllable());
    }
    syllables.truncate(sung_count);

    // Map each active note index to its syllable index (or None for rest).
    let mut note_syllable: Vec<Option<usize>> = Vec::with_capacity(active_midi.len());
    let mut s_cursor = 0usize;
    for &m in active_midi {
        if m > 0 {
            note_syllable.push(Some(s_cursor));
            s_cursor += 1;
        } else {
            note_syllable.push(None);
        }
    }

    // Partition into chunks that comfortably fit within model max_frames / max_tokens.
    let chunks = partition_note_chunks(active_midi, active_frames, &note_syllable, &syllables);

    let mut full_audio = Vec::new();
    let mut full_durations = Vec::new();
    let mut full_f0 = Vec::new();

    if lead_rest_frames > 0 {
        full_audio.resize(lead_rest_frames * hop, 0.0);
        full_durations.push(lead_rest_frames as u32);
        full_f0.resize(lead_rest_frames, 0.0);
    }

    for (chunk_idx, &(n_start, n_end)) in chunks.iter().enumerate() {
        let chunk_out = synthesize_sing_chunk(
            model,
            symbols_to_id,
            film,
            &active_midi[n_start..n_end],
            &active_frames[n_start..n_end],
            &active_beats[n_start..n_end],
            &note_syllable[n_start..n_end],
            &syllables,
            vibrato,
            seed.wrapping_add(chunk_idx as u32),
            chunk_idx == 0,
            chunk_idx + 1 == chunks.len(),
        )?;
        // Trim fixed edge padding on internal chunk boundaries so timing stays locked to the grid.
        let trim_start = if chunk_idx == 0 { 0 } else { SING_LEAD_FRAMES };
        let trim_end = if chunk_idx + 1 == chunks.len() {
            0
        } else {
            SING_TRAIL_FRAMES
        };
        let audio_start = trim_start * hop;
        let audio_end = chunk_out.audio.len().saturating_sub(trim_end * hop);
        if !full_audio.is_empty() && chunk_idx > 0 {
            // Short 64-sample linear crossfade across chunk joins.
            let fade = 64.min(full_audio.len()).min(audio_end - audio_start);
            let prev_len = full_audio.len();
            for k in 0..fade {
                let t = (k as f32 + 0.5) / fade as f32;
                let prev = full_audio[prev_len - fade + k];
                let next = chunk_out.audio[audio_start + k];
                full_audio[prev_len - fade + k] = prev * (1.0 - t) + next * t;
            }
            full_audio.extend_from_slice(&chunk_out.audio[audio_start + fade..audio_end]);
        } else {
            full_audio.extend_from_slice(&chunk_out.audio[audio_start..audio_end]);
        }
        let f0_end = chunk_out.f0.len().saturating_sub(trim_end);
        full_f0.extend_from_slice(&chunk_out.f0[trim_start..f0_end]);
        full_durations.extend(chunk_out.durations.iter().map(|&d| d as u32));
    }

    if trail_rest_frames > 0 {
        full_audio.resize(full_audio.len() + trail_rest_frames * hop, 0.0);
        full_durations.push(trail_rest_frames as u32);
        full_f0.resize(full_f0.len() + trail_rest_frames, 0.0);
    }

    // Apply musical phrase dynamics (arch, messa di voce, beat stress, repeated-note breath dip,
    // and tender phrase-end taper) and warm studio early-reflection room air (singing only).
    let lead_offset_frames = lead_rest_frames + SING_LEAD_FRAMES;
    apply_singing_dynamics(
        &mut full_audio,
        active_midi,
        active_frames,
        active_beats,
        lead_offset_frames,
        hop,
        sample_rate,
    );
    apply_singing_room_air(&mut full_audio, sample_rate);

    limit_peak(&mut full_audio)?;
    Ok(Speech {
        audio: full_audio,
        durations: full_durations,
        f0: full_f0,
    })
}

fn partition_note_chunks(
    midi: &[i32],
    frames: &[usize],
    note_syllable: &[Option<usize>],
    syllables: &[Syllable],
) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < midi.len() {
        let mut frame_acc = SING_LEAD_FRAMES + SING_TRAIL_FRAMES;
        let mut token_acc = 2usize;
        let mut end = start;
        let mut last_rest_break: Option<usize> = None;

        while end < midi.len() {
            let tok_cost = match note_syllable[end] {
                Some(si) => syllables[si].tokens.len() + usize::from(syllables[si].word_start),
                None => 1,
            };
            if end > start
                && (frame_acc + frames[end] > MAX_CHUNK_FRAMES || token_acc + tok_cost > MAX_CHUNK_TOKENS)
            {
                break;
            }
            frame_acc += frames[end];
            token_acc += tok_cost;
            end += 1;
            if midi[end - 1] <= 0 && end < midi.len() {
                last_rest_break = Some(end);
            }
        }
        if end < midi.len() {
            if let Some(rest_end) = last_rest_break {
                if rest_end > start {
                    end = rest_end;
                }
            }
        }
        chunks.push((start, end));
        start = end;
    }
    chunks
}

fn plan_chunk_tokens(
    midi: &[i32],
    note_syllable: &[Option<usize>],
    syllables: &[Syllable],
) -> (Vec<PlannedToken>, Vec<(usize, usize, Option<usize>)>) {
    let mut planned: Vec<PlannedToken> = Vec::new();
    planned.push(PlannedToken {
        symbol: "<bos>".to_string(),
        tone: 0,
        role: TokenRole::Edge,
        midi: 0,
        word_initial: false,
    });

    // Track per-note slice `(token_start, token_end, nucleus_token_idx)` inside `planned`.
    let mut note_spans: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(midi.len());
    let mut prev_was_sung = false;

    for (ni, &m) in midi.iter().enumerate() {
        if let Some(si) = note_syllable[ni] {
            let syl = &syllables[si];
            // Emit a 0-frame `#1` word boundary between consecutive sung words so the encoder sees
            // training-distribution word boundaries without inserting any acoustic pause.
            if prev_was_sung && syl.word_start {
                planned.push(PlannedToken {
                    symbol: "#1".to_string(),
                    tone: 0,
                    role: TokenRole::Boundary,
                    midi: 0,
                    word_initial: false,
                });
            }
            let tok_start = planned.len();
            let clamped_midi = m.clamp(36, 84);
            for (ti, (sym, orig_tone)) in syl.tokens.iter().enumerate() {
                let is_nucleus = ti == syl.nucleus;
                // Level Mandarin tones to steady Tone 1 during singing so sustained vowels stay
                // open and resonant without Tone-3 glottal creak or Tone-4 energy dropoff.
                // Promote unstressed English vowel nuclei (`6`) to secondary stress (`8`) so held
                // syllables like `twink-le`, `lit-tle`, and `won-der` keep full singing energy and
                // natural vowel color without over-accented harshness.
                let sing_tone = if is_nucleus && syl.is_zh {
                    1
                } else if is_nucleus && !syl.is_zh && *orig_tone == 6 {
                    8
                } else {
                    *orig_tone
                };
                let role = if is_nucleus {
                    TokenRole::VowelNucleus
                } else if is_zh_unvoiced_obstruent(sym) || is_en_unvoiced_obstruent(sym) {
                    TokenRole::UnvoicedConsonant
                } else {
                    TokenRole::VoicedConsonant
                };
                planned.push(PlannedToken {
                    symbol: sym.clone(),
                    tone: sing_tone,
                    role,
                    midi: clamped_midi,
                    word_initial: syl.word_start && ti < syl.nucleus,
                });
            }
            note_spans.push((tok_start, planned.len(), Some(tok_start + syl.nucleus)));
            prev_was_sung = true;
        } else {
            let tok_start = planned.len();
            planned.push(PlannedToken {
                symbol: "#2".to_string(),
                tone: 0,
                role: TokenRole::Rest,
                midi: 0,
                word_initial: false,
            });
            note_spans.push((tok_start, planned.len(), None));
            prev_was_sung = false;
        }
    }

    planned.push(PlannedToken {
        symbol: "<eos>".to_string(),
        tone: 0,
        role: TokenRole::Edge,
        midi: 0,
        word_initial: false,
    });

    (planned, note_spans)
}

fn allocate_chunk_durations(
    planned: &[PlannedToken],
    note_spans: &[(usize, usize, Option<usize>)],
    note_frames: &[usize],
    predicted: &[usize],
) -> Vec<usize> {
    let mut durs = vec![0usize; planned.len()];
    durs[0] = SING_LEAD_FRAMES;
    durs[planned.len() - 1] = SING_TRAIL_FRAMES;

    for (ni, &(t_start, t_end, nuc_opt)) in note_spans.iter().enumerate() {
        let budget = note_frames[ni];
        let Some(nuc) = nuc_opt else {
            durs[t_start] = budget.max(2);
            continue;
        };
        let count = t_end - t_start;
        if count == 1 {
            durs[nuc] = budget.max(4);
            continue;
        }

        // Allocate crisp, bounded durations to onset/coda consonants and give all
        // remaining frames to the vowel nucleus.
        let mut cons_total = 0usize;
        for ti in t_start..t_end {
            if ti == nuc {
                continue;
            }
            let pred = predicted[ti];
            let sym = planned[ti].symbol.as_str();
            let is_coda = ti > nuc;
            let d = if is_coda && is_sonorant_consonant(sym) {
                pred.clamp(3, 6)
            } else if !is_coda && !is_en_phone(sym) {
                // Mandarin initial: crisp 1..=3 frames on fast notes (e.g. eighth notes),
                // 2..=4 frames on normal notes so syllables connect smoothly in legato.
                if budget < 36 {
                    pred.clamp(1, 3)
                } else {
                    pred.clamp(2, 4)
                }
            } else if is_en_unvoiced_obstruent(sym) {
                if planned[ti].word_initial {
                    // Word-initial English unvoiced stops/fricatives (T/S/HH): crisp 2..=3 frames.
                    pred.clamp(2, 3)
                } else {
                    // Word-internal/coda unvoiced stops (K in twinkle, T in little/what): tight 1..=2 frames.
                    pred.clamp(1, 2)
                }
            } else {
                pred.clamp(2, 4)
            };
            durs[ti] = d;
            cons_total += d;
        }

        // Reserve at least 4 frames (or >=55% of budget on short notes) for the vowel.
        let min_vowel = if budget >= 8 {
            (budget * 55 / 100).max(4)
        } else {
            budget.saturating_sub(count - 1).max(2)
        };
        let max_cons = budget.saturating_sub(min_vowel);
        if cons_total > max_cons && cons_total > 0 {
            let mut remaining = max_cons;
            let cons_count = count - 1;
            let mut seen = 0usize;
            for ti in t_start..t_end {
                if ti == nuc {
                    continue;
                }
                seen += 1;
                let left_after = cons_count - seen;
                let scaled = ((durs[ti] * max_cons) / cons_total)
                    .clamp(1, remaining.saturating_sub(left_after).max(1));
                durs[ti] = scaled;
                remaining = remaining.saturating_sub(scaled);
            }
            cons_total = (t_start..t_end)
                .filter(|&ti| ti != nuc)
                .map(|ti| durs[ti])
                .sum();
        }

        durs[nuc] = budget.saturating_sub(cons_total).max(2);
    }
    durs
}

#[allow(clippy::too_many_arguments)]
fn synthesize_sing_chunk(
    model: &Model<'_>,
    symbols_to_id: &HashMap<String, usize>,
    film: &FilmAdapter<'_>,
    midi: &[i32],
    note_frames: &[usize],
    note_beats: &[f32],
    note_syllable: &[Option<usize>],
    syllables: &[Syllable],
    vibrato: f32,
    seed: u32,
    _is_first: bool,
    is_last: bool,
) -> Result<chibi_tts::model::Output, String> {
    let (planned, note_spans) = plan_chunk_tokens(midi, note_syllable, syllables);

    let sym_strings: Vec<String> = planned.iter().map(|p| p.symbol.clone()).collect();
    let ids = resolve_symbol_ids(symbols_to_id, &sym_strings)?;
    let stress: Vec<usize> = planned.iter().map(|p| usize::from(p.tone)).collect();
    let options = Options {
        voice: 0,
        speed: 1.0,
        pitch_shift: 0.0,
        pitch_range: 1.0,
        seed,
    };

    let sample_rate = model.config.sample_rate;
    let hop = model.config.hop;

    model.synthesize_with_film_and_controls::<String>(
        &ids,
        &stress,
        &options,
        Some(film),
        None,
        None,
        |predicted| Ok(allocate_chunk_durations(&planned, &note_spans, note_frames, &predicted)),
        |_net_f0, durs| {
            Ok(build_singing_f0(
                &planned,
                &note_spans,
                note_beats,
                durs,
                vibrato,
                seed,
                is_last,
                sample_rate,
                hop,
            ))
        },
    )
}

/// Builds a smooth, continuous expressive singing F0 contour in Hz (`0.0` ONLY on rests and edges).
///
/// Includes interval-proportional portamento, subtle ascending-leap overshoot, phrase-start chest
/// scoop, phrase-end tender release fall, progressive delayed vibrato on held notes (`>= 1.2`
/// beats), and gentle low-frequency human pitch micro-drift (`±4` cents) while keeping sustained
/// note medians accurately centered in tune.
#[allow(clippy::too_many_arguments)]
fn build_singing_f0(
    planned: &[PlannedToken],
    note_spans: &[(usize, usize, Option<usize>)],
    note_beats: &[f32],
    durs: &[usize],
    vibrato: f32,
    seed: u32,
    is_last_chunk: bool,
    sample_rate: f32,
    hop: usize,
) -> Vec<f32> {
    let total_frames: usize = durs.iter().sum();
    let mut f0 = vec![0.0f32; total_frames];
    let frame_sec = hop as f32 / sample_rate;
    // Slight deterministic per-seed vibrato rate & phase offset so duet voices shimmer
    // independently instead of phase-locking.
    let seed_frac = ((seed.wrapping_mul(2654435761)) >> 16) as f32 / 65536.0;
    let seed_frac2 = ((seed.wrapping_mul(2246822519).wrapping_add(3266489917)) >> 16) as f32 / 65536.0;
    let vib_rate_offset = (seed_frac - 0.5) * 0.45;
    let vib_phase_init = seed_frac * 2.0 * PI;
    let drift_phase_init = seed_frac2 * 2.0 * PI;

    let vib_delay_frames = (VIBRATO_DELAY_SEC / frame_sec).round() as usize;
    let vib_ramp_frames = (VIBRATO_RAMP_SEC / frame_sec).round().max(4.0) as usize;
    let overshoot_frames = (0.085 / frame_sec).round().max(4.0) as usize;

    // Precompute frame start offsets for every token.
    let mut tok_start_frame = Vec::with_capacity(durs.len() + 1);
    let mut acc = 0usize;
    for &d in durs {
        tok_start_frame.push(acc);
        acc += d;
    }
    tok_start_frame.push(acc);

    let last_sung_span = note_spans.iter().rposition(|s| s.2.is_some());
    let mut prev_sung_midi: Option<f32> = None;

    for (ni, &(t_start, t_end, nuc_opt)) in note_spans.iter().enumerate() {
        let Some(nuc) = nuc_opt else {
            prev_sung_midi = None;
            continue;
        };
        let target_midi = planned[nuc].midi as f32;
        let note_frame_start = tok_start_frame[t_start];
        let note_frame_end = tok_start_frame[t_end];
        let note_len = note_frame_end.saturating_sub(note_frame_start);
        let nuc_frame_start = tok_start_frame[nuc];
        let nuc_frame_end = tok_start_frame[nuc + 1];
        let nuc_len = nuc_frame_end.saturating_sub(nuc_frame_start);
        let beats = note_beats.get(ni).copied().unwrap_or(1.0);

        let next_is_rest = note_spans
            .get(ni + 1)
            .map(|s| s.2.is_none())
            .unwrap_or(is_last_chunk && last_sung_span == Some(ni));

        // Interval-proportional portamento + ascending leap overshoot.
        let (start_midi, raw_glide, overshoot_st) = match prev_sung_midi {
            Some(prev) => {
                let diff = target_midi - prev;
                let leap = diff.abs();
                if leap < 0.01 {
                    // Subtle -15 cent re-articulation on repeated pitches.
                    (target_midi - 0.15, 2usize, 0.0f32)
                } else if leap <= 1.5 {
                    (prev, 3usize, 0.0f32)
                } else if leap <= 2.5 {
                    (prev, 4usize, 0.0f32)
                } else if leap <= 3.5 {
                    (prev, 5usize, 0.0f32)
                } else if leap <= 4.5 {
                    (prev, 6usize, 0.0f32)
                } else {
                    let g = if leap <= 6.5 {
                        7usize
                    } else if leap <= 8.5 {
                        8usize
                    } else {
                        9usize
                    };
                    let ov = if diff >= 5.0 && note_len >= 16 {
                        (0.12 + 0.01 * (diff - 5.0).min(6.0)).min(0.18)
                    } else {
                        0.0
                    };
                    (prev, g, ov)
                }
            }
            None => {
                // Phrase start: warm -50 cent chest-to-pitch scoop over 4–5 frames.
                (target_midi - 0.50, 5usize, 0.0f32)
            }
        };
        let glide_frames = raw_glide.min((note_len * 2 / 5).max(1));

        // Phrase-end tender release fall (-15 cents over final 8–10 frames).
        let release_frames = if next_is_rest && note_len >= 20 {
            9usize.min(note_len / 3)
        } else {
            0usize
        };
        let release_fall_st = 0.15f32;

        // Progressive vibrato depth & integrated phase on held notes (>= 1.2 beats).
        let vib_depth_cents = if beats >= 1.75 {
            VIBRATO_DEPTH_LONG_CENTS
        } else if beats >= 1.2 {
            VIBRATO_DEPTH_MED_CENTS
        } else {
            0.0
        };
        let mut vib_phase = vib_phase_init + (ni as f32) * 0.7;

        for ti in t_start..t_end {
            let role = planned[ti].role;
            let f_start = tok_start_frame[ti];
            let f_end = tok_start_frame[ti + 1];
            if matches!(role, TokenRole::Rest | TokenRole::Edge | TokenRole::Boundary) {
                continue;
            }

            for frame in f_start..f_end {
                let since_note = frame.saturating_sub(note_frame_start);
                let mut midi_val = if since_note < glide_frames && glide_frames > 0 {
                    let u = (since_note as f32 + 0.5) / glide_frames as f32;
                    let w = 0.5 - 0.5 * (PI * u).cos();
                    start_midi + (target_midi - start_midi) * w
                } else {
                    target_midi
                };

                // Smooth natural overshoot settling back to 0 over ~85 ms after ascending leaps.
                if overshoot_st > 0.0 && since_note >= glide_frames.saturating_sub(1) {
                    let ov_pos = since_note - glide_frames.saturating_sub(1);
                    if ov_pos < overshoot_frames {
                        let u = (ov_pos as f32 + 0.5) / overshoot_frames as f32;
                        let env = (PI * u).sin() * (1.0 - 0.55 * u);
                        midi_val += overshoot_st * env;
                    }
                }

                // Progressive delayed vibrato + gentle low-frequency human micro-drift on vowels.
                if role == TokenRole::VowelNucleus {
                    let in_nuc = frame - nuc_frame_start;
                    let frames_left = note_frame_end.saturating_sub(frame + 1);

                    // Subtle ±4 cent human micro-drift so held notes never sound quartz-locked.
                    if nuc_len >= 12 {
                        let drift_in = ((in_nuc as f32 + 0.5) / 6.0).min(1.0);
                        let drift_out = ((frames_left as f32 + 0.5) / 4.0).min(1.0);
                        let t_global = frame as f32 * frame_sec;
                        let drift_st = (MICRO_DRIFT_CENTS / 100.0)
                            * drift_in
                            * drift_out
                            * (2.0 * PI * MICRO_DRIFT_HZ * t_global + drift_phase_init).sin();
                        midi_val += drift_st;
                    }

                    // Delayed, progressive vibrato bloom ONLY on held notes (>= 1.2 beats).
                    if vibrato > 0.0 && vib_depth_cents > 0.0 && nuc_len > vib_delay_frames + 5 {
                        if in_nuc >= vib_delay_frames {
                            let since_vib = in_nuc - vib_delay_frames;
                            let t_vib = since_vib as f32 * frame_sec;
                            let rate_t = (t_vib / 0.45).min(1.0);
                            let inst_rate = (VIBRATO_RATE_START_HZ
                                + (VIBRATO_RATE_END_HZ - VIBRATO_RATE_START_HZ) * rate_t
                                + vib_rate_offset)
                                .max(4.2);
                            vib_phase += 2.0 * PI * inst_rate * frame_sec;

                            let ramp_in = if since_vib < vib_ramp_frames {
                                let u = (since_vib as f32 + 0.5) / vib_ramp_frames as f32;
                                0.5 - 0.5 * (PI * u).cos()
                            } else {
                                1.0
                            };
                            let ramp_out = if frames_left < 4 {
                                (frames_left as f32 + 0.5) / 4.0
                            } else {
                                1.0
                            };
                            let vib_st = (vib_depth_cents / 100.0)
                                * vibrato
                                * ramp_in
                                * ramp_out
                                * vib_phase.sin();
                            midi_val += vib_st;
                        }
                    }
                }

                // Tender phrase-end release fall before a rest or utterance end.
                if release_frames > 0 {
                    let tail_start = note_frame_end.saturating_sub(release_frames);
                    if frame >= tail_start {
                        let u = ((frame - tail_start) as f32 + 0.5) / release_frames as f32;
                        let w = 0.5 - 0.5 * (PI * u).cos();
                        midi_val -= release_fall_st * w;
                    }
                }

                f0[frame] = midi_to_hz(midi_val);
            }
        }

        prev_sung_midi = Some(target_midi);
    }

    f0
}

/// Infers whether the melody is in 3/4 waltz meter (`3.0` beats/bar) or 4/4 (`4.0` beats/bar)
/// from phrase beat totals.
fn infer_beats_per_bar(active_midi: &[i32], active_beats: &[f32]) -> f32 {
    let total_beats: f32 = active_beats.iter().copied().sum();
    if total_beats < 5.5 {
        return 4.0;
    }
    let rem3 = (total_beats - 3.0 * (total_beats / 3.0).round()).abs();
    if rem3 > 0.08 {
        return 4.0;
    }
    // Check phrase lengths (each phrase + its trailing rest): in 3/4 songs like Happy New Year,
    // every phrase spans a multiple of 3 beats (e.g. 6, 9, 12 beats).
    let mut phrase_beats = Vec::new();
    let mut acc = 0.0f32;
    let mut in_rest = false;
    for (&m, &b) in active_midi.iter().zip(active_beats) {
        if m <= 0 {
            acc += b;
            in_rest = true;
        } else {
            if in_rest && acc > 0.0 {
                phrase_beats.push(acc);
                acc = 0.0;
            }
            acc += b;
            in_rest = false;
        }
    }
    if acc > 0.0 {
        phrase_beats.push(acc);
    }
    let all_div3 = !phrase_beats.is_empty()
        && phrase_beats
            .iter()
            .all(|&pb| pb >= 2.9 && (pb - 3.0 * (pb / 3.0).round()).abs() <= 0.08);
    if all_div3 {
        3.0
    } else {
        4.0
    }
}

/// Applies smooth phrase-level musical dynamics to singing audio:
/// - Metric beat stress (3/4 STRONG-weak-weak waltz lilt or 4/4 downbeat pulse)
/// - Phrase arch & climax swell (`1.06–1.10x`)
/// - Phrase opening warm soft attack (`0.86x -> 1.0x`)
/// - Subtle legato syllable breath dip (`0.91x`, ~25 ms) between repeated identical pitches
/// - Long sustained note `messa di voce` and tender phrase-end breath taper (`-> 0.56x`)
fn apply_singing_dynamics(
    audio: &mut [f32],
    active_midi: &[i32],
    active_frames: &[usize],
    active_beats: &[f32],
    lead_offset_frames: usize,
    hop: usize,
    sample_rate: f32,
) {
    let total_frames = audio.len() / hop;
    if total_frames == 0 || active_midi.is_empty() {
        return;
    }

    let frame_sec = hop as f32 / sample_rate;
    let beats_per_bar = infer_beats_per_bar(active_midi, active_beats);
    let mut gain = vec![1.0f32; total_frames];

    // Precompute frame start and cumulative beat start for each active note.
    let mut note_fstart = Vec::with_capacity(active_midi.len());
    let mut note_bstart = Vec::with_capacity(active_midi.len());
    let mut cur_f = lead_offset_frames;
    let mut cur_b = 0.0f32;
    for (&nf, &nb) in active_frames.iter().zip(active_beats) {
        note_fstart.push(cur_f);
        note_bstart.push(cur_b);
        cur_f += nf;
        cur_b += nb.max(0.05);
    }

    // Identify contiguous sung phrases separated by rests (`midi <= 0`).
    let mut i = 0usize;
    while i < active_midi.len() {
        if active_midi[i] <= 0 {
            i += 1;
            continue;
        }
        let p_start = i;
        while i < active_midi.len() && active_midi[i] > 0 {
            i += 1;
        }
        let p_end = i;
        let phrase_len = p_end - p_start;

        // Find phrase climax (highest pitch, preferring the middle 35–80% of the phrase).
        let max_midi = active_midi[p_start..p_end].iter().copied().max().unwrap_or(60);

        for ni in p_start..p_end {
            let f0 = note_fstart[ni];
            let nf = active_frames[ni];
            let f1 = (f0 + nf).min(total_frames);
            if f0 >= f1 {
                continue;
            }
            let nb = active_beats[ni];

            // 1. Metric beat stress.
            let beat_in_bar = note_bstart[ni] % beats_per_bar;
            let metric_gain = if (beats_per_bar - 3.0).abs() < 0.1 {
                // 3/4 waltz: STRONG - weak - weak, with light eighth-note pickups.
                if beat_in_bar < 0.15 || beat_in_bar > 2.85 {
                    1.06
                } else if (beat_in_bar - 1.0).abs() < 0.15 {
                    0.94
                } else if (beat_in_bar - 2.0).abs() < 0.15 {
                    0.92
                } else {
                    0.90
                }
            } else {
                // 4/4 pulse: strong beat 1, warm beat 3, lighter beats 2 & 4 and off-beats.
                if beat_in_bar < 0.15 || beat_in_bar > 3.85 {
                    1.05
                } else if (beat_in_bar - 2.0).abs() < 0.15 {
                    1.01
                } else if (beat_in_bar - 1.0).abs() < 0.15 || (beat_in_bar - 3.0).abs() < 0.15 {
                    0.95
                } else {
                    0.91
                }
            };

            // 2. Phrase arch & climax swell.
            let pos = if phrase_len > 1 {
                (ni - p_start) as f32 / (phrase_len - 1) as f32
            } else {
                0.5
            };
            let arch = 0.96 + 0.08 * (PI * pos).sin();
            let climax_boost = if active_midi[ni] == max_midi && phrase_len >= 3 {
                1.04
            } else {
                1.0
            };
            let base_gain = (metric_gain * arch * climax_boost).clamp(0.84, 1.12);

            let is_phrase_start = ni == p_start;
            let is_phrase_end = ni + 1 == p_end;
            let is_repeated_pitch = ni > p_start && active_midi[ni] == active_midi[ni - 1];

            let open_atk_frames = if is_phrase_start {
                ((0.085 / frame_sec).round() as usize).min(nf / 2).max(2)
            } else {
                0
            };
            let rep_dip_frames = if is_repeated_pitch {
                ((0.026 / frame_sec).round() as usize).clamp(2, 3).min(nf / 3)
            } else {
                0
            };

            for f in f0..f1 {
                let rel = f - f0;
                let u = (rel as f32 + 0.5) / nf as f32;
                let mut env = base_gain;

                // Phrase opening warm soft attack (0.86x -> 1.0x).
                if open_atk_frames > 0 && rel < open_atk_frames {
                    let a = (rel as f32 + 0.5) / open_atk_frames as f32;
                    let w = 0.5 - 0.5 * (PI * a).cos();
                    env *= 0.86 + 0.14 * w;
                }

                // Subtle legato breath dip between repeated identical pitches.
                if rep_dip_frames > 0 && rel < rep_dip_frames {
                    let a = (rel as f32 + 0.5) / rep_dip_frames as f32;
                    let dip = (PI * a).sin();
                    env *= 1.0 - 0.09 * dip;
                }

                // Long sustained notes (>= 1.4 beats): messa di voce + tender phrase-end taper.
                if nb >= 1.4 {
                    if u < 0.15 {
                        let a = u / 0.15;
                        let w = 0.5 - 0.5 * (PI * a).cos();
                        env *= 0.88 + 0.12 * w;
                    } else if u < 0.65 {
                        let a = (u - 0.15) / 0.50;
                        env *= 1.0 + 0.045 * (PI * a).sin();
                    } else {
                        let a = (u - 0.65) / 0.35;
                        let w = 0.5 - 0.5 * (PI * a).cos();
                        let end_level = if is_phrase_end { 0.58 } else { 0.88 };
                        env *= 1.0 - (1.0 - end_level) * w;
                    }
                } else if is_phrase_end && nf >= 10 && u >= 0.72 {
                    // Shorter phrase-ending note: gentle breath taper so it never cuts off harshly.
                    let a = (u - 0.72) / 0.28;
                    let w = 0.5 - 0.5 * (PI * a).cos();
                    env *= 1.0 - 0.28 * w;
                }

                gain[f] = env;
            }
        }
    }

    // 3-frame smoothing kernel for click-free transitions.
    let mut smooth = vec![1.0f32; total_frames];
    for t in 0..total_frames {
        let g_prev = if t > 0 { gain[t - 1] } else { gain[t] };
        let g_next = if t + 1 < total_frames { gain[t + 1] } else { gain[t] };
        smooth[t] = 0.25 * g_prev + 0.50 * gain[t] + 0.25 * g_next;
    }

    for t in 0..total_frames {
        let g0 = smooth[t];
        let g1 = if t + 1 < total_frames { smooth[t + 1] } else { g0 };
        let seg = &mut audio[t * hop..(t + 1) * hop];
        for (k, s) in seg.iter_mut().enumerate() {
            let u = k as f32 / hop as f32;
            *s *= g0 + (g1 - g0) * u;
        }
    }
}

/// Adds subtle, intimate warm studio room air (damped low-passed early reflections at 18/31/47/67 ms,
/// ~11% wet) to singing audio only, removing dry closet sterility without muddying diction or
/// changing audio length.
fn apply_singing_room_air(audio: &mut [f32], sample_rate: f32) {
    if audio.len() < 128 {
        return;
    }
    let dry = audio.to_vec();
    let taps: [(usize, f32); 4] = [
        ((0.018 * sample_rate).round() as usize, 0.44),
        ((0.031 * sample_rate).round() as usize, 0.30),
        ((0.047 * sample_rate).round() as usize, 0.18),
        ((0.067 * sample_rate).round() as usize, 0.10),
    ];
    // Warm 1-pole low-pass filter (~3.2 kHz cutoff) on the reflection bus so room air is silky,
    // never metallic or sibilant.
    let alpha = 1.0 - (-2.0 * PI * 3200.0 / sample_rate).exp();
    let wet_mix = 0.115f32;
    let mut lp = 0.0f32;
    for i in 0..audio.len() {
        let mut refl = 0.0f32;
        for &(delay, w) in &taps {
            if i >= delay {
                refl += dry[i - delay] * w;
            }
        }
        lp += alpha * (refl - lp);
        audio[i] = dry[i] * 0.96 + lp * wet_mix;
    }
}

/// Fixed `<bos>`, `<eos>`, and internal breath frame counts for clause-level rap pockets.
pub const RAP_LEAD_FRAMES: usize = 2;
pub const RAP_TRAIL_FRAMES: usize = 3;
const RAP_MID_PAUSE_FRAMES: usize = 4;

/// Splits rap lyrics into rhythmic clauses (half-bars) on newlines and punctuation.
fn split_rap_clauses(text: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        for part in line.split(|c| matches!(c, '，' | ',' | '、' | '；' | ';' | '！' | '!' | '？' | '?' | '。' | '.' | '/')) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                clauses.push(trimmed.to_string());
            }
        }
    }
    clauses
}

/// Plans natural, unstretched durations for one rap clause inside its beat pocket.
///
/// Short clauses keep their natural `1.0x` predicted durations so the remaining time until the
/// next Beat 1 / Beat 3 downbeat becomes a crisp musical breath pocket. Dense clauses that exceed
/// `(clause_beats - 0.25) * frames_per_beat` are smoothly compressed so the next clause still
/// punches squarely on the downbeat.
fn plan_rap_clause_durations(
    syms: &[String],
    predicted: &[usize],
    clause_beats: f32,
    frames_per_beat: f32,
) -> Vec<usize> {
    let mut durs = predicted.to_vec();
    if durs.len() < 2 {
        return durs;
    }
    let last = durs.len() - 1;
    durs[0] = RAP_LEAD_FRAMES;
    durs[last] = RAP_TRAIL_FRAMES;

    let mut nat_frames = 0usize;
    for ti in 1..last {
        let sym = syms[ti].as_str();
        if sym == "#1" {
            durs[ti] = 0;
        } else if sym == "#2" {
            durs[ti] = RAP_MID_PAUSE_FRAMES;
            nat_frames += RAP_MID_PAUSE_FRAMES;
        } else {
            let d = durs[ti].max(2);
            durs[ti] = d;
            nat_frames += d;
        }
    }

    let max_pocket_frames = ((clause_beats - 0.25).max(0.5) * frames_per_beat).round() as usize;
    if nat_frames > max_pocket_frames && nat_frames > 0 {
        let scale = max_pocket_frames as f32 / nat_frames as f32;
        for ti in 1..last {
            if durs[ti] == 0 {
                continue;
            }
            if syms[ti] == "#2" {
                durs[ti] = ((durs[ti] as f32 * scale).round() as usize).clamp(1, RAP_MID_PAUSE_FRAMES);
            } else {
                durs[ti] = ((durs[ti] as f32 * scale).round() as usize).max(2);
            }
        }
    }

    durs
}

/// Synthesizes rhythm-locked rap clauses anchored on Beat 1 / Beat 3 downbeats at `bpm`.
///
/// Uses `Model::synthesize_with_film` (NOT `synthesize_with_film_and_controls`) so `vocoder_f0`
/// is `None` and `is_singing` stays `false`: Mandarin tones and English articulation remain
/// 100% crisp natural speech, never stretched or opera-vocoded.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_rap_lines(
    zh: &ZhFrontend,
    en: &EnFrontend,
    yomi: Option<&MiliYomiZh>,
    model: &Model<'_>,
    symbols_to_id: &HashMap<String, usize>,
    film: &FilmAdapter<'_>,
    text: &str,
    bpm: f32,
    seed: u32,
) -> Result<Speech, String> {
    if !(60.0..=180.0).contains(&bpm) || !bpm.is_finite() {
        return Err("rap bpm must be finite and between 60 and 180".to_string());
    }

    let clauses = split_rap_clauses(text);
    if clauses.is_empty() {
        return Err("rap text must not be empty".to_string());
    }

    let sample_rate = model.config.sample_rate;
    let hop = model.config.hop;
    let frames_per_beat = (60.0 / bpm) * (sample_rate / hop as f32);

    let mut clause_audios: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(clauses.len());
    let mut cursor_beats = 0.0f64;

    for (clause_idx, clause) in clauses.iter().enumerate() {
        let sentences = read_sentences(zh, en, yomi, clause);
        if sentences.is_empty() {
            continue;
        }
        let mut syms = vec!["<bos>".to_string()];
        let mut tones = vec![0u8];
        for (si, sent) in sentences.iter().enumerate() {
            if si > 0 && !matches!(syms.last().map(String::as_str), Some("#2" | "<bos>")) {
                syms.push("#2".to_string());
                tones.push(0);
            }
            for k in 1..sent.symbols.len().saturating_sub(1) {
                let s = sent.symbols[k].as_str();
                if matches!(s, "," | "、" | "…" | "—") {
                    if !matches!(syms.last().map(String::as_str), Some("#2" | "<bos>")) {
                        syms.push("#2".to_string());
                        tones.push(0);
                    }
                    continue;
                }
                if matches!(s, "." | "!" | "?") {
                    continue;
                }
                syms.push(sent.symbols[k].clone());
                tones.push(sent.tones[k]);
            }
        }
        while syms.last().map(String::as_str) == Some("#2") {
            syms.pop();
            tones.pop();
        }
        if syms.len() <= 1 {
            continue;
        }
        syms.push("<eos>".to_string());
        tones.push(0);

        let syl_count = count_token_syllables(&syms, &tones).max(1);
        // Short clauses (<= 9 syllables) land in 2-beat half-bars (Beat 1 / Beat 3);
        // longer unpunctuated clauses span a 4-beat bar (or 8 beats if very long).
        let clause_beats: f32 = if syl_count <= 9 {
            2.0
        } else if syl_count <= 18 {
            4.0
        } else {
            8.0
        };

        let ids = resolve_symbol_ids(symbols_to_id, &syms)?;
        let stress: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options {
            voice: 0,
            speed: 1.24,
            pitch_shift: 0.0,
            pitch_range: 1.22,
            seed: seed.wrapping_add(clause_idx as u32 * 17),
        };

        // Call `synthesize_with_film` (NOT `synthesize_with_film_and_controls`) so `vocoder_f0`
        // is `None` and `is_singing` stays strictly `false`.
        let out = model.synthesize_with_film::<String>(
            &ids,
            &stress,
            &options,
            Some(film),
            None,
            None,
            |predicted| {
                Ok(plan_rap_clause_durations(
                    &syms,
                    &predicted,
                    clause_beats,
                    frames_per_beat,
                ))
            },
        )?;

        let beat_frame = (cursor_beats * f64::from(frames_per_beat)).round() as usize;
        // Anchor the first spoken phoneme (after `RAP_LEAD_FRAMES` of `<bos>`) directly onto
        // `beat_frame`. On Beat 0 where `beat_frame < RAP_LEAD_FRAMES`, trim the excess lead frames.
        let (place_frame, trim_frames) = if beat_frame >= RAP_LEAD_FRAMES {
            (beat_frame - RAP_LEAD_FRAMES, 0)
        } else {
            (0, RAP_LEAD_FRAMES - beat_frame)
        };
        clause_audios.push((place_frame, trim_frames, out.audio, out.f0));
        cursor_beats += f64::from(clause_beats);
    }

    // Pad total duration up to a full 4-beat bar boundary when appropriate so the final beat finishes cleanly.
    let total_beats = if cursor_beats > 0.0 {
        (cursor_beats / 4.0).ceil() * 4.0
    } else {
        4.0
    };
    let total_frames = (total_beats * f64::from(frames_per_beat)).round() as usize;
    let total_samples = total_frames * hop;
    let mut mixed = vec![0.0f32; total_samples];
    let mut full_f0 = vec![0.0f32; total_frames];

    for (place_frame, trim_frames, audio, f0) in clause_audios {
        let trim_samples = (trim_frames * hop).min(audio.len());
        let slice = &audio[trim_samples..];
        let start_sample = place_frame * hop;
        let fade_in = if trim_samples > 0 { 64.min(slice.len()) } else { 0 };
        for (i, &s) in slice.iter().enumerate() {
            let dst = start_sample + i;
            if dst >= mixed.len() {
                break;
            }
            let gain = if i < fade_in {
                (i as f32 + 0.5) / fade_in as f32
            } else {
                1.0
            };
            mixed[dst] += s * gain;
        }
        let f0_slice = &f0[trim_frames.min(f0.len())..];
        for (i, &f) in f0_slice.iter().enumerate() {
            let dst = place_frame + i;
            if dst >= full_f0.len() {
                break;
            }
            full_f0[dst] = f;
        }
    }

    limit_peak(&mut mixed)?;
    Ok(Speech {
        audio: mixed,
        durations: vec![total_frames as u32],
        f0: full_f0,
    })
}

fn count_token_syllables(syms: &[String], tones: &[u8]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let n = syms.len();
    while i < n {
        let s = syms[i].as_str();
        let t = tones[i];
        if is_non_phone(s) {
            i += 1;
            continue;
        }
        if is_en_phone(s) {
            let start = i;
            while i < n && is_en_phone(syms[i].as_str()) {
                i += 1;
            }
            count += (start..i)
                .filter(|&k| (6..=8).contains(&tones[k]) || is_en_vowel(syms[k].as_str()))
                .count();
        } else if (1..=5).contains(&t) {
            count += 1;
            i += 1;
        } else if i + 1 < n && (1..=5).contains(&tones[i + 1]) {
            count += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_to_hz_matches_concert_pitch() {
        assert!((midi_to_hz(69.0) - 440.0).abs() < 1e-4);
        assert!((midi_to_hz(60.0) - 261.6256).abs() < 1e-3);
        assert!((midi_to_hz(48.0) - 130.8128).abs() < 1e-3);
    }

    #[test]
    fn extract_syllables_handles_zh_en_and_bilingual() {
        let zh = ZhFrontend::new();
        let en = EnFrontend::new();

        let zh_syls = extract_syllables(&zh, &en, None, "好一朵美丽的茉莉花");
        assert_eq!(zh_syls.len(), 9);
        assert!(zh_syls.iter().all(|s| s.is_zh));
        // "一" is bare final `i` (1 token), "好" is `h` + `ao` (2 tokens).
        assert_eq!(zh_syls[0].tokens.len(), 2);
        assert_eq!(zh_syls[0].nucleus, 1);
        assert_eq!(zh_syls[1].tokens.len(), 1);
        assert_eq!(zh_syls[1].nucleus, 0);

        let en_syls = extract_syllables(&zh, &en, None, "Twinkle twinkle little star");
        assert_eq!(en_syls.len(), 7);
        assert!(en_syls.iter().all(|s| !s.is_zh));
        let word_starts: Vec<bool> = en_syls.iter().map(|s| s.word_start).collect();
        assert_eq!(word_starts, vec![true, false, true, false, true, false, true]);

        let bi_syls = extract_syllables(&zh, &en, None, "Twinkle twinkle 小星星");
        assert_eq!(bi_syls.len(), 7);
        assert!(!bi_syls[0].is_zh);
        assert!(bi_syls[4].is_zh);
    }

    #[test]
    fn beat_grid_frames_keeps_exact_total_duration_without_drift() {
        let beats = vec![1.0; 16];
        let frames = beat_grid_frames(&beats, 100.0, 24_000.0, 256);
        let total: usize = frames.iter().sum();
        // 16 beats at 100 BPM = 9.6 s = 900.0 frames exactly.
        assert_eq!(total, 900);
    }

    #[test]
    fn plan_chunk_tokens_emits_zero_frame_word_boundaries_promotes_en_stress_and_tightens_internal_stops() {
        let zh = ZhFrontend::new();
        let en = EnFrontend::new();
        let syls = extract_syllables(&zh, &en, None, "Twinkle little star");
        assert_eq!(syls.len(), 5);
        let midi = [60, 60, 67, 67, 69];
        let note_syl: Vec<Option<usize>> = (0..5).map(Some).collect();
        let note_frames = [56, 56, 56, 56, 84];

        let (planned, spans) = plan_chunk_tokens(&midi, &note_syl, &syls);
        let syms: Vec<&str> = planned.iter().map(|p| p.symbol.as_str()).collect();
        // `#1` appears ONLY between words ("Twinkle" -> "little", "little" -> "star"), never mid-word.
        let boundary_indices: Vec<usize> = planned
            .iter()
            .enumerate()
            .filter(|(_, p)| p.role == TokenRole::Boundary)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(boundary_indices.len(), 2, "syms={syms:?}");
        for &bi in &boundary_indices {
            assert_eq!(planned[bi].symbol, "#1");
        }
        // Unstressed English vowel nuclei (AH0 in "-kle", "-tle") are promoted from 6 -> 8.
        for tok in &planned {
            if tok.role == TokenRole::VowelNucleus {
                assert_ne!(tok.tone, 6, "unstressed English vowel should be promoted: {tok:?}");
            }
        }
        // Word-initial T/S have `word_initial = true`, word-internal K (twink-le) and T (lit-tle) are `false`.
        let predicted = vec![8usize; planned.len()];
        let durs = allocate_chunk_durations(&planned, &spans, &note_frames, &predicted);
        for &bi in &boundary_indices {
            assert_eq!(durs[bi], 0, "#1 word boundary must consume 0 frames");
        }
        let total_frames: usize = durs.iter().sum();
        assert_eq!(
            total_frames,
            SING_LEAD_FRAMES + SING_TRAIL_FRAMES + note_frames.iter().sum::<usize>()
        );
        for (tok, &d) in planned.iter().zip(&durs) {
            if tok.role == TokenRole::UnvoicedConsonant {
                if tok.word_initial {
                    assert!((2..=3).contains(&d), "word-initial {} got {d} frames", tok.symbol);
                } else {
                    assert!((1..=2).contains(&d), "word-internal {} got {d} frames", tok.symbol);
                }
            }
        }

        // `build_singing_f0` must keep pitch strictly positive across ALL sung tokens including
        // unvoiced consonants, leaving `0.0` ONLY on edges and rests.
        let note_beats = [1.0, 1.0, 1.0, 1.0, 1.5];
        let f0 = build_singing_f0(&planned, &spans, &note_beats, &durs, 0.85, 41, true, 24_000.0, 256);
        assert_eq!(f0.len(), total_frames);
        let mut off = 0usize;
        for (tok, &d) in planned.iter().zip(&durs) {
            for &hz in &f0[off..off + d] {
                if matches!(tok.role, TokenRole::Edge | TokenRole::Rest | TokenRole::Boundary) {
                    assert_eq!(hz, 0.0, "expected 0 Hz on {:?} ({})", tok.role, tok.symbol);
                } else {
                    assert!(hz > 100.0, "expected continuous >0 Hz on {:?} ({}), got {hz}", tok.role, tok.symbol);
                }
            }
            off += d;
        }
    }

    #[test]
    fn mandarin_initials_stay_crisp_on_fast_and_normal_notes_with_continuous_f0() {
        let zh = ZhFrontend::new();
        let en = EnFrontend::new();
        let syls = extract_syllables(&zh, &en, None, "两只老虎跑得快");
        assert_eq!(syls.len(), 7);
        // Mix of fast eighth notes (25 frames), normal quarter notes (50 frames), and a rest (0).
        let midi = [60, 62, 64, 60, 64, 65, 67, 0];
        let note_syl = [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), None];
        let note_frames = [25, 25, 50, 50, 25, 25, 75, 16];

        let (planned, spans) = plan_chunk_tokens(&midi, &note_syl, &syls);
        let predicted = vec![8usize; planned.len()];
        let durs = allocate_chunk_durations(&planned, &spans, &note_frames, &predicted);
        let note_beats = [0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.5, 0.5];
        let f0 = build_singing_f0(&planned, &spans, &note_beats, &durs, 0.85, 17, true, 24_000.0, 256);

        for (ni, &(t_start, t_end, nuc_opt)) in spans.iter().enumerate() {
            let Some(nuc) = nuc_opt else { continue; };
            for ti in t_start..nuc {
                if note_frames[ni] < 36 {
                    assert!((1..=3).contains(&durs[ti]), "fast ZH initial {} got {} frames", planned[ti].symbol, durs[ti]);
                } else {
                    assert!((2..=4).contains(&durs[ti]), "normal ZH initial {} got {} frames", planned[ti].symbol, durs[ti]);
                }
            }
            let _ = t_end;
        }
        // Rest frames at the end of the phrase must still be 0 Hz; all sung frames must be > 0 Hz.
        let mut off = 0usize;
        for (tok, &d) in planned.iter().zip(&durs) {
            for &hz in &f0[off..off + d] {
                if matches!(tok.role, TokenRole::Edge | TokenRole::Rest | TokenRole::Boundary) {
                    assert_eq!(hz, 0.0);
                } else {
                    assert!(hz > 100.0, "ZH token {} ({:?}) dropped to {hz} Hz", tok.symbol, tok.role);
                }
            }
            off += d;
        }
    }

    #[test]
    fn happy_new_year_bilingual_lyrics_extract_exact_30_syllables() {
        let zh = ZhFrontend::new();
        let en = EnFrontend::new();
        let lyrics = "Happy New Year, Happy New Year, Happy New Year to you all! 我们唱歌，我们跳舞，祝贺大家新年好！";
        let syls = extract_syllables(&zh, &en, None, lyrics);
        let en_count = syls.iter().filter(|s| !s.is_zh).count();
        let zh_count = syls.iter().filter(|s| s.is_zh).count();
        assert_eq!(en_count, 15, "EN syllables: {syls:?}");
        assert_eq!(zh_count, 15, "ZH syllables: {syls:?}");
        assert_eq!(syls.len(), 30);
    }

    #[test]
    fn rap_clauses_split_on_commas_and_never_stretch_short_pockets() {
        let rap_text = "\
一粒米大小，装下双语声音
五兆的底座，离线也能运行";
        let clauses = split_rap_clauses(rap_text);
        assert_eq!(
            clauses,
            vec!["一粒米大小", "装下双语声音", "五兆的底座", "离线也能运行"]
        );

        let fpb = (60.0 / 98.0) * (24_000.0 / 256.0);
        // 5-syllable clause: natural predicted duration = 68 frames (< 1.75 * 57.4 = 100 frames).
        let syms: Vec<String> = vec![
            "<bos>", "i", "l", "i", "#1", "m", "i", "#1", "d", "a", "x", "iao", "<eos>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let predicted = vec![4, 8, 3, 7, 2, 4, 8, 2, 4, 11, 5, 14, 5];
        let durs = plan_rap_clause_durations(&syms, &predicted, 2.0, fpb);

        assert_eq!(durs[0], RAP_LEAD_FRAMES);
        assert_eq!(*durs.last().unwrap(), RAP_TRAIL_FRAMES);
        assert_eq!(durs[4], 0, "#1 must be 0 frames");
        assert_eq!(durs[7], 0, "#1 must be 0 frames");

        let nat_interior: usize = predicted[1..predicted.len() - 1]
            .iter()
            .enumerate()
            .filter(|(i, _)| syms[i + 1] != "#1")
            .map(|(_, &d)| d)
            .sum();
        let planned_interior: usize = durs[1..durs.len() - 1].iter().sum();
        // Short clause MUST keep exact 1.0x natural duration (never stretched!).
        assert_eq!(planned_interior, nat_interior);

        // Dense over-budget clause (160 natural frames in a 2-beat pocket) MUST compress
        // smoothly to fit inside `(2.0 - 0.25) * fpb` with every spoken phone >= 2 frames.
        let dense_syms: Vec<String> = std::iter::once("<bos>")
            .chain(std::iter::repeat("a").take(16))
            .chain(std::iter::once("<eos>"))
            .map(String::from)
            .collect();
        let dense_pred = vec![10usize; dense_syms.len()];
        let dense_durs = plan_rap_clause_durations(&dense_syms, &dense_pred, 2.0, fpb);
        let dense_interior: usize = dense_durs[1..dense_durs.len() - 1].iter().sum();
        let max_pocket = (1.75 * fpb).round() as usize;
        assert!(
            dense_interior <= max_pocket + 4,
            "dense clause {dense_interior} exceeded pocket {max_pocket}"
        );
        for &d in &dense_durs[1..dense_durs.len() - 1] {
            assert!(d >= 2, "spoken phone compressed below 2 frames: {d}");
        }
    }

    #[test]
    fn expressive_f0_has_leap_overshoot_phrase_release_and_in_tune_median() {
        let zh = ZhFrontend::new();
        let en = EnFrontend::new();
        let syls = extract_syllables(&zh, &en, None, "好花");
        // Large ascending 7-semitone leap (C4=60 -> G4=67), held 2.0 beats at phrase end.
        let midi = [60, 67, 0];
        let note_syl = [Some(0), Some(1), None];
        let note_frames = [48, 120, 24];
        let note_beats = [1.0, 2.0, 0.5];

        let (planned, spans) = plan_chunk_tokens(&midi, &note_syl, &syls);
        let predicted = vec![8usize; planned.len()];
        let durs = allocate_chunk_durations(&planned, &spans, &note_frames, &predicted);
        let f0 = build_singing_f0(&planned, &spans, &note_beats, &durs, 1.0, 1, true, 24_000.0, 256);

        // Locate 2nd note (G4 = 391.995 Hz) frames.
        let n2_start = SING_LEAD_FRAMES + note_frames[0];
        let n2_end = n2_start + note_frames[1];
        let g4_hz = midi_to_hz(67.0);

        // Ascending leap should overshoot slightly above G4 right after the portamento glide.
        let peak_early = f0[n2_start + 6..n2_start + 18]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        assert!(
            peak_early > g4_hz * 1.004,
            "expected ascending leap overshoot above G4 ({g4_hz}), got {peak_early}"
        );

        // Sustained interior median should stay accurately in tune (within ±8 cents of G4).
        let mut mid_hz: Vec<f32> = f0[n2_start + 20..n2_end - 15].to_vec();
        mid_hz.sort_by(|a, b| a.total_cmp(b));
        let median_hz = mid_hz[mid_hz.len() / 2];
        let cents_err = 1200.0 * (median_hz / g4_hz).log2().abs();
        assert!(cents_err < 8.0, "median pitch drifted {cents_err:.2} cents from G4");

        // Final frame before rest should show tender release fall below G4.
        let last_hz = f0[n2_end - 1];
        assert!(
            last_hz < g4_hz * 0.995,
            "expected phrase-end release fall below G4 ({g4_hz}), got {last_hz}"
        );
    }

    #[test]
    fn singing_dynamics_and_room_air_preserve_length_and_taper_phrase_ends() {
        // Happy New Year 3/4 meter detection vs 4/4 Twinkle.
        let waltz_midi = [65, 65, 65, 60, 69, 69, 69, 65, 65, 69, 72, 72, 70, 69, 67, 0];
        let waltz_beats = [0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.6, 0.4];
        assert_eq!(infer_beats_per_bar(&waltz_midi, &waltz_beats), 3.0);

        let four_midi = [58, 58, 65, 65, 67, 67, 65, 0];
        let four_beats = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 0.5];
        assert_eq!(infer_beats_per_bar(&four_midi, &four_beats), 4.0);

        // Long phrase-ending note should taper smoothly toward ~0.58x in its final third.
        let hop = 256usize;
        let active_midi = [60, 67];
        let active_frames = [50, 100];
        let active_beats = [1.0, 2.0];
        let lead = SING_LEAD_FRAMES;
        let total_frames = lead + 150 + SING_TRAIL_FRAMES;
        let mut audio = vec![0.5f32; total_frames * hop];
        apply_singing_dynamics(&mut audio, &active_midi, &active_frames, &active_beats, lead, hop, 24_000.0);

        let mid_idx = (lead + 50 + 45) * hop + hop / 2;
        let end_idx = (lead + 50 + 98) * hop + hop / 2;
        assert!(
            audio[end_idx] < audio[mid_idx] * 0.72,
            "expected phrase-end taper: mid={}, end={}",
            audio[mid_idx],
            audio[end_idx]
        );

        let orig_len = audio.len();
        apply_singing_room_air(&mut audio, 24_000.0);
        assert_eq!(audio.len(), orig_len);
        assert!(audio.iter().all(|v| v.is_finite()));
    }
}
