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

const VIBRATO_RATE_HZ: f32 = 5.3;
const VIBRATO_DEPTH_CENTS: f32 = 18.0;
const VIBRATO_DELAY_FRAMES: usize = 16;
const VIBRATO_RAMP_FRAMES: usize = 14;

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
    note_syllable: &[Option<usize>],
    syllables: &[Syllable],
    vibrato: f32,
    seed: u32,
    _is_first: bool,
    _is_last: bool,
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
                durs,
                vibrato,
                seed,
                sample_rate,
                hop,
            ))
        },
    )
}

/// Builds a smooth, continuous singing F0 contour in Hz (`0.0` ONLY on rests and utterance edges).
///
/// Just like `chibi-tts` speaking mode (`net_f0`), pitch stays continuous (`> 0 Hz`) across all
/// sung consonants including unvoiced obstruents: the neural harmonic filter already attenuates
/// unvoiced consonants with natural coarticulation, so muting `vocoder_f0` on consonants would
/// double-mute transitions and carve silence holes between syllables.
fn build_singing_f0(
    planned: &[PlannedToken],
    note_spans: &[(usize, usize, Option<usize>)],
    durs: &[usize],
    vibrato: f32,
    seed: u32,
    sample_rate: f32,
    hop: usize,
) -> Vec<f32> {
    let total_frames: usize = durs.iter().sum();
    let mut f0 = vec![0.0f32; total_frames];
    let frame_sec = hop as f32 / sample_rate;
    // Slight deterministic per-seed vibrato rate & phase offset so duet voices shimmer
    // independently instead of phase-locking their vibratos.
    let seed_frac = ((seed.wrapping_mul(2654435761)) >> 16) as f32 / 65536.0;
    let vib_rate = VIBRATO_RATE_HZ + (seed_frac - 0.5) * 0.55;
    let vib_phase = seed_frac * 2.0 * PI;

    // Precompute frame start offsets for every token.
    let mut tok_start_frame = Vec::with_capacity(durs.len() + 1);
    let mut acc = 0usize;
    for &d in durs {
        tok_start_frame.push(acc);
        acc += d;
    }
    tok_start_frame.push(acc);

    let mut prev_sung_midi: Option<f32> = None;

    for &(t_start, t_end, nuc_opt) in note_spans {
        let Some(nuc) = nuc_opt else {
            prev_sung_midi = None;
            continue;
        };
        let target_midi = planned[nuc].midi as f32;
        let note_frame_start = tok_start_frame[t_start];
        let note_frame_end = tok_start_frame[t_end];
        let nuc_frame_start = tok_start_frame[nuc];
        let nuc_frame_end = tok_start_frame[nuc + 1];
        let nuc_len = nuc_frame_end - nuc_frame_start;

        // Determine smooth portamento onset curve in semitones starting from the very first frame
        // of the note (carrying smoothly through the onset consonant into the vowel nucleus).
        let (start_midi, glide_frames) = match prev_sung_midi {
            Some(prev) => {
                let leap = (target_midi - prev).abs();
                if leap < 0.01 {
                    // Subtle -15 cent re-articulation on repeated pitches so consecutive identical
                    // notes do not merge into a flat monotone.
                    (target_midi - 0.15, 2usize)
                } else if leap >= 5.0 {
                    (prev, 4usize)
                } else {
                    (prev, 3usize)
                }
            }
            None => {
                // Warm -22 cent attack scoop after silence or at phrase start.
                (target_midi - 0.22, 2usize)
            }
        };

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

                // Add smooth delayed vibrato on sustained vowel nuclei.
                if vibrato > 0.0 && role == TokenRole::VowelNucleus && nuc_len > VIBRATO_DELAY_FRAMES + 4 {
                    let in_nuc = frame - nuc_frame_start;
                    if in_nuc >= VIBRATO_DELAY_FRAMES {
                        let since_vib = in_nuc - VIBRATO_DELAY_FRAMES;
                        let ramp_in = if since_vib < VIBRATO_RAMP_FRAMES {
                            let u = (since_vib as f32 + 0.5) / VIBRATO_RAMP_FRAMES as f32;
                            0.5 - 0.5 * (PI * u).cos()
                        } else {
                            1.0
                        };
                        let frames_left = note_frame_end.saturating_sub(frame + 1);
                        let ramp_out = if frames_left < 3 {
                            (frames_left as f32 + 0.5) / 3.0
                        } else {
                            1.0
                        };
                        let t_sec = since_vib as f32 * frame_sec;
                        let vib_semitones = (VIBRATO_DEPTH_CENTS / 100.0)
                            * vibrato
                            * ramp_in
                            * ramp_out
                            * (2.0 * PI * vib_rate * t_sec + vib_phase).sin();
                        midi_val += vib_semitones;
                    }
                }

                f0[frame] = midi_to_hz(midi_val);
            }
        }

        prev_sung_midi = Some(target_midi);
    }

    f0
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
        let f0 = build_singing_f0(&planned, &spans, &durs, 0.85, 41, 24_000.0, 256);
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
        let f0 = build_singing_f0(&planned, &spans, &durs, 0.85, 17, 24_000.0, 256);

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
}
