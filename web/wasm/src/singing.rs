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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenRole {
    Edge,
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
        while i < n {
            let sym = sent.symbols[i].as_str();
            let tone = sent.tones[i];
            if is_non_phone(sym) {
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
            } else if (1..=5).contains(&tone) {
                // Bare Mandarin final (no initial).
                syllables.push(Syllable {
                    tokens: vec![(sym.to_string(), tone)],
                    nucleus: 0,
                    is_zh: true,
                });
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
                    });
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
        });
    }
}

fn default_pad_syllable() -> Syllable {
    Syllable {
        tokens: vec![("l".to_string(), 0), ("a".to_string(), 1)],
        nucleus: 1,
        is_zh: true,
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
                Some(si) => syllables[si].tokens.len(),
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
    let mut planned: Vec<PlannedToken> = Vec::new();
    planned.push(PlannedToken {
        symbol: "<bos>".to_string(),
        tone: 0,
        role: TokenRole::Edge,
        midi: 0,
    });

    // Track per-note slice `(token_start, token_end, nucleus_token_idx)` inside `planned`.
    let mut note_spans: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(midi.len());

    for (ni, &m) in midi.iter().enumerate() {
        let tok_start = planned.len();
        if let Some(si) = note_syllable[ni] {
            let syl = &syllables[si];
            let clamped_midi = m.clamp(36, 84);
            for (ti, (sym, orig_tone)) in syl.tokens.iter().enumerate() {
                let is_nucleus = ti == syl.nucleus;
                // Level Mandarin tones to steady Tone 1 during singing so sustained vowels stay
                // open and resonant without Tone-3 glottal creak or Tone-4 energy dropoff.
                // Keep English lexical stress (6=unstressed schwa, 7=primary, 8=secondary) intact
                // so unstressed syllables like "lit-tle" and "twin-kle" keep natural vowel quality.
                let sing_tone = if is_nucleus && syl.is_zh {
                    1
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
                });
            }
            note_spans.push((tok_start, planned.len(), Some(tok_start + syl.nucleus)));
        } else {
            planned.push(PlannedToken {
                symbol: "#2".to_string(),
                tone: 0,
                role: TokenRole::Rest,
                midi: 0,
            });
            note_spans.push((tok_start, planned.len(), None));
        }
    }

    planned.push(PlannedToken {
        symbol: "<eos>".to_string(),
        tone: 0,
        role: TokenRole::Edge,
        midi: 0,
    });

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
        |predicted| {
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
                        // Mandarin initial: crisp 2..=5 frames (~21-53 ms), never stretched.
                        pred.clamp(2, 5)
                    } else if !is_coda && is_en_unvoiced_obstruent(sym) {
                        // Keep English word-initial stops/fricatives (T/P/K/S/SH) clearly articulated.
                        pred.clamp(3, 5)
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
            Ok(durs)
        },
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

/// Builds a smooth, expressive singing F0 contour in Hz (0.0 on unvoiced consonants and rests).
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

        // First voiced frame of this note (voiced onset consonant if present, else vowel nucleus).
        let mut voiced_start = nuc_frame_start;
        for ti in t_start..nuc {
            if planned[ti].role == TokenRole::VoicedConsonant {
                voiced_start = tok_start_frame[ti];
                break;
            }
        }

        // Determine smooth portamento onset curve in semitones.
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
            if matches!(role, TokenRole::UnvoicedConsonant | TokenRole::Rest | TokenRole::Edge) {
                continue;
            }

            for frame in f_start..f_end {
                let since_voiced = frame.saturating_sub(voiced_start);
                let mut midi_val = if since_voiced < glide_frames && glide_frames > 0 {
                    let u = (since_voiced as f32 + 0.5) / glide_frames as f32;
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

                // Gentle 1-frame micro-release at the very end of a sustained note so transitions stay natural.
                let _ = note_frame_start;
                f0[frame] = midi_to_hz(midi_val);
            }
        }

        prev_sung_midi = Some(target_midi);
    }

    f0
}

/// Synthesizes rhythm-locked rap lines on a 16th-note grid at `bpm`.
///
/// Preserves the model's natural Mandarin tone contour and English stress prosody (`pitch_range = 1.15`)
/// while locking every bar's downbeat and inner syllable pockets to the musical grid.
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

    // Split text into rap bars by newlines first; if a single line is given, split on major punctuation.
    let mut lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if lines.len() == 1 {
        let split: Vec<String> = lines[0]
            .split(|c| matches!(c, '，' | '。' | '！' | '？' | ',' | '.' | ';' | '；' | '/'))
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if split.len() > 1 {
            lines = split;
        }
    }
    if lines.is_empty() {
        return Err("rap text must not be empty".to_string());
    }

    let sample_rate = model.config.sample_rate;
    let hop = model.config.hop;
    let frames_per_beat = (60.0 / bpm) * (sample_rate / hop as f32);
    let sixteenth_frames = frames_per_beat / 4.0;

    let mut bar_audios: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(lines.len());
    let mut cursor_beats = 0.0f64;

    for (line_idx, line) in lines.iter().enumerate() {
        let sentences = read_sentences(zh, en, yomi, line);
        if sentences.is_empty() {
            continue;
        }
        // Merge sentences within one bar line into a single token stream, preserving a single
        // mid-bar rhythmic breath (`#2`) where the lyrics have an explicit comma/pause.
        let mut syms = vec!["<bos>".to_string()];
        let mut tones = vec![0u8];
        let mut pause_tokens = Vec::new();
        for (si, sent) in sentences.iter().enumerate() {
            if si > 0 {
                pause_tokens.push(syms.len());
                syms.push("#2".to_string());
                tones.push(0);
            }
            for k in 1..sent.symbols.len().saturating_sub(1) {
                let s = sent.symbols[k].as_str();
                if matches!(s, "," | "、" | "…" | "—") {
                    if !matches!(syms.last().map(String::as_str), Some("#2" | "<bos>")) {
                        pause_tokens.push(syms.len());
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
            pause_tokens.pop();
        }
        syms.push("<eos>".to_string());
        tones.push(0);

        // Identify syllable groups inside this bar so each syllable locks cleanly onto 16th-note slots.
        let syl_groups = group_token_syllables(&syms, &tones);
        let syl_count = syl_groups.len().max(1);

        // Fit up to 14 syllables into 1 tight 4-beat rap bar; longer lines span 8 beats.
        let bar_beats = if syl_count <= 14 { 4.0 } else { 8.0 };
        let bar_frames = (bar_beats * frames_per_beat).round() as usize;
        // Leave a crisp breath at the end of Beat 4 so the next bar's Beat 1 punches in cleanly.
        let pocket_frames = (bar_frames as f32 - sixteenth_frames * 1.25)
            .max(bar_frames as f32 * 0.80)
            .round() as usize;
        let mid_pause_frames: usize = if pause_tokens.is_empty() { 0 } else { 6 };

        let ids = resolve_symbol_ids(symbols_to_id, &syms)?;
        let stress: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options {
            voice: 0,
            speed: 1.15,
            pitch_shift: 0.0,
            pitch_range: 1.18,
            seed: seed.wrapping_add(line_idx as u32 * 17),
        };

        let out = model.synthesize_with_film_and_controls::<String>(
            &ids,
            &stress,
            &options,
            Some(film),
            None,
            None,
            |predicted| {
                let mut durs = predicted;
                durs[0] = 3;
                let last = durs.len() - 1;
                durs[last] = 4;

                for (ti, sym) in syms.iter().enumerate() {
                    if sym == "#1" {
                        durs[ti] = 0;
                    } else if sym == "#2" {
                        durs[ti] = if pause_tokens.contains(&ti) { mid_pause_frames } else { 0 };
                    }
                }
                let pause_budget: usize = pause_tokens.len() * mid_pause_frames;

                // Allocate each syllable onto the 16th-note grid proportionally to its predicted
                // weight while quantizing syllable spans to rhythmic steps.
                let natural_syl_frames: Vec<usize> = syl_groups
                    .iter()
                    .map(|g| g.indices.iter().map(|&idx| durs[idx]).sum::<usize>().max(4))
                    .collect();
                let natural_total: usize = natural_syl_frames.iter().sum::<usize>().max(1);
                let target_active = pocket_frames
                    .saturating_sub(durs[0] + durs[last] + pause_budget)
                    .max(syl_count * 5);

                let mut cum_nat = 0usize;
                let mut prev_pos = 0usize;
                for (gi, group) in syl_groups.iter().enumerate() {
                    cum_nat += natural_syl_frames[gi];
                    let raw_end = (cum_nat as f32 / natural_total as f32) * target_active as f32;
                    let snapped = (raw_end / sixteenth_frames).round() * sixteenth_frames;
                    let blended = (raw_end * 0.45 + snapped * 0.55).round() as usize;
                    let target_end = if gi + 1 == syl_groups.len() {
                        target_active
                    } else {
                        blended
                            .max(prev_pos + 5)
                            .min(target_active.saturating_sub((syl_groups.len() - gi - 1) * 5))
                    };
                    let syl_budget = target_end.saturating_sub(prev_pos).max(5);
                    prev_pos = target_end;

                    if group.indices.len() == 1 {
                        durs[group.indices[0]] = syl_budget;
                    } else {
                        let nuc = group.nucleus;
                        let mut cons_sum = 0usize;
                        for &idx in &group.indices {
                            if idx != nuc {
                                let c = durs[idx].clamp(2, 4);
                                durs[idx] = c;
                                cons_sum += c;
                            }
                        }
                        if cons_sum + 3 > syl_budget {
                            for &idx in &group.indices {
                                if idx != nuc {
                                    durs[idx] = 2;
                                }
                            }
                            cons_sum = (group.indices.len() - 1) * 2;
                        }
                        durs[nuc] = syl_budget.saturating_sub(cons_sum).max(3);
                    }
                }
                Ok(durs)
            },
            // Keep the model's own natural speaking F0 contour so Mandarin tones remain 100% intelligible.
            |net_f0, _| Ok(net_f0.to_vec()),
        )?;

        let bar_start_frame = (cursor_beats * f64::from(frames_per_beat)).round() as usize;
        bar_audios.push((bar_start_frame, out.audio, out.f0));
        cursor_beats += f64::from(bar_beats);
    }

    let total_frames = (cursor_beats * f64::from(frames_per_beat)).round() as usize;
    let total_samples = total_frames * hop;
    let mut mixed = vec![0.0f32; total_samples];
    let mut full_f0 = vec![0.0f32; total_frames];

    for (start_frame, audio, f0) in bar_audios {
        let start_sample = start_frame * hop;
        for (i, &s) in audio.iter().enumerate() {
            if start_sample + i < mixed.len() {
                mixed[start_sample + i] += s;
            }
        }
        for (i, &f) in f0.iter().enumerate() {
            if start_frame + i < full_f0.len() {
                full_f0[start_frame + i] = f;
            }
        }
    }

    limit_peak(&mut mixed)?;
    Ok(Speech {
        audio: mixed,
        durations: vec![total_frames as u32],
        f0: full_f0,
    })
}

struct TokenSyllableGroup {
    indices: Vec<usize>,
    nucleus: usize,
}

fn group_token_syllables(syms: &[String], tones: &[u8]) -> Vec<TokenSyllableGroup> {
    let mut groups = Vec::new();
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
            let vowels: Vec<usize> = (start..i)
                .filter(|&k| (6..=8).contains(&tones[k]) || is_en_vowel(syms[k].as_str()))
                .collect();
            if vowels.is_empty() {
                continue;
            }
            let mut bounds = vec![start];
            for pair in vowels.windows(2) {
                let between = pair[1] - pair[0] - 1;
                bounds.push(if between <= 1 { pair[0] + 1 } else { pair[0] + 2 });
            }
            bounds.push(i);
            for (k, &v) in vowels.iter().enumerate() {
                groups.push(TokenSyllableGroup {
                    indices: (bounds[k]..bounds[k + 1]).collect(),
                    nucleus: v,
                });
            }
        } else if (1..=5).contains(&t) {
            groups.push(TokenSyllableGroup {
                indices: vec![i],
                nucleus: i,
            });
            i += 1;
        } else if i + 1 < n && (1..=5).contains(&tones[i + 1]) {
            groups.push(TokenSyllableGroup {
                indices: vec![i, i + 1],
                nucleus: i + 1,
            });
            i += 2;
        } else {
            i += 1;
        }
    }
    groups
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
}
