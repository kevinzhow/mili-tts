// Pure "傻瓜简谱" (Foolproof Jianpu) parser, serializer, scale snapper,
// lyric syllable splitter, and diatonic auto-harmony / chord generator.

export const MAJOR_OFFSETS = [0, 2, 4, 5, 7, 9, 11];
export const DRAG_MIN_MIDI = 55; // G3
export const DRAG_MAX_MIDI = 74; // D5
export const HARMONY_MAX_MIDI = 70; // Bb4 (suqing warm sweet-spot ceiling)

export const KEYS = [
  { id: "C", label: "1=C", tonic: 60 },
  { id: "F", label: "1=F", tonic: 65 },
  { id: "Bb", label: "1=Bb", tonic: 58 },
  { id: "G", label: "1=G", tonic: 67 },
];

const SEMITONE_TO_DEGREE = [
  { degree: 1, accidental: "" },  // 0
  { degree: 1, accidental: "#" }, // 1
  { degree: 2, accidental: "" },  // 2
  { degree: 3, accidental: "b" }, // 3
  { degree: 3, accidental: "" },  // 4
  { degree: 4, accidental: "" },  // 5
  { degree: 4, accidental: "#" }, // 6
  { degree: 5, accidental: "" },  // 7
  { degree: 5, accidental: "#" }, // 8
  { degree: 6, accidental: "" },  // 9
  { degree: 7, accidental: "b" }, // 10
  { degree: 7, accidental: "" },  // 11
];

export const DURATION_CYCLE = [0.5, 1.0, 1.5, 2.0];

/** Converts a MIDI note number to Jianpu degree/octave/accidental relative to `tonicMidi`. */
export function midiToJianpu(midi, tonicMidi = 60) {
  if (!midi || midi <= 0) {
    return { rest: true, degree: 0, octave: 0, accidental: "", ascii: "0" };
  }
  const diff = Math.round(midi) - tonicMidi;
  const octave = Math.floor(diff / 12);
  const semi = ((diff % 12) + 12) % 12;
  const { degree, accidental } = SEMITONE_TO_DEGREE[semi];
  const octMark = octave < 0 ? ",".repeat(-octave) : octave > 0 ? "'".repeat(octave) : "";
  return {
    rest: false,
    degree,
    octave,
    accidental,
    ascii: `${accidental}${degree}${octMark}`,
  };
}

/** Converts a Jianpu degree (1..7), octave offset, and optional accidental to MIDI. */
export function jianpuToMidi(degree, octave = 0, accidental = "", tonicMidi = 60) {
  if (degree === 0) return 0;
  const base = MAJOR_OFFSETS[degree - 1];
  if (base === undefined) return 0;
  const shift = accidental === "#" || accidental === "♯" ? 1 : accidental === "b" || accidental === "♭" ? -1 : 0;
  return tonicMidi + octave * 12 + base + shift;
}

/** Returns all diatonic major-scale steps in [DRAG_MIN_MIDI, DRAG_MAX_MIDI] for a key, low to high. */
export function getScaleSteps(tonicMidi = 60) {
  const steps = [];
  for (let oct = -2; oct <= 2; oct++) {
    for (let deg = 1; deg <= 7; deg++) {
      const midi = tonicMidi + oct * 12 + MAJOR_OFFSETS[deg - 1];
      if (midi >= DRAG_MIN_MIDI && midi <= DRAG_MAX_MIDI) {
        steps.push({ midi, ...midiToJianpu(midi, tonicMidi) });
      }
    }
  }
  return steps;
}

/** Quantizes a beat duration to the nearest quarter-beat in [0.25, 4.0] and formats its Jianpu suffix. */
export function formatDurationSuffix(beats) {
  const q = Math.max(0.25, Math.min(4.0, Math.round(beats * 4) / 4));
  if (q === 0.25) return "//";
  if (q === 0.5) return "/";
  if (q === 0.75) return "/.";
  if (q === 1.0) return "";
  if (q === 1.25) return ".//"; // rare, handled by parser
  if (q === 1.5) return ".";
  if (q === 1.75) return "..";
  if (q === 2.0) return "-";
  if (q === 2.5) return "-.";
  if (q === 3.0) return "--";
  if (q === 3.5) return "--.";
  if (q === 4.0) return "---";
  // Fallback for 2.25 / 2.75 / 3.25 / 3.75
  const whole = Math.floor(q);
  const frac = q - whole;
  const dashes = whole > 1 ? "-".repeat(whole - 1) : "";
  if (frac === 0.5) return `${dashes}.`;
  if (frac === 0.75) return `${dashes}..`;
  return dashes;
}

/** Parses a Jianpu duration suffix (`/`, `//`, `-`, `.`) into beats. */
export function parseDurationSuffix(suffix) {
  if (!suffix) return 1.0;
  let slashes = 0;
  let dashes = 0;
  let dots = 0;
  for (const ch of suffix) {
    if (ch === "/") slashes++;
    else if (ch === "-") dashes++;
    else if (ch === ".") dots++;
  }
  if (suffix === ".//") return 1.25;
  let beats = 1.0;
  if (slashes > 0) beats /= Math.pow(2, Math.min(slashes, 2));
  if (dashes > 0) {
    beats += dashes;
    if (dots > 0) beats += 0.5 * Math.min(dots, 1);
  } else if (dots === 1) {
    beats *= 1.5;
  } else if (dots >= 2) {
    beats *= 1.75;
  }
  return Math.max(0.25, Math.min(4.0, Math.round(beats * 4) / 4));
}

/** Formats a beat value as a compact label for the bar duration pill. */
export function formatBeatBadge(beats) {
  const q = Math.round(beats * 4) / 4;
  if (q <= 0.25) return "¼";
  if (q === 0.5) return "½";
  if (q === 0.75) return "¾";
  if (q === 1.0) return "1";
  if (q === 1.5) return "1½";
  if (q === 1.75) return "1¾";
  if (q === 2.0) return "2";
  if (q === 2.5) return "2½";
  if (q === 3.0) return "3";
  return String(Number(q.toFixed(2)));
}

/** Serializes MIDI + beats arrays into a clean 1-line Jianpu string with bar lines. */
export function serializeJianpu(midiList, beatsList, tonicMidi = 60, beatsPerBar = 4) {
  const tokens = [];
  let accBeats = 0;
  const barSize = Math.max(1, beatsPerBar || 4);
  for (let i = 0; i < midiList.length; i++) {
    const info = midiToJianpu(midiList[i], tonicMidi);
    const dur = beatsList[i] ?? 1.0;
    const suffix = formatDurationSuffix(dur);
    tokens.push(`${info.ascii}${suffix}`);
    accBeats += Math.round(dur * 4) / 4;
    const isLast = i === midiList.length - 1;
    if (!isLast && accBeats >= barSize - 1e-6) {
      tokens.push("|");
      accBeats = accBeats % barSize;
      if (accBeats > barSize - 1e-6) accBeats = 0;
    }
  }
  return tokens.join(" ");
}

/**
 * Forgiving Jianpu parser.
 * Accepts:
 *  - digits 0..7 (0 = rest)
 *  - optional leading accidental: #, b, ♯, ♭
 *  - octave marks after digit: , _ ̣ (low) or ' ^ ̇ (high)
 *  - duration suffix: /, //, -, --, ., -.
 *  - bar lines | and whitespace are ignored
 */
export function parseJianpu(text, tonicMidi = 60) {
  const midi = [];
  const beats = [];
  const ignored = [];
  if (!text || typeof text !== "string") return { midi, beats, valid: false, ignored };

  // Normalize full-width spaces / dashes / barlines
  const normalized = text
    .replace(/[｜]/g, "|")
    .replace(/[—–]/g, "-")
    .replace(/[’‘]/g, "'")
    .replace(/[，]/g, ",")
    .trim();

  const rawTokens = normalized.split(/\s+/).filter(Boolean);
  const tokenRe = /^([#b♯♭]?)([0-7])([,'_^̣̇]*)([/\-.]*)$/;

  for (const raw of rawTokens) {
    if (raw === "|" || raw === "||") continue;
    // Strip trailing barline if stuck to a token like "5-|"
    const cleaned = raw.replace(/^\|+|\|+$/g, "");
    if (!cleaned) continue;
    const m = cleaned.match(tokenRe);
    if (!m) {
      ignored.push(raw);
      continue;
    }
    const [, accidental, degStr, octMarks, durSuffix] = m;
    const degree = Number(degStr);
    let octave = 0;
    for (const ch of octMarks) {
      if (ch === "," || ch === "_" || ch === "\u0323") octave--;
      else if (ch === "'" || ch === "^" || ch === "\u0307") octave++;
    }
    const noteMidi = degree === 0 ? 0 : jianpuToMidi(degree, octave, accidental, tonicMidi);
    const noteBeats = parseDurationSuffix(durSuffix);
    midi.push(noteMidi);
    beats.push(noteBeats);
  }

  return { midi, beats, valid: midi.length > 0, ignored };
}

/** Splits an English word into approximate singing syllables for bar labels. */
function splitEnglishWord(word) {
  const clean = word.replace(/[^A-Za-z']/g, "");
  if (!clean) return [];
  if (clean.length <= 3) return [clean];

  // Match vowel clusters
  const lower = clean.toLowerCase();
  const vowels = "aeiouy";
  const clusters = [];
  let i = 0;
  while (i < lower.length) {
    if (vowels.includes(lower[i])) {
      const start = i;
      while (i < lower.length && vowels.includes(lower[i])) i++;
      clusters.push([start, i]);
    } else {
      i++;
    }
  }
  if (clusters.length <= 1) return [clean];

  // Handle silent trailing 'e' unless preceded by consonant + 'le' (e.g. twinkle, little)
  if (clusters.length > 1) {
    const last = clusters[clusters.length - 1];
    if (last[0] === lower.length - 1 && lower[last[0]] === "e") {
      const isConsonantLe =
        lower.length >= 3 &&
        lower[lower.length - 2] === "l" &&
        !vowels.includes(lower[lower.length - 3]);
      if (!isConsonantLe) {
        clusters.pop();
      }
    }
  }
  if (clusters.length <= 1) return [clean];

  const out = [];
  let cutStart = 0;
  for (let c = 0; c < clusters.length - 1; c++) {
    const curEnd = clusters[c][1];
    const nextStart = clusters[c + 1][0];
    const gap = nextStart - curEnd;
    let splitAt;
    if (gap <= 1) splitAt = curEnd;
    else if (gap === 2) splitAt = curEnd + 1;
    else splitAt = curEnd + Math.floor(gap / 2);
    out.push(clean.slice(cutStart, splitAt));
    cutStart = splitAt;
  }
  out.push(clean.slice(cutStart));
  return out.filter(Boolean);
}

/** Splits bilingual ZH + EN lyrics into display syllables aligned 1:1 with non-rest notes. */
export function splitLyricsForDisplay(lyrics) {
  if (!lyrics) return [];
  const syllables = [];
  const re = /([\u4e00-\u9fff])|([A-Za-z][A-Za-z']*)/g;
  let m;
  while ((m = re.exec(lyrics)) !== null) {
    if (m[1]) syllables.push(m[1]);
    else if (m[2]) syllables.push(...splitEnglishWord(m[2]));
  }
  return syllables;
}

/** Maps a MIDI note to its nearest diatonic scale index relative to `tonicMidi`. */
function nearestDiatonicIndex(midi, tonicMidi) {
  const diff = midi - tonicMidi;
  const oct = Math.floor(diff / 12);
  const semi = ((diff % 12) + 12) % 12;
  let bestDeg = 0;
  let bestDist = 99;
  for (let d = 0; d < 7; d++) {
    const dist = Math.abs(MAJOR_OFFSETS[d] - semi);
    if (dist < bestDist) {
      bestDist = dist;
      bestDeg = d;
    }
  }
  return oct * 7 + bestDeg;
}

function diatonicIndexToMidi(index, tonicMidi) {
  const oct = Math.floor(index / 7);
  const deg = ((index % 7) + 7) % 7;
  return tonicMidi + oct * 12 + MAJOR_OFFSETS[deg];
}

/**
 * Generates warm diatonic harmony for `suqing` over `lead`,
 * keeping every non-rest note strictly <= HARMONY_MAX_MIDI (Bb4 = 70).
 */
export function buildDiatonicHarmony(lead, tonicMidi = 60) {
  return lead.map((midi) => {
    if (!midi || midi <= 0) return 0;
    const idx = nearestDiatonicIndex(midi, tonicMidi);
    const upper3rd = diatonicIndexToMidi(idx + 2, tonicMidi);
    if (upper3rd >= 62 && upper3rd <= HARMONY_MAX_MIDI) return upper3rd;
    if (upper3rd > HARMONY_MAX_MIDI) {
      const lower6th = upper3rd - 12;
      if (lower6th <= HARMONY_MAX_MIDI) return lower6th;
    }
    if (upper3rd < 62) {
      const upper6th = diatonicIndexToMidi(idx + 5, tonicMidi);
      if (upper6th <= HARMONY_MAX_MIDI) return upper6th;
      return upper3rd;
    }
    return Math.min(HARMONY_MAX_MIDI, upper3rd);
  });
}

/** Generates simple diatonic I/IV/V accompaniment chords matching an edited melody. */
export function buildDiatonicChords(lead, beats, tonicMidi = 60, beatsPerBar = 4) {
  const totalBeats = beats.reduce((a, b) => a + (b || 0), 0);
  if (totalBeats <= 0) return [];
  const barLen = Math.max(2, beatsPerBar || 4);
  // Keep chord roots in a warm mid-low register around C3..G3 (48..55)
  let baseRoot = tonicMidi - 12;
  while (baseRoot > 55) baseRoot -= 12;
  while (baseRoot < 45) baseRoot += 12;

  const chords = [];
  let beatPos = 0;
  let noteIdx = 0;
  let noteBeatStart = 0;

  while (beatPos < totalBeats - 1e-6) {
    const dur = Math.min(barLen, totalBeats - beatPos);
    const barEnd = beatPos + dur;
    // Find the first non-rest note inside this bar to choose I / IV / V
    let chosenDeg = 0;
    let found = false;
    while (noteIdx < lead.length && noteBeatStart < barEnd - 1e-6) {
      const nDur = beats[noteIdx] ?? 1;
      if (!found && lead[noteIdx] > 0 && noteBeatStart + nDur > beatPos + 1e-6) {
        chosenDeg = ((nearestDiatonicIndex(lead[noteIdx], tonicMidi) % 7) + 7) % 7;
        found = true;
      }
      if (noteBeatStart + nDur <= barEnd + 1e-6) {
        noteBeatStart += nDur;
        noteIdx++;
      } else {
        break;
      }
    }
    let triad;
    if (chosenDeg === 3 || chosenDeg === 5) {
      // IV chord
      triad = [baseRoot + 5, baseRoot + 9, baseRoot + 12];
    } else if (chosenDeg === 1 || chosenDeg === 4 || chosenDeg === 6) {
      // V chord
      triad = [baseRoot + 7, baseRoot + 11, baseRoot + 14];
    } else {
      // I chord
      triad = [baseRoot, baseRoot + 4, baseRoot + 7];
    }
    chords.push([Number(beatPos.toFixed(2)), Number(dur.toFixed(2)), triad]);
    beatPos = barEnd;
  }
  return chords;
}
