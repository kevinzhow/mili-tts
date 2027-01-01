// Public-domain singing, 2-voice female harmony/canon (suqing + linxi), and rap presets
// plus lightweight pure-JS Float32 accompaniment synthesis (zero external audio downloads).

export const SING_VOICES = ["linxi", "suqing"];
export const SING_LEAD_FRAMES = 4;

export const SONGS = [
  {
    id: "happy_new_year",
    title: { zh: "《新年好》双语", en: "Happy New Year (EN + ZH)" },
    subtitle: { zh: "中英双语 · 苏晴+林溪双声部合唱", en: "Bilingual · Su Qing + Lin Xi duet" },
    defaultForm: "duet",
    defaultVoice: "linxi",
    key: "F",
    beatsPerBar: 3,
    bpm: 108,
    lyrics: "Happy New Year, Happy New Year, Happy New Year to you all! 我们唱歌，我们跳舞，祝贺大家新年好！",
    // Key of F major (1=F4=65, 2=G4=67, 3=A4=69, 4=Bb4=70, 5=C5=72, low-7=E4=64, low-5=C4=60), 3/4 waltz
    lead: [
      65, 65, 65, 60,  69, 69, 69, 65,  65, 69, 72, 72,  70, 69, 67, 0,
      67, 69, 70, 70,  69, 67, 69, 65,  65, 69, 67, 60,  64, 67, 65, 0,
    ],
    // Soprano F-major diatonic 3rds/6ths harmony for suqing over linxi lead (kept warm in F4..D5)
    harmony: [
      69, 69, 69, 65,  72, 72, 72, 69,  69, 72, 69, 69,  74, 72, 72, 0,
      70, 72, 74, 74,  72, 70, 72, 69,  69, 72, 72, 67,  67, 70, 69, 0,
    ],
    beats: [
      0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.6, 0.4,
      0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 1.6, 0.4,
    ],
    canonDelayBeats: 3,
    chords: [
      [0, 3, [53, 57, 60]], [3, 3, [53, 57, 60]],
      [6, 3, [53, 57, 60]], [9, 1.5, [58, 62, 65]], [10.5, 1.5, [48, 55, 60]],
      [12, 3, [58, 62, 65]], [15, 3, [53, 57, 60]],
      [18, 1.5, [53, 57, 60]], [19.5, 1.5, [48, 55, 60]],
      [21, 1, [48, 55, 58]], [22, 2, [53, 57, 60]],
    ],
  },
  {
    id: "molihua",
    title: { zh: "《茉莉花》", en: "Jasmine Flower (Mòlìhuā)" },
    subtitle: { zh: "江苏民歌 · 独唱 / 双声部", en: "Chinese folk · Solo / Duet" },
    defaultForm: "solo",
    defaultVoice: "linxi",
    key: "C",
    beatsPerBar: 4,
    bpm: 92,
    lyrics: "好一朵美丽的茉莉花，好一朵美丽的茉莉花，芬芳美丽满枝桠，又香又白人人夸。",
    // Key of C major: 1=C4(60) 2=D4(62) 3=E4(64) 5=G4(67) 6=A4(69) 1'=C5(72)
    lead: [
      64, 64, 67, 69, 72, 69, 67, 69, 67, 0,
      64, 64, 67, 69, 72, 69, 67, 69, 67, 0,
      67, 67, 67, 64, 67, 69, 67, 0,
      64, 62, 64, 67, 64, 62, 60, 0,
    ],
    // Gentle upper/lower pentatonic harmony for suqing soprano over linxi lead
    harmony: [
      67, 67, 72, 72, 76, 72, 72, 72, 72, 0,
      67, 67, 72, 72, 76, 72, 72, 72, 72, 0,
      72, 72, 72, 67, 72, 74, 72, 0,
      67, 67, 67, 72, 67, 67, 64, 0,
    ],
    beats: [
      1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 2.0, 0.5,
      1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 2.0, 0.5,
      1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 2.5, 0.5,
      1.0, 0.5, 0.5, 1.0, 0.5, 0.5, 3.0, 1.0,
    ],
    canonDelayBeats: 4,
    chords: [
      [0, 4, [48, 55, 60, 64]], [4, 4, [53, 57, 60, 65]],
      [8, 4, [48, 55, 60, 64]], [12, 4, [55, 59, 62, 67]],
      [16, 4, [48, 55, 60, 64]], [20, 4, [53, 57, 60, 65]],
      [24, 4, [55, 59, 62, 67]], [28, 4, [48, 55, 60, 64]],
    ],
  },
  {
    id: "ode_to_joy",
    title: { zh: "《欢乐颂》", en: "Ode to Joy" },
    subtitle: { zh: "贝多芬 · 苏晴+林溪双声部合唱", en: "Beethoven · Su Qing + Lin Xi duet" },
    defaultForm: "duet",
    defaultVoice: "linxi",
    key: "C",
    beatsPerBar: 4,
    bpm: 104,
    lyrics: "欢乐女神圣洁美丽，灿烂光芒照大地，我们心中充满热情，来到你的圣殿里。",
    lead: [
      64, 64, 65, 67,  67, 65, 64, 62,  60, 60, 62, 64,  64, 62, 62, 0,
      64, 64, 65, 67,  67, 65, 64, 62,  60, 60, 62, 64,  62, 60, 60, 0,
    ],
    harmony: [
      67, 67, 69, 72,  71, 69, 67, 67,  64, 64, 65, 67,  67, 67, 67, 0,
      67, 67, 69, 72,  71, 69, 67, 67,  64, 64, 65, 67,  65, 64, 64, 0,
    ],
    beats: [
      1.0, 1.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0,  1.5, 0.5, 1.65, 0.35,
      1.0, 1.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0,  1.5, 0.5, 1.8, 0.2,
    ],
    canonDelayBeats: 4,
    chords: [
      [0, 2, [48, 55, 60, 64]], [2, 1, [53, 57, 60]], [3, 1, [52, 55, 60]],
      [4, 1, [55, 59, 62]], [5, 1, [50, 53, 57]], [6, 1, [48, 52, 55]], [7, 1, [43, 50, 55]],
      [8, 2, [48, 52, 55]], [10, 1, [43, 50, 53]], [11, 1, [48, 52, 55]],
      [12, 1.5, [48, 52, 55]], [13.5, 2.5, [43, 50, 55]],
      [16, 2, [48, 55, 60, 64]], [18, 1, [53, 57, 60]], [19, 1, [52, 55, 60]],
      [20, 1, [55, 59, 62]], [21, 1, [50, 53, 57]], [22, 1, [48, 52, 55]], [23, 1, [43, 50, 55]],
      [24, 2, [48, 52, 55]], [26, 1, [43, 50, 53]], [27, 1, [48, 52, 55]],
      [28, 1.5, [43, 50, 53]], [29.5, 2.5, [48, 52, 55, 60]],
    ],
  },
  {
    id: "twinkle",
    title: { zh: "《小星星》双语", en: "Twinkle Twinkle (EN + ZH)" },
    subtitle: { zh: "中英双语 · 双声部和声", en: "Bilingual · 2-voice harmony" },
    defaultForm: "duet",
    defaultVoice: "linxi",
    key: "Bb",
    beatsPerBar: 4,
    bpm: 100,
    lyrics: "Twinkle twinkle little star, how I wonder what you are. 一闪一闪亮晶晶，满天都是小星星。",
    // Key of Bb major so suqing harmony stays in her warm D4..Bb4 (62..70) sweet spot
    lead: [
      58, 58, 65, 65, 67, 67, 65, 0,  63, 63, 62, 62, 60, 60, 58, 0,
      58, 58, 65, 65, 67, 67, 65, 0,  63, 63, 62, 62, 60, 60, 58, 0,
    ],
    harmony: [
      62, 62, 69, 69, 70, 70, 69, 0,  67, 67, 65, 65, 63, 63, 62, 0,
      62, 62, 69, 69, 70, 70, 69, 0,  67, 67, 65, 65, 63, 63, 62, 0,
    ],
    beats: [
      1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 0.5,  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 0.5,
      1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 0.5,  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 0.5,
    ],
    canonDelayBeats: 4,
    chords: [
      [0, 4, [46, 50, 53, 58]], [4, 2, [51, 55, 58]], [6, 2, [41, 48, 53]],
      [8, 2, [51, 55, 58]], [10, 2, [46, 50, 53]], [12, 2, [41, 48, 51]], [14, 2, [46, 50, 53]],
      [16, 4, [46, 50, 53, 58]], [20, 2, [51, 55, 58]], [22, 2, [41, 48, 53]],
      [24, 2, [51, 55, 58]], [26, 2, [46, 50, 53]], [28, 2, [41, 48, 51]], [30, 2, [46, 50, 53]],
    ],
  },
  {
    id: "frere_jacques",
    title: { zh: "《两只老虎》轮唱", en: "Frère Jacques (Canon)" },
    subtitle: { zh: "双声部卡农轮唱 · 苏晴+林溪", en: "2-voice round · Su Qing + Lin Xi" },
    defaultForm: "canon",
    defaultVoice: "suqing",
    key: "C",
    beatsPerBar: 4,
    bpm: 112,
    lyrics: "两只老虎，两只老虎，跑得快，跑得快，一只没有眼睛，一只没有尾巴，真奇怪，真奇怪。",
    lead: [
      60, 62, 64, 60,  60, 62, 64, 60,
      64, 65, 67, 0,   64, 65, 67, 0,
      67, 69, 67, 65, 64, 60,  67, 69, 67, 65, 64, 60,
      60, 55, 60, 0,   60, 55, 60, 0,
    ],
    harmony: [
      64, 65, 67, 64,  64, 65, 67, 64,
      67, 69, 72, 0,   67, 69, 72, 0,
      72, 74, 72, 69, 67, 64,  72, 74, 72, 69, 67, 64,
      64, 62, 64, 0,   64, 62, 64, 0,
    ],
    beats: [
      1.0, 1.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0,
      1.0, 1.0, 1.75, 0.25, 1.0, 1.0, 1.75, 0.25,
      0.5, 0.5, 0.5, 0.5, 1.0, 1.0,  0.5, 0.5, 0.5, 0.5, 1.0, 1.0,
      1.0, 1.0, 1.75, 0.25, 1.0, 1.0, 1.75, 0.25,
    ],
    canonDelayBeats: 4,
    chords: [
      [0, 4, [48, 52, 55]], [4, 4, [48, 52, 55]],
      [8, 4, [48, 52, 55]], [12, 4, [48, 52, 55]],
      [16, 4, [48, 52, 55]], [20, 4, [48, 52, 55]],
      [24, 4, [48, 55, 60]], [28, 4, [48, 55, 60]],
      [32, 4, [48, 52, 55]],
    ],
  },
  {
    id: "mili_rap",
    title: { zh: "《米粒说唱》", en: "Mili Rap" },
    subtitle: { zh: "卡点说唱 · 林溪 / 苏晴", en: "Beat-locked rap · Lin Xi / Su Qing" },
    defaultForm: "rap",
    defaultVoice: "linxi",
    key: "C",
    beatsPerBar: 4,
    bpm: 98,
    lyrics: [
      "一粒米大小，装下双语声音",
      "五兆的底座，离线也能运行",
      "苏晴配林溪，声线一键切换",
      "轻量适配器，就在网页里面",
      "中英来混读，吐字清晰流畅",
      "不用改权重，照样开口欢唱",
      "节奏踩稳点，说唱轻松上场",
      "米粒浏览器，声音自由绽放",
    ].join("\n"),
    lead: [64, 64, 67, 69, 67, 64, 62, 60],
    harmony: [67, 67, 72, 72, 72, 67, 67, 64],
    beats: [1, 1, 1, 1, 1, 1, 1, 1],
    canonDelayBeats: 4,
    chords: [],
  },
];

export function midiToHz(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/** Synthesizes a soft warm Rhodes-like plucked chord backing track. */
export function synthChordBacking(chords, bpm, totalSamples, sr, leadSamples, gain = 0.085) {
  const out = new Float32Array(totalSamples);
  if (!chords?.length) return out;
  const secPerBeat = 60 / bpm;
  for (const [startBeat, durBeats, notes] of chords) {
    const start = leadSamples + Math.round(startBeat * secPerBeat * sr);
    const len = Math.round(durBeats * secPerBeat * sr);
    const attack = Math.round(0.025 * sr);
    const release = Math.round(0.14 * sr);
    const norm = gain / Math.sqrt(notes.length);
    for (let ni = 0; ni < notes.length; ni++) {
      const hz = midiToHz(notes[ni]);
      const w = (2 * Math.PI * hz) / sr;
      const strum = ni * Math.round(0.012 * sr);
      for (let i = 0; i < len; i++) {
        const idx = start + strum + i;
        if (idx >= totalSamples) break;
        const t = i / sr;
        const decay = Math.exp(-t * 1.8);
        const atk = i < attack ? i / attack : 1;
        const rel = i + release > len ? (len - i) / release : 1;
        const env = atk * rel * (0.35 + 0.65 * decay);
        const ph = w * i;
        const tone =
          Math.sin(ph) +
          0.24 * Math.sin(2 * ph) * Math.exp(-t * 3.0) +
          0.08 * Math.sin(3 * ph) * Math.exp(-t * 5.0);
        out[idx] += tone * env * norm;
      }
    }
  }
  return out;
}

/** Synthesizes a tight boom-bap kick/snare/swing hi-hat + controlled sub-bass groove for rap. */
export function synthRapBeat(totalBeats, bpm, totalSamples, sr) {
  const out = new Float32Array(totalSamples);
  const secPerBeat = 60 / bpm;
  let rng = 0x12345678 >>> 0;
  const nextNoise = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return ((rng >>> 8) / 16777216) * 2 - 1;
  };
  const bassPattern = [45, 45, 48, 43];

  const addKick = (startSample, gain) => {
    const kickLen = Math.round(0.16 * sr);
    let phase = 0;
    for (let i = 0; i < kickLen; i++) {
      const idx = startSample + i;
      if (idx >= totalSamples) break;
      const t = i / sr;
      const freq = 46 + 115 * Math.exp(-t * 34);
      phase += (2 * Math.PI * freq) / sr;
      const click = i < 48 ? (1 - i / 48) * 0.14 : 0;
      out[idx] += (Math.sin(phase) * Math.exp(-t * 16) + click) * gain;
    }
  };

  for (let beat = 0; beat < totalBeats; beat++) {
    const step = beat % 4;
    const beatStart = Math.round(beat * secPerBeat * sr);

    // Crisp punchy kick on Beats 1 & 3, plus a syncopated upbeat kick on Beat 2.5.
    if (step === 0 || step === 2) {
      addKick(beatStart, step === 0 ? 0.34 : 0.30);
    }
    if (step === 1) {
      const upbeatStart = Math.round((beat + 0.5) * secPerBeat * sr);
      addKick(upbeatStart, 0.22);
    }

    // Snappy snare + layered clap on Beats 2 & 4.
    if (step === 1 || step === 3) {
      const snareLen = Math.round(0.125 * sr);
      let lp = 0;
      for (let i = 0; i < snareLen; i++) {
        const idx = beatStart + i;
        if (idx >= totalSamples) break;
        const t = i / sr;
        const n = nextNoise();
        lp = 0.50 * lp + 0.50 * n;
        const hp = n - lp * 0.65;
        const body = Math.sin(2 * Math.PI * 195 * t) * Math.exp(-t * 28);
        const clapBurst = (t < 0.012 || (t > 0.016 && t < 0.028)) ? 1.25 : 0.9;
        out[idx] += (hp * 0.72 * clapBurst + body * 0.28) * Math.exp(-t * 21) * 0.24;
      }
    }

    // Subtle swing 8th-note closed hi-hats (off-beat pushed to 0.54 for boom-bap bounce).
    for (let sub = 0; sub < 2; sub++) {
      const offset = sub === 0 ? 0.0 : 0.54;
      const hatStart = Math.round((beat + offset) * secPerBeat * sr);
      const hatLen = Math.round(0.036 * sr);
      let prev = 0;
      const vel = sub === 0 ? 0.068 : 0.044;
      for (let i = 0; i < hatLen; i++) {
        const idx = hatStart + i;
        if (idx >= totalSamples) break;
        const t = i / sr;
        const n = nextNoise();
        const hp = n - prev;
        prev = n;
        out[idx] += hp * Math.exp(-t * 85) * vel;
      }
    }

    // Clean, controlled sub-bass that anchors the groove without muddying vocals.
    if (step === 0 || step === 2) {
      const bar = Math.floor(beat / 4);
      const hz = midiToHz(bassPattern[bar % bassPattern.length]);
      const len = Math.round(1.35 * secPerBeat * sr);
      for (let i = 0; i < len; i++) {
        const idx = beatStart + i;
        if (idx >= totalSamples) break;
        const t = i / sr;
        const atk = Math.min(1, t / 0.012);
        const env = atk * Math.exp(-t * 2.8);
        const s = Math.sin(2 * Math.PI * hz * t) + 0.14 * Math.sin(4 * Math.PI * hz * t);
        out[idx] += s * env * 0.11;
      }
    }
  }
  return out;
}

/** Mixes Float32 tracks with gains, soft-limits peaks, and normalizes to -1 dBFS (0.891). */
export function mixAndNormalize(tracks) {
  let len = 0;
  for (const { audio } of tracks) if (audio.length > len) len = audio.length;
  const out = new Float32Array(len);
  for (const { audio, gain } of tracks) {
    for (let i = 0; i < audio.length; i++) out[i] += audio[i] * gain;
  }
  let peak = 0;
  for (let i = 0; i < len; i++) {
    let v = out[i];
    if (Math.abs(v) > 0.92) {
      v = Math.sign(v) * (0.92 + 0.08 * Math.tanh((Math.abs(v) - 0.92) / 0.08));
      out[i] = v;
    }
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  if (peak > 1e-6) {
    const scale = 0.89125 / peak;
    for (let i = 0; i < len; i++) out[i] *= scale;
  }
  return out;
}

/** Builds the synthesis plan (using only suqing and linxi) for a chosen song and form. */
export function buildSingPlan(song, form, voice, lyrics, bpm, override = null) {
  const safeVoice = SING_VOICES.includes(voice) ? voice : "linxi";
  const text = (lyrics || song.lyrics).trim() || song.lyrics;
  const lead = override?.lead ?? song.lead;
  const harmony = override?.harmony ?? song.harmony;
  const beats = override?.beats ?? song.beats;
  const chords = override?.chords ?? song.chords;

  if (form === "rap") {
    return {
      mode: "rap",
      voice: safeVoice,
      text,
      bpm,
      seed: safeVoice === "linxi" ? 77 : 91,
    };
  }

  if (form === "duet") {
    return {
      mode: "sing",
      bpm,
      chords,
      parts: [
        { voice: "linxi", label: "linxi", text, midi: lead, beats, vibrato: 0.9, seed: 11, gain: 0.58 },
        { voice: "suqing", label: "suqing", text, midi: harmony, beats, vibrato: 0.9, seed: 29, gain: 0.48 },
      ],
    };
  }

  if (form === "canon") {
    const delay = song.canonDelayBeats ?? 4;
    const part1Midi = [...lead, 0];
    const part1Beats = [...beats, delay];
    const part2Midi = [0, ...lead];
    const part2Beats = [delay, ...beats];
    return {
      mode: "sing",
      bpm,
      chords,
      parts: [
        { voice: "suqing", label: "suqing", text, midi: part1Midi, beats: part1Beats, vibrato: 0.85, seed: 17, gain: 0.54 },
        { voice: "linxi", label: "linxi", text, midi: part2Midi, beats: part2Beats, vibrato: 0.85, seed: 37, gain: 0.54 },
      ],
    };
  }

  return {
    mode: "sing",
    bpm,
    chords,
    parts: [
      { voice: safeVoice, label: safeVoice, text, midi: lead, beats, vibrato: 1.0, seed: 1, gain: 0.92 },
    ],
  };
}
