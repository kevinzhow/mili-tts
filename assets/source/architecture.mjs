// From text to speech, drawn with one real sentence: its reading, tokens, frames, pitch and waveform are example.json's.
import { C } from "./brand.mjs";

const INK = C.ink, SOFT = "#5d6b64", LINE = "#4c5a53", GREEN = "#1f8055", AMBER = "#b97f12";
const PALE = { green: "#e4f2ea", amber: "#fbf0d9", grey: "#f3f6f4" };
const VOICED = new Set(["m", "n", "l", "r"]);

const text = (x, y, s, size, { weight = 500, fill = INK, anchor = "middle" } = {}) =>
  `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${s.replace(/</g, "&lt;")}</text>`;
const box = (x, y, w, h, title, lines, { fill = PALE.grey, edge = LINE } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="14" fill="${fill}" stroke="${edge}" stroke-width="2.5"/>` +
  text(x + w / 2, y + 36, title, 25, { weight: 800 }) + lines.map((l, i) => text(x + w / 2, y + 65 + i * 27, l, 20, { fill: SOFT, weight: 600 })).join("");
const line = (d, { stroke = LINE, dash = "", arrow = true } = {}) =>
  `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="2.5" ${dash && `stroke-dasharray="${dash}"`} ${arrow ? 'marker-end="url(#arrow)"' : ""}/>`;
const CONTOUR = { 1: [0, 0, 0], 2: [1, 0.6, 0], 3: [0.55, 1, 0.3], 4: [0, 0.4, 1], 5: [0.5, 0.5, 0.5] };
const contour = (x, y, tone) => {
  const [a, b, c] = CONTOUR[tone].map((v) => y + v * 13);
  return `<path d="M${x - 10} ${a} Q${x} ${2 * b - (a + c) / 2} ${x + 10} ${c}" fill="none" stroke="${GREEN}" stroke-width="3.5" stroke-linecap="round"/>`;
};

export function architecture({ text: sentence, reading, symbols, tones, durations, f0, audio, hop, rate }) {
  const width = 1800, height = 1180, out = [`<rect width="${width}" height="${height}" fill="#fff"/>
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="${LINE}"/></marker></defs>`];

  // Text and its reading
  out.push(text(40, 62, "Text", 20, { weight: 700, fill: SOFT, anchor: "start" }), text(40, 112, sentence, 30, { weight: 700, anchor: "start" }));
  out.push(line("M316 100 H350"), box(352, 36, 196, 128, "zh_frontend", ["numbers, words,", "pinyin"]), line("M548 100 H582"),
    box(584, 36, 216, 128, "mili-yomi-zh", ["polyphones, pauses", "2.69M parameters"], { fill: PALE.amber, edge: AMBER }), line("M800 100 H834"),
    box(836, 36, 180, 128, "zh_frontend", ["tone changes"]), line("M1016 100 H1048"));
  const cell = 86, left = 1056;
  for (const [i, { char, pinyin, note }] of reading.entries()) {
    const x = left + cell * i + cell / 2;
    if (note) out.push(`<rect x="${x - 40}" y="40" width="80" height="88" rx="12" fill="${note === "polyphone" ? PALE.amber : PALE.green}"/>`);
    out.push(text(x, 72, pinyin, 23, { weight: 700, fill: note === "polyphone" ? "#855a08" : note ? "#17603f" : SOFT }), text(x, 114, char, 34, { weight: 700 }));
  }
  out.push(text(left + cell / 2 - 40, 158, "yī becomes yì", 19, { weight: 700, fill: "#17603f", anchor: "start" }));
  out.push(text(left + cell * reading.length, 158, "行 has two readings here", 19, { weight: 700, fill: "#855a08", anchor: "end" }));

  // Tokens
  const sizes = symbols.map((s) => Math.max(38, 20 + s.length * 13)), total = sizes.reduce((a, b) => a + b + 9, -9);
  let x = width - 56 - total;
  const row = 236;
  out.push(line(`M1770 100 V${row} H${x - 20}`, { arrow: false }));
  const start = x;
  out.push(text(x - 24, row - 16, `${symbols.length} tokens, with tones on the finals`, 20, { weight: 700, fill: SOFT, anchor: "end" }));
  for (const [i, s] of symbols.entries()) {
    out.push(`<rect x="${x}" y="${row - 19}" width="${sizes[i]}" height="38" rx="9" fill="#fff" stroke="#c3cdc7" stroke-width="2"/>`, text(x + sizes[i] / 2, row + 8, s, 21, { weight: 700 }));
    if (tones[i]) out.push(contour(x + sizes[i] / 2, row - 42, tones[i]));
    x += sizes[i] + 9;
  }

  // Voice model
  out.push(`<rect x="50" y="292" width="1700" height="516" rx="22" fill="#fafcfb" stroke="#d5ddd8" stroke-width="2"/>`, line(`M${start} ${row} H22 V452 H78`));
  out.push(text(80, 334, "Voice model · 4.54M parameters · 4.82 MiB in Q8_0, 2.96 MiB in Q4_1", 22, { weight: 800, anchor: "start" }));
  const blocks = [
    ["Text encoder", ["4 blocks, 192 wide", "1.59M"], 262, "green"], ["Duration predictor", ["frames per token", "124K"], 262, "grey"],
    ["Prosody Transformer", ["2 blocks", "794K"], 290, "green"], ["Acoustic Transformer", ["5 blocks", "1.99M"], 300, "green"], ["Source-filter vocoder", ["pulses + noise", "26K"], 290, "amber"],
  ];
  let at = 80;
  const spot = {};
  const frames = durations.reduce((a, b) => a + b, 0);
  for (const [i, [title, lines, w, tint]] of blocks.entries()) {
    out.push(box(at, 390, w, 124, title, lines, { fill: PALE[tint], edge: { green: GREEN, amber: AMBER, grey: LINE }[tint] }));
    spot[title] = { x: at, w };
    if (i < blocks.length - 1) out.push(line(`M${at + w} 452 H${at + w + 57}`));
    at += w + 59;
  }

  // The frames: tokens over time, pitch, waveform
  const px = 190, pw = 1470, step = pw / frames, top = 590, foot = 776;
  const prosody = spot["Prosody Transformer"], vocoder = spot["Source-filter vocoder"], duration = spot["Duration predictor"];
  out.push(line(`M${duration.x + duration.w / 2} 514 V552`), line(`M${prosody.x + prosody.w / 2} 514 V552`), line(`M${vocoder.x + vocoder.w / 2} 514 V552`));
  out.push(text(duration.x + duration.w / 2 + 14, 541, `${frames} frames of ${hop} samples`, 20, { weight: 700, fill: SOFT, anchor: "start" }));
  out.push(text(prosody.x + prosody.w / 2 + 14, 541, "pitch, voicing, energy", 20, { weight: 700, fill: SOFT, anchor: "start" }));
  out.push(text(vocoder.x + vocoder.w / 2 - 14, 541, "24 kHz speech", 20, { weight: 700, fill: SOFT, anchor: "end" }));
  let frame = 0;
  const voicedTokens = [];
  for (const [i, s] of symbols.entries()) {
    const a = px + frame * step, w = durations[i] * step;
    if (durations[i]) {
      out.push(`<rect x="${a}" y="560" width="${Math.max(1, w - 2)}" height="24" rx="5" fill="${tones[i] ? "#cfe6d9" : "#e6ebe8"}"/>`);
      if (!s.startsWith("<")) out.push(text(a + w / 2 - 1, 579, s, 17, { weight: 800 }));
    }
    voicedTokens.push(...Array(durations[i]).fill(tones[i] > 0 || VOICED.has(s)));
    frame += durations[i];
  }
  const [low, high] = [Math.min(...f0), Math.max(...f0)];
  let path = "", pen = false;
  for (const [t, hz] of f0.entries()) {
    if (!voicedTokens[t]) { pen = false; continue; }
    path += `${pen ? "L" : "M"}${(px + (t + 0.5) * step).toFixed(1)} ${(top + 62 - ((hz - low) / (high - low)) * 50).toFixed(1)} `;
    pen = true;
  }
  out.push(`<path d="${path}" fill="none" stroke="${GREEN}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>`);
  const n = 750, per = audio.length / n;
  let wave = "";
  const peak = Math.max(...audio.map(Math.abs));
  for (let i = 0; i < n; i++) {
    const part = audio.slice(Math.floor(i * per), Math.floor((i + 1) * per));
    const [a, b] = [Math.max(...part), Math.min(...part)].map((v) => 728 - (v / peak) * 48);
    wave += `M${(px + (i + 0.5) * (pw / n)).toFixed(1)} ${a.toFixed(1)}V${(b + 0.8).toFixed(1)}`;
  }
  out.push(`<path d="${wave}" stroke="${INK}" stroke-width="1.6"/>`);
  out.push(text(px - 16, top + 40, "pitch", 20, { weight: 700, fill: SOFT, anchor: "end" }), text(px - 16, 735, "audio", 20, { weight: 700, fill: SOFT, anchor: "end" }));
  out.push(text(px + pw, foot + 20, `${(audio.length / rate).toFixed(2)} s, ${audio.length.toLocaleString("en")} samples`, 20, { weight: 700, fill: SOFT, anchor: "end" }));

  // Inside
  const card = (cx, w, title, edge) => `<rect x="${cx}" y="862" width="${w}" height="282" rx="18" fill="#fff" stroke="${edge}" stroke-width="2.5" stroke-dasharray="9 7"/>` + text(cx + 28, 904, title, 25, { weight: 800, anchor: "start" });
  out.push(line("M104 514 V862", { stroke: GREEN, dash: "9 7", arrow: false }), line(`M${vocoder.x + vocoder.w - 30} 514 V862`, { stroke: AMBER, dash: "9 7", arrow: false }));
  out.push(card(50, 780, "Transformer block", GREEN), card(866, 884, "Source-filter vocoder", AMBER));
  out.push(line("M72 990 H98"), box(100, 940, 206, 100, "Self-attention", ["4 heads, rotary"], { fill: PALE.green, edge: GREEN }), line("M306 990 H336"),
    box(338, 940, 206, 100, "Depthwise conv", ["kernel 7"], { fill: PALE.green, edge: GREEN }), line("M544 990 H574"),
    box(576, 940, 196, 100, "Feed-forward", ["640 wide, GELU"], { fill: PALE.green, edge: GREEN }), line("M772 990 H806"));
  out.push(text(78, 1104, "4 in the text encoder, 2 in the prosody and 5 in the acoustic Transformer", 20, { fill: SOFT, weight: 600, anchor: "start" }));
  out.push(text(894, 984, "pitch", 21, { weight: 700, anchor: "start" }), line("M950 977 H988"), box(990, 930, 168, 94, "Pulse train", ["band-limited"]), line("M1158 977 H1192"),
    box(1194, 930, 306, 94, "Harmonic filter", ["80 + 16 cepstral coefficients"], { fill: PALE.amber, edge: AMBER }), line("M1500 977 H1552 V1016"));
  out.push(text(894, 1091, "noise", 21, { weight: 700, anchor: "start" }), line("M954 1084 H1192"),
    box(1194, 1037, 306, 94, "Noise filter", ["32 cepstral coefficients"], { fill: PALE.amber, edge: AMBER }), line("M1500 1084 H1552 V1046"));
  out.push(`<circle cx="1552" cy="1031" r="13" fill="#fff" stroke="${LINE}" stroke-width="2.5"/><path d="M1545 1031 H1559 M1552 1024 V1038" stroke="${LINE}" stroke-width="2.5"/>`, line("M1565 1031 H1610"), text(1622, 1039, "24 kHz", 23, { weight: 800, anchor: "start" }));
  return { width, height, svg: out.join("\n") };
}
