import { cells, loudness, rest, rested, wav } from "./reading.js";
import { SING_LEAD_FRAMES, SONGS, buildSingPlan, midiToHz } from "./sing.js";
import { analyzeVisemes, createMascot, sampleVisemeTrack } from "./mascot.js";
import {
  DURATION_CYCLE,
  KEYS,
  buildDiatonicChords,
  buildDiatonicHarmony,
  formatBeatBadge,
  getScaleSteps,
  midiToJianpu,
  parseJianpu,
  serializeJianpu,
  splitLyricsForDisplay,
} from "./jianpu.js";

const $ = (id) => document.getElementById(id);
const form = $("speak"), field = $("text"), button = $("go"), rice = $("rice"), note = $("note"), save = $("save");
const speakPanel = $("speak-panel"), singPanel = $("sing-panel");
const modeSpeak = $("mode-speak"), modeSing = $("mode-sing");
const singForm = $("sing-form"), singLyrics = $("sing-lyrics"), singGo = $("sing-go");
const singNote = $("sing-note"), singSave = $("sing-save"), singBars = $("sing-bars");
const singBpm = $("sing-bpm"), singBpmValue = $("sing-bpm-value"), singBacking = $("sing-backing");
const singVoices = $("sing-voices"), singDuoBadge = $("sing-duo-badge");
const singSongTitle = $("sing-song-title"), singPartLabel = $("sing-part-label"), singPresets = $("sing-presets");
const jianpuControls = $("jianpu-controls"), jianpuEditor = $("jianpu-editor"), jianpuTrack = $("jianpu-track");
const jianpuKey = $("jianpu-key"), jianpuAutosing = $("jianpu-autosing"), jianpuReset = $("jianpu-reset");
const jianpuInput = $("jianpu-input"), jianpuApply = $("jianpu-apply");
const speakMascotEl = $("speak-mascot"), singMascotsEl = $("sing-mascots");

const FRAMES_A_GRAIN = 3;
const lang = document.documentElement.lang === "en" ? "en" : "zh";
const WORDS = {
  zh: {
    voices: { suqing: "苏晴", linxi: "林溪", luchuan: "陆川" },
    download: (percent) => `下载模型 ${percent}%`, prepare: "正在准备", speak: "读出来", sing: "唱出来", stop: "停止", failed: "加载失败", unable: "无法运行",
    ready: "模型准备好了，合成全在这台设备上完成。切换声音仅需 126 KiB。",
    singReady: "零重训直接歌唱：由同一份 5.1 MB 底座与林溪 / 苏晴 126 KiB 适配器合成。",
    unread: (why) => `没读出来：${why}`,
    unloaded: (why) => `模型没有加载成功：${why}。刷新页面再试一次。`,
    old: "这个浏览器运行不了演示，换新版的 Chrome、Edge、Firefox 或 Safari 试试。",
    fetching: (percent) => `正在加载声音适配器，${percent}%`,
    nothing: "这段文字里没有可以读的内容，请输入中文、英文或中英混读文字。",
    took: (seconds, ms, times) => `${seconds} 秒的声音，合成用了 ${ms} 毫秒，是实时的 ${times} 倍。`,
    singTook: (seconds, ms, times) => `${seconds} 秒的歌声，合成用了 ${ms} 毫秒（${times}× 实时）。`,
    singStep: (step, total, voice) => total > 1 ? `正在合成第 ${step}/${total} 声部（${voice}）…` : `正在合成（${voice}）…`,
    speed: (v) => `${v} 倍`, pitch: (v) => (v ? `${v} 半音` : "原声"),
    bpm: (v) => `${v} BPM`,
    forms: { solo: "独唱", duet: "双声部合唱", canon: "双声部轮唱", rap: "说唱" },
    duoBadge: { duet: "苏晴 (高声部) + 林溪 (主旋律)", canon: "苏晴 + 林溪 (卡农轮唱)" },
  },
  en: {
    voices: { suqing: "Su Qing", linxi: "Lin Xi", luchuan: "Lu Chuan" },
    download: (percent) => `Downloading ${percent}%`, prepare: "Getting ready", speak: "Read aloud", sing: "Sing", stop: "Stop", failed: "Not loaded", unable: "Cannot run",
    ready: "Ready. All synthesis runs on this device, and voice switching loads only 126 KiB.",
    singReady: "Zero-retrain singing from the same 5.1 MB trunk and Lin Xi / Su Qing 126 KiB adapters.",
    unread: (why) => `This could not be read: ${why}`,
    unloaded: (why) => `The models did not load: ${why}. Reload the page to try again.`,
    old: "This browser cannot run the demo. Try a recent Chrome, Edge, Firefox or Safari.",
    fetching: (percent) => `Loading voice adapter, ${percent}%`,
    nothing: "There is nothing to read in this text. Type Chinese, English, or both.",
    took: (seconds, ms, times) => `${seconds} seconds of speech, made in ${ms} ms: ${times} times faster than real time.`,
    singTook: (seconds, ms, times) => `${seconds} seconds of singing, made in ${ms} ms (${times}× real time).`,
    singStep: (step, total, voice) => total > 1 ? `Synthesizing part ${step}/${total} (${voice})…` : `Synthesizing (${voice})…`,
    speed: (v) => `${v}×`, pitch: (v) => (v ? `${v} st` : "Normal"),
    bpm: (v) => `${v} BPM`,
    forms: { solo: "Solo", duet: "2-Voice Duet", canon: "2-Voice Canon", rap: "Rap" },
    duoBadge: { duet: "Su Qing (Soprano) + Lin Xi (Lead)", canon: "Su Qing + Lin Xi (Canon)" },
  },
};
const words = WORDS[lang];

const worker = new Worker("worker.js", { type: "module" });
let sampleRate = 24000, hop = 256, ready = false;
let context = null, run = null, singRun = null, runs = 0;
let currentSong = SONGS[0]; // Default to Happy New Year bilingual 2-voice duet in Sing mode

// Official animated rice-grain mascots
const speakMascot = createMascot({ variant: "classic", baseTilt: 8 });
speakMascotEl?.append(speakMascot.el);
const singMascotMap = new Map();
let singMascotSignature = "";

const label = (text, disabled = false) => { button.textContent = text; button.disabled = disabled; };
const singLabel = (text, disabled = false) => { singGo.textContent = text; singGo.disabled = disabled; };

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const t = data.done < 1 ? words.download(Math.floor(data.done * 100)) : words.prepare;
    label(t, true);
    singLabel(t, true);
  } else if (data.type === "ready") {
    ({ sampleRate, hop } = data);
    ready = true;
    offer(data.voices);
    label(words.speak);
    singLabel(words.sing);
    note.textContent = words.ready;
    singNote.textContent = words.singReady;
  } else if (data.type === "error") {
    if (data.id && data.id !== run?.id && data.id !== singRun?.id) return;
    if (singRun && data.id === singRun.id) {
      singNote.textContent = words.unread(data.message);
      finishSing();
      return;
    }
    if (run) run.fetching = false;
    note.textContent = data.id ? words.unread(data.message) : words.unloaded(data.message);
    if (ready) finish();
    else { label(words.failed, true); singLabel(words.failed, true); }
  } else if (data.id === singRun?.id) {
    heardSing(data);
  } else if (data.id === run?.id) {
    heard(data);
  }
};
worker.onerror = () => {
  note.textContent = words.old;
  singNote.textContent = words.old;
  label(words.unable, true);
  singLabel(words.unable, true);
};

// ---------------------------------------------------------------------------
// Speak mode (untouched behavior, all 3 voices: suqing, linxi, luchuan)
// ---------------------------------------------------------------------------
function heard(data) {
  if (data.type === "fetch") { run.fetching = true; note.textContent = words.fetching(Math.floor(data.done * 100)); }
  else if (data.type === "read") {
    if (!data.sentences.length) { note.textContent = words.nothing; return finish(); }
    run.sentences = data.sentences.map((sentence, i) => ({
      ...show(sentence),
      rest: rest(run.text, sentence, data.sentences[i + 1]) / (run.speed * (sentence.default_speed ?? 1)),
    }));
  } else if (data.type === "audio") {
    run.fetching = false;
    const { index, durations, took } = data, audio = rested(data.audio, run.sentences[index].rest, sampleRate, hop);
    durations[durations.length - 1] += (audio.length - data.audio.length) / hop;
    run.took += took;
    run.made += data.audio.length / sampleRate;
    run.audio.push(audio);
    run.sentences[index].visemes = analyzeVisemes(audio, sampleRate);
    fill(run.sentences[index], audio, durations);
    play(run.sentences[index], audio);
    const seconds = run.audio.reduce((sum, part) => sum + part.length, 0) / sampleRate;
    note.textContent = words.took(seconds.toFixed(1), Math.round(run.took), Math.round((run.made * 1000) / Math.max(run.took, 1)));
  } else if (data.type === "done") {
    run.complete = true;
    if (save.href) URL.revokeObjectURL(save.href);
    save.href = URL.createObjectURL(wav(run.audio, sampleRate));
    save.hidden = false;
  }
}

function offer(voices) {
  if (voices.length < 2) return;
  $("voices").append(...voices.map((name, i) => {
    const choice = document.createElement("label"), input = document.createElement("input");
    Object.assign(input, { type: "radio", name: "voice", value: i, checked: i === 0 });
    input.dataset.voice = name;
    input.onchange = () => { if (run || rice.firstChild) { if (run) finish(); form.requestSubmit(); } };
    choice.append(input, words.voices[name] ?? name);
    return choice;
  }));
  $("voices").hidden = false;
}

function show(sentence) {
  const line = document.createElement("p");
  const parts = cells(run.text, sentence).map((cell) => {
    const box = document.createElement("span");
    const hasPinyin = cell.pinyin.length > 0;
    const hasArpa = cell.arpa.length > 0;
    box.className = hasPinyin ? "cell" : hasArpa ? "cell en" : "cell mark";
    const [reading, grains, text] = ["i", "b", "span"].map((tag) => document.createElement(tag));
    reading.textContent = hasPinyin ? cell.pinyin.join(" ") : cell.arpa.join(" ");
    text.textContent = cell.text;
    grains.ariaHidden = "true";
    box.append(reading, grains, text);
    line.append(box);
    return { ...cell, box, grains };
  });
  rice.append(line);
  return { parts };
}

function fill(sentence, audio, durations) {
  const loud = loudness(audio, hop * FRAMES_A_GRAIN);
  const until = [0];
  for (const d of durations) until.push(until.at(-1) + d);
  sentence.grains = [];
  let next = 0;
  for (const part of sentence.parts) {
    const end = until[part.tokens[1]] / FRAMES_A_GRAIN;
    part.from = next;
    for (; next < Math.min(end, loud.length); next++) {
      const grain = document.createElement("s");
      grain.style.height = `${Math.round(9 + loud[next] * 55)}px`;
      part.grains.append(grain);
      sentence.grains.push(grain);
    }
    part.to = next;
  }
}

function play(sentence, audio) {
  const buffer = context.createBuffer(1, audio.length, sampleRate);
  buffer.copyToChannel(audio, 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  sentence.start = Math.max(context.currentTime + 0.05, run.end);
  sentence.seconds = buffer.duration;
  run.end = sentence.start + buffer.duration;
  source.start(sentence.start);
  run.sources.push(source);
  if (!run.drawing) { run.drawing = true; requestAnimationFrame(draw); }
}

function draw() {
  if (!run) return;
  const now = context.currentTime - (context.outputLatency || 0);
  let activeSentence = null;
  for (const sentence of run.sentences) {
    if (sentence.start === undefined) break;
    const at = Math.floor(((now - sentence.start) * sampleRate) / hop / FRAMES_A_GRAIN);
    for (; (sentence.said ??= 0) <= at && sentence.said < sentence.grains.length; sentence.said++) sentence.grains[sentence.said].className = "said";
    for (const part of sentence.parts) part.box.classList.toggle("now", at >= part.from && at < part.to && now < sentence.start + sentence.seconds);
    if (now >= sentence.start && now < sentence.start + sentence.seconds) activeSentence = sentence;
  }
  if (activeSentence?.visemes) {
    speakMascot.setFrame(sampleVisemeTrack(activeSentence.visemes, now - activeSentence.start), { singing: false, bpm: 96 });
  } else {
    speakMascot.setIdle();
  }
  if (run.complete && now > run.end) return finish();
  requestAnimationFrame(draw);
}

function finish() {
  for (const source of run?.sources ?? []) { try { source.stop(); } catch {} }
  for (const box of rice.querySelectorAll(".now")) box.classList.remove("now");
  speakMascot.setIdle();
  if (run?.fetching) note.textContent = words.ready;
  worker.postMessage({ type: "stop" });
  run = null;
  label(words.speak);
}

form.onsubmit = async (event) => {
  event.preventDefault();
  if (!ready) return;
  if (run) return finish();
  if (singRun) finishSing();
  const text = field.value.trim();
  if (!text) { field.focus(); return; }
  context ??= new AudioContext();
  const id = ++runs, speed = Number($("speed").value);
  run = { id, text, speed, sentences: [], audio: [], sources: [], took: 0, made: 0, end: 0, complete: false };
  rice.replaceChildren();
  save.hidden = true;
  label(words.stop);
  await context.resume();
  if (run?.id === id) worker.postMessage({ type: "speak", id, text, voice: Number(form.elements.voice?.value ?? 0), speed, pitch: (Number($("pitch").value) * Math.LN2) / 12 });
};

for (const sample of document.querySelectorAll("#samples button")) {
  sample.onclick = () => {
    field.value = (sample.querySelector("[data-prompt]") ?? sample.querySelector("[lang]") ?? sample).textContent;
    if (run) finish();
    form.requestSubmit();
  };
}
for (const [id, print] of [["speed", (v) => words.speed(v.toFixed(1))], ["pitch", (v) => words.pitch(v && `${v > 0 ? "+" : "−"}${Math.abs(v)}`)]]) {
  const update = () => { $(`${id}-value`).textContent = print(Number($(id).value)); };
  $(id).oninput = update;
  update();
}

// ---------------------------------------------------------------------------
// Sing mode (suqing and linxi only) + Interactive "傻瓜简谱" (Foolproof Jianpu)
// ---------------------------------------------------------------------------
const KEY_TONICS = Object.fromEntries(KEYS.map((k) => [k.id, k.tonic]));
let editor = {
  key: "F",
  tonic: 65,
  lead: [],
  harmony: [],
  beats: [],
  chords: [],
  edited: false,
};
let autoSingTimer = null;
let lastChimeTime = 0;

function selectedSingKind() {
  return singForm.querySelector('input[name="sing-kind"]:checked')?.value ?? "duet";
}

function selectedSingVoice() {
  return singForm.querySelector('input[name="sing-voice"]:checked')?.value ?? "linxi";
}

function playChime(midi) {
  if (!midi || midi <= 0) return;
  const nowMs = performance.now();
  if (nowMs - lastChimeTime < 35) return;
  lastChimeTime = nowMs;
  try {
    context ??= new AudioContext();
    if (context.state === "suspended") context.resume().catch(() => {});
    const t0 = context.currentTime;
    const hz = midiToHz(midi);
    const osc1 = context.createOscillator();
    const osc2 = context.createOscillator();
    const gain = context.createGain();
    const overtone = context.createGain();
    osc1.type = "sine";
    osc1.frequency.setValueAtTime(hz, t0);
    osc2.type = "triangle";
    osc2.frequency.setValueAtTime(hz * 2, t0);
    overtone.gain.setValueAtTime(0.22, t0);
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.linearRampToValueAtTime(0.14, t0 + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0008, t0 + 0.19);
    osc1.connect(gain);
    osc2.connect(overtone);
    overtone.connect(gain);
    gain.connect(context.destination);
    osc1.start(t0);
    osc2.start(t0);
    osc1.stop(t0 + 0.2);
    osc2.stop(t0 + 0.2);
  } catch { /* AudioContext blocked before gesture */ }
}

function syncSingMascots() {
  if (!singMascotsEl) return;
  const kind = selectedSingKind();
  const isPair = kind === "duet" || kind === "canon";
  const voice = selectedSingVoice();
  const sig = isPair ? `pair:${kind}` : `single:${voice}`;
  if (sig === singMascotSignature) return;
  singMascotSignature = sig;

  for (const m of singMascotMap.values()) m.destroy();
  singMascotMap.clear();
  singMascotsEl.replaceChildren();

  if (isPair) {
    const linxi = createMascot({ variant: "linxi", label: words.voices.linxi, baseTilt: 8 });
    linxi.el.dataset.voice = "linxi";
    const suqing = createMascot({ variant: "suqing", label: words.voices.suqing, baseTilt: -6 });
    suqing.el.dataset.voice = "suqing";
    singMascotMap.set("linxi", linxi);
    singMascotMap.set("suqing", suqing);
    singMascotsEl.append(linxi.el, suqing.el);
  } else {
    const solo = createMascot({ variant: voice === "suqing" ? "suqing" : "linxi", label: "", baseTilt: 8 });
    solo.el.dataset.voice = voice;
    singMascotMap.set(voice, solo);
    singMascotsEl.append(solo.el);
  }
}

function reactLeadMascot(midi, steps) {
  if (!midi || midi <= 0) return;
  const target = singMascotMap.get("linxi") ?? singMascotMap.values().next().value;
  if (!target) return;
  const minM = steps?.[0]?.midi ?? 55;
  const maxM = steps?.[steps.length - 1]?.midi ?? 74;
  target.reactToPitch(midi, minM, maxM);
}

function syncSingControls() {
  const kind = selectedSingKind();
  const isPair = kind === "duet" || kind === "canon";
  const isRap = kind === "rap";
  singVoices.hidden = isPair;
  singDuoBadge.hidden = !isPair;
  if (isPair) singDuoBadge.textContent = words.duoBadge[kind];
  singSongTitle.textContent = currentSong.title[lang];
  const vName = words.voices[selectedSingVoice()] ?? selectedSingVoice();
  singPartLabel.textContent = isPair
    ? `${words.voices.suqing} + ${words.voices.linxi} · ${words.forms[kind]}`
    : `${vName} · ${words.forms[kind]}`;

  syncSingMascots();
  singBars.hidden = !isRap;
  jianpuControls.hidden = isRap;
  jianpuEditor.hidden = isRap;
  if (isRap && !singBars.firstChild) renderIdleBars();
}

function renderIdleBars(count = 48) {
  singBars.replaceChildren();
  for (let i = 0; i < count; i++) {
    const s = document.createElement("s");
    s.style.height = `${10 + Math.round(14 * (0.5 + 0.5 * Math.sin(i * 0.45)))}px`;
    singBars.append(s);
  }
}

function updateDerivedHarmony() {
  if (!editor.edited) {
    editor.harmony = [...currentSong.harmony];
    editor.chords = currentSong.chords;
    return;
  }
  editor.harmony = buildDiatonicHarmony(editor.lead, editor.tonic);
  editor.chords = buildDiatonicChords(editor.lead, editor.beats, editor.tonic, currentSong.beatsPerBar ?? 4);
}

function barHeightForMidi(midi, steps) {
  if (!midi || midi <= 0) return 8;
  const minM = steps[0]?.midi ?? 55;
  const maxM = steps[steps.length - 1]?.midi ?? 74;
  const t = Math.max(0, Math.min(1, (midi - minM) / Math.max(1, maxM - minM)));
  return Math.round(20 + t * 66);
}

function fillDegreeLabel(el, info) {
  el.replaceChildren();
  if (info.rest) {
    el.textContent = "0";
    return;
  }
  el.append(document.createTextNode(`${info.accidental}${info.degree}`));
  if (info.octave > 0) {
    const dot = document.createElement("i");
    dot.className = "dot-hi";
    el.append(dot);
  } else if (info.octave < 0) {
    const dot = document.createElement("i");
    dot.className = "dot-lo";
    el.append(dot);
  }
}

function updateBarVisual(col, index, steps) {
  const midi = editor.lead[index] ?? 0;
  const info = midiToJianpu(midi, editor.tonic);
  col.classList.toggle("is-rest", info.rest);
  col.dataset.midi = String(midi);
  col.dataset.jianpu = info.ascii;
  const degEl = col.querySelector(".jp-deg");
  const barEl = col.querySelector(".jp-bar");
  if (degEl) fillDegreeLabel(degEl, info);
  if (barEl) barEl.style.height = `${barHeightForMidi(midi, steps)}px`;
}

function syncJianpuTextFromState() {
  jianpuInput.value = serializeJianpu(editor.lead, editor.beats, editor.tonic, currentSong.beatsPerBar ?? 4);
  jianpuInput.classList.remove("invalid");
  jianpuReset.disabled = !editor.edited;
}

function syncLyricLabels() {
  const syllables = splitLyricsForDisplay(singLyrics.value);
  let sylIdx = 0;
  const cols = jianpuTrack.querySelectorAll(".jp-col");
  for (let i = 0; i < cols.length; i++) {
    const lyrEl = cols[i].querySelector(".jp-lyr");
    if (!lyrEl) continue;
    const isRest = !editor.lead[i] || editor.lead[i] <= 0;
    lyrEl.textContent = isRest ? "·" : (syllables[sylIdx++] ?? "·");
  }
}

function scheduleAutoSing(force = false) {
  if (autoSingTimer) clearTimeout(autoSingTimer);
  if (!ready || selectedSingKind() === "rap") return;
  if (!force && !jianpuAutosing.checked) return;
  autoSingTimer = setTimeout(() => {
    autoSingTimer = null;
    startSingSynthesis(true);
  }, 180);
}

function renderJianpuTrack() {
  const steps = getScaleSteps(editor.tonic);
  const syllables = splitLyricsForDisplay(singLyrics.value);
  const barSize = currentSong.beatsPerBar ?? 4;
  let sylIdx = 0;
  let accBeats = 0;

  const frag = document.createDocumentFragment();
  for (let i = 0; i < editor.lead.length; i++) {
    const midi = editor.lead[i] ?? 0;
    const dur = editor.beats[i] ?? 1.0;
    const info = midiToJianpu(midi, editor.tonic);

    const col = document.createElement("div");
    col.className = "jp-col";
    if (dur <= 0.55) col.classList.add("w-short");
    else if (dur >= 1.95) col.classList.add("w-xlong");
    else if (dur >= 1.35) col.classList.add("w-long");
    if (info.rest) col.classList.add("is-rest");
    col.dataset.index = String(i);
    col.dataset.midi = String(midi);
    col.dataset.jianpu = info.ascii;

    accBeats += Math.round(dur * 4) / 4;
    if (i < editor.lead.length - 1 && accBeats >= barSize - 1e-6) {
      col.classList.add("bar-end");
      accBeats = accBeats % barSize;
      if (accBeats > barSize - 1e-6) accBeats = 0;
    }

    const lane = document.createElement("div");
    lane.className = "jp-lane";
    const degEl = document.createElement("span");
    degEl.className = "jp-deg";
    fillDegreeLabel(degEl, info);
    const barEl = document.createElement("div");
    barEl.className = "jp-bar";
    barEl.style.height = `${barHeightForMidi(midi, steps)}px`;
    lane.append(degEl, barEl);

    // Tactile vertical drag with scale snapping + instant piano chime
    const applyPointerPitch = (clientY) => {
      const rect = lane.getBoundingClientRect();
      const rel = (rect.bottom - clientY) / Math.max(1, rect.height);
      let nextMidi;
      if (rel < 0.11) {
        nextMidi = 0;
      } else {
        const norm = Math.max(0, Math.min(1, (rel - 0.11) / 0.81));
        const stepIdx = Math.round(norm * (steps.length - 1));
        nextMidi = steps[stepIdx].midi;
      }
      if (nextMidi !== editor.lead[i]) {
        const wasRest = !editor.lead[i] || editor.lead[i] <= 0;
        const nowRest = !nextMidi || nextMidi <= 0;
        editor.lead[i] = nextMidi;
        updateBarVisual(col, i, steps);
        if (wasRest !== nowRest) syncLyricLabels();
        if (nextMidi > 0) {
          playChime(nextMidi);
          reactLeadMascot(nextMidi, steps);
        }
        return true;
      }
      return false;
    };

    let dragging = false;
    let changed = false;
    lane.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      dragging = true;
      changed = false;
      col.classList.add("dragging");
      try { lane.setPointerCapture(e.pointerId); } catch {}
      if (applyPointerPitch(e.clientY)) changed = true;
      else if (editor.lead[i] > 0) {
        playChime(editor.lead[i]);
        reactLeadMascot(editor.lead[i], steps);
      }
    });
    lane.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      if (applyPointerPitch(e.clientY)) changed = true;
    });
    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      col.classList.remove("dragging");
      try { lane.releasePointerCapture(e.pointerId); } catch {}
      if (changed) {
        editor.edited = true;
        updateDerivedHarmony();
        syncJianpuTextFromState();
        scheduleAutoSing();
      }
    };
    lane.addEventListener("pointerup", endDrag);
    lane.addEventListener("pointercancel", endDrag);

    const lyrEl = document.createElement("span");
    lyrEl.className = "jp-lyr";
    lyrEl.textContent = info.rest ? "·" : (syllables[sylIdx++] ?? "·");

    const durBtn = document.createElement("button");
    durBtn.type = "button";
    durBtn.className = "jp-dur";
    durBtn.textContent = formatBeatBadge(dur);
    durBtn.title = lang === "zh" ? "点击切换时值" : "Tap to cycle duration";
    durBtn.onclick = () => {
      const q = Math.round((editor.beats[i] ?? 1.0) * 4) / 4;
      const curIdx = DURATION_CYCLE.findIndex((v) => Math.abs(v - q) < 0.01);
      const nextDur = DURATION_CYCLE[(curIdx + 1) % DURATION_CYCLE.length];
      editor.beats[i] = nextDur;
      editor.edited = true;
      updateDerivedHarmony();
      renderJianpuTrack();
      syncJianpuTextFromState();
      if (editor.lead[i] > 0) {
        playChime(editor.lead[i]);
        reactLeadMascot(editor.lead[i], getScaleSteps(editor.tonic));
      }
      scheduleAutoSing();
    };

    col.append(lane, lyrEl, durBtn);
    frag.append(col);
  }
  jianpuTrack.replaceChildren(frag);
}

function loadSongIntoEditor(song) {
  const key = song.key ?? "C";
  editor = {
    key,
    tonic: KEY_TONICS[key] ?? 60,
    lead: [...song.lead],
    harmony: [...song.harmony],
    beats: [...song.beats],
    chords: song.chords,
    edited: false,
  };
  jianpuKey.value = key;
  renderJianpuTrack();
  syncJianpuTextFromState();
}

function applyJianpuText(triggerSynthesis = false) {
  const parsed = parseJianpu(jianpuInput.value, editor.tonic);
  if (!parsed.valid) {
    jianpuInput.classList.add("invalid");
    return false;
  }
  jianpuInput.classList.remove("invalid");
  editor.lead = parsed.midi;
  editor.beats = parsed.beats;
  editor.edited = true;
  updateDerivedHarmony();
  renderJianpuTrack();
  jianpuReset.disabled = false;
  if (triggerSynthesis) {
    syncJianpuTextFromState();
    scheduleAutoSing(true);
  }
  return true;
}

jianpuInput.addEventListener("input", () => {
  applyJianpuText(false);
});
jianpuInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    applyJianpuText(true);
  }
});
jianpuApply.addEventListener("click", () => {
  applyJianpuText(true);
});

jianpuKey.addEventListener("change", () => {
  const newKey = jianpuKey.value;
  const newTonic = KEY_TONICS[newKey] ?? 60;
  const currentText = serializeJianpu(editor.lead, editor.beats, editor.tonic, currentSong.beatsPerBar ?? 4);
  editor.key = newKey;
  editor.tonic = newTonic;
  const reparsed = parseJianpu(currentText, newTonic);
  if (reparsed.valid) {
    editor.lead = reparsed.midi;
    editor.beats = reparsed.beats;
  }
  editor.edited = true;
  updateDerivedHarmony();
  renderJianpuTrack();
  syncJianpuTextFromState();
  const firstNote = editor.lead.find((m) => m > 0);
  if (firstNote) playChime(firstNote);
  scheduleAutoSing();
});

jianpuReset.addEventListener("click", () => {
  if (autoSingTimer) { clearTimeout(autoSingTimer); autoSingTimer = null; }
  singLyrics.value = currentSong.lyrics;
  loadSongIntoEditor(currentSong);
  scheduleAutoSing();
});

singLyrics.addEventListener("input", () => {
  if (selectedSingKind() !== "rap") syncLyricLabels();
});

function selectSong(song) {
  if (autoSingTimer) { clearTimeout(autoSingTimer); autoSingTimer = null; }
  currentSong = song;
  singLyrics.value = song.lyrics;
  singBpm.value = String(song.bpm);
  singBpmValue.textContent = words.bpm(song.bpm);
  const kindInput = singForm.querySelector(`input[name="sing-kind"][value="${song.defaultForm}"]`);
  if (kindInput) kindInput.checked = true;
  const voiceInput = singForm.querySelector(`input[name="sing-voice"][value="${song.defaultVoice}"]`);
  if (voiceInput) voiceInput.checked = true;
  for (const btn of singPresets.querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.song === song.id);
  }
  loadSongIntoEditor(song);
  syncSingControls();
  renderIdleBars();
}

function buildPresets() {
  singPresets.replaceChildren(...SONGS.map((song) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.song = song.id;
    const title = document.createElement("span");
    title.textContent = song.title[lang];
    const sub = document.createElement("small");
    sub.textContent = song.subtitle[lang];
    btn.append(title, sub);
    btn.onclick = () => {
      if (singRun) finishSing();
      selectSong(song);
    };
    return btn;
  }));
  selectSong(currentSong);
}

function heardSing(data) {
  if (data.type === "fetch") {
    singNote.textContent = words.fetching(Math.floor(data.done * 100));
  } else if (data.type === "sing-progress") {
    singNote.textContent = words.singStep(data.step, data.total, words.voices[data.voice] ?? data.voice);
  } else if (data.type === "sing-audio") {
    const { audio, visemes, took } = data;
    singRun.visemes = visemes ?? [];
    const seconds = audio.length / sampleRate;
    const rtf = Math.max(1, Math.round((seconds * 1000) / Math.max(took, 1)));
    singNote.textContent = words.singTook(seconds.toFixed(1), Math.round(took), rtf);
    if (singSave.href) URL.revokeObjectURL(singSave.href);
    singSave.href = URL.createObjectURL(wav([audio], sampleRate));
    singSave.download = `mili-${currentSong.id}-${selectedSingKind()}.wav`;
    singSave.hidden = false;

    if (singRun.kind === "rap") {
      const barsCount = 56;
      const chunkSize = Math.max(1, Math.floor(audio.length / barsCount));
      const loud = loudness(audio, chunkSize).slice(0, barsCount);
      singBars.replaceChildren();
      singRun.bars = loud.map((v) => {
        const s = document.createElement("s");
        s.style.height = `${Math.round(8 + v * 46)}px`;
        singBars.append(s);
        return s;
      });
    } else {
      const secPerBeat = 60 / singRun.bpm;
      let cursor = (SING_LEAD_FRAMES * hop) / sampleRate;
      singRun.noteRanges = singRun.beats.map((b) => {
        const start = cursor;
        cursor += (b || 0.5) * secPerBeat;
        return [start, cursor];
      });
      singRun.cols = Array.from(jianpuTrack.querySelectorAll(".jp-col"));
    }

    const buffer = context.createBuffer(1, audio.length, sampleRate);
    buffer.copyToChannel(audio, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    singRun.start = context.currentTime + 0.04;
    singRun.seconds = buffer.duration;
    singRun.source = source;
    source.start(singRun.start);
    requestAnimationFrame(drawSing);
  }
}

function drawSing() {
  if (!singRun || singRun.start === undefined) return;
  const now = context.currentTime - (context.outputLatency || 0);
  const elapsed = now - singRun.start;
  if (singRun.kind === "rap") {
    const progress = elapsed / Math.max(singRun.seconds, 0.01);
    const bars = singRun.bars ?? [];
    const idx = Math.floor(progress * bars.length);
    for (let i = 0; i < bars.length; i++) {
      bars[i].className = i < idx ? "said" : i === idx ? "now" : "";
    }
  } else {
    const cols = singRun.cols ?? [];
    const ranges = singRun.noteRanges ?? [];
    for (let i = 0; i < cols.length && i < ranges.length; i++) {
      const [s, e] = ranges[i];
      cols[i].classList.toggle("said", elapsed >= e);
      cols[i].classList.toggle("now", elapsed >= s && elapsed < e);
    }
  }
  const singingMode = singRun.kind !== "rap";
  for (const { voice, track } of singRun.visemes ?? []) {
    singMascotMap.get(voice)?.setFrame(sampleVisemeTrack(track, elapsed), { singing: singingMode, bpm: singRun.bpm });
  }
  if (now > singRun.start + singRun.seconds) return finishSing();
  requestAnimationFrame(drawSing);
}

function finishSing() {
  try { singRun?.source?.stop(); } catch {}
  for (const bar of singBars.querySelectorAll(".now")) bar.classList.remove("now");
  for (const col of jianpuTrack.querySelectorAll(".now, .said")) col.classList.remove("now", "said");
  for (const m of singMascotMap.values()) m.setIdle();
  worker.postMessage({ type: "stop" });
  singRun = null;
  if (ready) singLabel(words.sing);
}

async function startSingSynthesis(restart = false) {
  if (!ready) return;
  if (singRun) {
    finishSing();
    if (!restart) return;
  }
  if (run) finish();
  context ??= new AudioContext();
  const id = ++runs;
  const kind = selectedSingKind();
  const voice = selectedSingVoice();
  const bpm = Number(singBpm.value);
  const override = editor.edited && kind !== "rap"
    ? { lead: [...editor.lead], harmony: [...editor.harmony], beats: [...editor.beats], chords: editor.chords }
    : null;
  const plan = buildSingPlan(currentSong, kind, voice, singLyrics.value, bpm, override);
  singRun = { id, kind, bpm, beats: [...editor.beats], bars: [], cols: [], noteRanges: [] };
  singSave.hidden = true;
  singLabel(words.stop);
  syncSingControls();
  await context.resume();
  if (singRun?.id === id) worker.postMessage({ type: "sing", id, plan, withBacking: singBacking.checked });
}

singForm.onsubmit = async (event) => {
  event.preventDefault();
  if (autoSingTimer) { clearTimeout(autoSingTimer); autoSingTimer = null; }
  await startSingSynthesis(false);
};

for (const input of singForm.querySelectorAll('input[name="sing-kind"], input[name="sing-voice"]')) {
  input.onchange = syncSingControls;
}
singBpm.oninput = () => { singBpmValue.textContent = words.bpm(singBpm.value); };

function setMode(mode) {
  const isSing = mode === "sing";
  if (isSing && run) finish();
  if (!isSing && singRun) finishSing();
  speakPanel.hidden = isSing;
  singPanel.hidden = !isSing;
  modeSpeak.classList.toggle("active", !isSing);
  modeSing.classList.toggle("active", isSing);
  modeSpeak.setAttribute("aria-selected", String(!isSing));
  modeSing.setAttribute("aria-selected", String(isSing));
}

modeSpeak.onclick = () => setMode("speak");
modeSing.onclick = () => setMode("sing");
buildPresets();

// The choice of a language holds for the next visit.
const other = document.querySelector("[data-language]");
other.addEventListener("click", () => { try { localStorage.language = other.dataset.language; } catch { /* no storage in some private windows */ } });
