import { cells, loudness, rest, rested, wav } from "./reading.js";
import { SONGS, buildSingPlan } from "./sing.js";

const $ = (id) => document.getElementById(id);
const form = $("speak"), field = $("text"), button = $("go"), rice = $("rice"), note = $("note"), save = $("save");
const speakPanel = $("speak-panel"), singPanel = $("sing-panel");
const modeSpeak = $("mode-speak"), modeSing = $("mode-sing");
const singForm = $("sing-form"), singLyrics = $("sing-lyrics"), singGo = $("sing-go");
const singNote = $("sing-note"), singSave = $("sing-save"), singBars = $("sing-bars");
const singBpm = $("sing-bpm"), singBpmValue = $("sing-bpm-value"), singBacking = $("sing-backing");
const singVoices = $("sing-voices"), singDuoBadge = $("sing-duo-badge");
const singSongTitle = $("sing-song-title"), singPartLabel = $("sing-part-label"), singPresets = $("sing-presets");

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
  for (const sentence of run.sentences) {
    if (sentence.start === undefined) break;
    const at = Math.floor(((now - sentence.start) * sampleRate) / hop / FRAMES_A_GRAIN);
    for (; (sentence.said ??= 0) <= at && sentence.said < sentence.grains.length; sentence.said++) sentence.grains[sentence.said].className = "said";
    for (const part of sentence.parts) part.box.classList.toggle("now", at >= part.from && at < part.to && now < sentence.start + sentence.seconds);
  }
  if (run.complete && now > run.end) return finish();
  requestAnimationFrame(draw);
}

function finish() {
  for (const source of run?.sources ?? []) { try { source.stop(); } catch {} }
  for (const box of rice.querySelectorAll(".now")) box.classList.remove("now");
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
// Sing mode (suqing and linxi only)
// ---------------------------------------------------------------------------
function selectedSingKind() {
  return singForm.querySelector('input[name="sing-kind"]:checked')?.value ?? "duet";
}

function selectedSingVoice() {
  return singForm.querySelector('input[name="sing-voice"]:checked')?.value ?? "linxi";
}

function syncSingControls() {
  const kind = selectedSingKind();
  const isPair = kind === "duet" || kind === "canon";
  singVoices.hidden = isPair;
  singDuoBadge.hidden = !isPair;
  if (isPair) singDuoBadge.textContent = words.duoBadge[kind];
  singSongTitle.textContent = currentSong.title[lang];
  const vName = words.voices[selectedSingVoice()] ?? selectedSingVoice();
  singPartLabel.textContent = isPair
    ? `${words.voices.suqing} + ${words.voices.linxi} · ${words.forms[kind]}`
    : `${vName} · ${words.forms[kind]}`;
}

function renderIdleBars(count = 48) {
  singBars.replaceChildren();
  for (let i = 0; i < count; i++) {
    const s = document.createElement("s");
    s.style.height = `${10 + Math.round(14 * (0.5 + 0.5 * Math.sin(i * 0.45)))}px`;
    singBars.append(s);
  }
}

function selectSong(song) {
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
    const { audio, took } = data;
    const seconds = audio.length / sampleRate;
    const rtf = Math.max(1, Math.round((seconds * 1000) / Math.max(took, 1)));
    singNote.textContent = words.singTook(seconds.toFixed(1), Math.round(took), rtf);
    if (singSave.href) URL.revokeObjectURL(singSave.href);
    singSave.href = URL.createObjectURL(wav([audio], sampleRate));
    singSave.download = `mili-${currentSong.id}-${selectedSingKind()}.wav`;
    singSave.hidden = false;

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
  const progress = (now - singRun.start) / Math.max(singRun.seconds, 0.01);
  const bars = singRun.bars ?? [];
  const idx = Math.floor(progress * bars.length);
  for (let i = 0; i < bars.length; i++) {
    bars[i].className = i < idx ? "said" : i === idx ? "now" : "";
  }
  if (now > singRun.start + singRun.seconds) return finishSing();
  requestAnimationFrame(drawSing);
}

function finishSing() {
  try { singRun?.source?.stop(); } catch {}
  for (const bar of singBars.querySelectorAll(".now")) bar.classList.remove("now");
  worker.postMessage({ type: "stop" });
  singRun = null;
  if (ready) singLabel(words.sing);
}

singForm.onsubmit = async (event) => {
  event.preventDefault();
  if (!ready) return;
  if (singRun) return finishSing();
  if (run) finish();
  context ??= new AudioContext();
  const id = ++runs;
  const kind = selectedSingKind();
  const voice = selectedSingVoice();
  const bpm = Number(singBpm.value);
  const plan = buildSingPlan(currentSong, kind, voice, singLyrics.value, bpm);
  singRun = { id, bars: [] };
  singSave.hidden = true;
  singLabel(words.stop);
  syncSingControls();
  await context.resume();
  if (singRun?.id === id) worker.postMessage({ type: "sing", id, plan, withBacking: singBacking.checked });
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
