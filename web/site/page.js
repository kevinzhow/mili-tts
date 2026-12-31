import { cells, loudness, rest, rested, wav } from "./reading.js";

const $ = (id) => document.getElementById(id);
const form = $("speak"), field = $("text"), button = $("go"), rice = $("rice"), note = $("note"), save = $("save");
const FRAMES_A_GRAIN = 3;
const WORDS = {
  zh: {
    voices: { suqing: "苏晴", linxi: "林溪", luchuan: "陆川" }, // display name of each .film.gguf adapter
    download: (percent) => `下载模型 ${percent}%`, prepare: "正在准备", speak: "读出来", stop: "停止", failed: "加载失败", unable: "无法运行",
    ready: "模型准备好了，合成全在这台设备上完成。切换声音仅需 126 KiB。",
    unread: (why) => `没读出来：${why}`,
    unloaded: (why) => `模型没有加载成功：${why}。刷新页面再试一次。`,
    old: "这个浏览器运行不了演示，换新版的 Chrome、Edge、Firefox 或 Safari 试试。",
    fetching: (percent) => `正在加载声音适配器，${percent}%`,
    nothing: "这段文字里没有可以读的内容，请输入中文、英文或中英混读文字。",
    took: (seconds, ms, times) => `${seconds} 秒的声音，合成用了 ${ms} 毫秒，是实时的 ${times} 倍。`,
    speed: (v) => `${v} 倍`, pitch: (v) => (v ? `${v} 半音` : "原声"),
  },
  en: {
    voices: { suqing: "Su Qing", linxi: "Lin Xi", luchuan: "Lu Chuan" },
    download: (percent) => `Downloading ${percent}%`, prepare: "Getting ready", speak: "Read aloud", stop: "Stop", failed: "Not loaded", unable: "Cannot run",
    ready: "Ready. All synthesis runs on this device, and voice switching loads only 126 KiB.",
    unread: (why) => `This could not be read: ${why}`,
    unloaded: (why) => `The models did not load: ${why}. Reload the page to try again.`,
    old: "This browser cannot run the demo. Try a recent Chrome, Edge, Firefox or Safari.",
    fetching: (percent) => `Loading voice adapter, ${percent}%`,
    nothing: "There is nothing to read in this text. Type Chinese, English, or both.",
    took: (seconds, ms, times) => `${seconds} seconds of speech, made in ${ms} ms: ${times} times faster than real time.`,
    speed: (v) => `${v}×`, pitch: (v) => (v ? `${v} st` : "Normal"),
  },
};
const words = WORDS[document.documentElement.lang === "en" ? "en" : "zh"];

const worker = new Worker("worker.js", { type: "module" });
let sampleRate = 24000, hop = 256, ready = false;
let context = null, run = null, runs = 0;

const label = (text, disabled = false) => { button.textContent = text; button.disabled = disabled; };

worker.onmessage = ({ data }) => {
  if (data.type === "progress") label(data.done < 1 ? words.download(Math.floor(data.done * 100)) : words.prepare, true);
  else if (data.type === "ready") {
    ({ sampleRate, hop } = data);
    ready = true;
    offer(data.voices);
    label(words.speak);
    note.textContent = words.ready;
  } else if (data.type === "error") {
    if (data.id && data.id !== run?.id) return;
    if (run) run.fetching = false;
    note.textContent = data.id ? words.unread(data.message) : words.unloaded(data.message);
    if (ready) finish(); else label(words.failed, true);
  } else if (data.id === run?.id) heard(data);
};
worker.onerror = () => { note.textContent = words.old; label(words.unable, true); };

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

/** A choice of voice, where the demo offers more than one adapter. */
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

/** Puts a sentence's tokens on the page; the grains come with the audio. */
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

/** Marks what has been said. */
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
  for (const source of run?.sources ?? []) source.stop();
  for (const box of rice.querySelectorAll(".now")) box.classList.remove("now");
  if (run?.fetching) note.textContent = words.ready; // stopped while the voice adapter was still coming
  worker.postMessage({ type: "stop" });
  run = null;
  label(words.speak);
}

form.onsubmit = async (event) => {
  event.preventDefault();
  if (!ready) return;
  if (run) return finish();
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

// The choice of a language holds for the next visit.
const other = document.querySelector("[data-language]");
other.addEventListener("click", () => { try { localStorage.language = other.dataset.language; } catch { /* no storage in some private windows */ } });
