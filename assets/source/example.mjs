// Says the pictures' sentence with the built demo's model and writes example.json. Run web/build.mjs first.
import { readFileSync, writeFileSync } from "node:fs";
import { marked } from "../../web/site/reading.js";

const DIST = new URL("../../web/dist/", import.meta.url);
const files = JSON.parse(readFileSync(new URL("files.json", DIST), "utf8"));
const read = ({ name }) => readFileSync(new URL(name, DIST));
const module = await import(new URL(files.relaxed.glue, DIST));
await module.default({ module_or_path: read(files.relaxed.wasm) });
const mili = new module.Mili();
mili.load_yomi(read(files.yomi));
const voice = read(files.voice);
new Uint8Array(module.wasm_memory().buffer, module.reserve(voice.length), voice.length).set(voice);
mili.load_voice();

const text = "一行人去中国银行。";
const notes = { 0: "sandhi", 1: "polyphone", 7: "polyphone" };
const [{ symbols, tones, pinyin }] = JSON.parse(mili.read(text));
const speech = mili.speak(symbols, Uint8Array.from(tones), 0, 1, 0, 0);
writeFileSync(new URL("example.json", import.meta.url), JSON.stringify({
  text, rate: mili.sample_rate(), hop: mili.hop(), symbols, tones,
  reading: pinyin.map((p, i) => ({ char: text[i], pinyin: marked(p), note: notes[i] })),
  durations: [...speech.durations()], f0: [...speech.f0()].map((v) => Math.round(v * 10) / 10), audio: [...speech.audio()].map((v) => Math.round(v * 1e4) / 1e4),
}) + "\n");
console.log(pinyin.join(" "));
