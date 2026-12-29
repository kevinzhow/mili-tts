// Draws the README's pictures into assets/. Needs a Chromium binary: CHROMIUM=<path> node assets/source/draw.mjs [name ...]
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { architecture } from "./architecture.mjs";
import { bars } from "./charts.mjs";
import { banner, icon } from "./marks.mjs";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const OUT = join(HERE, "..");
const example = JSON.parse(readFileSync(join(HERE, "example.json"), "utf8"));

const { reading, listening, speed } = JSON.parse(readFileSync(join(HERE, "results.json"), "utf8"));

const VOICES = ["suqing", "luchuan", "linxi"];

const pictures = {
  banner: () => banner(example),
  icon,
  architecture: () => architecture(example),
  "benchmarks-accuracy": () => bars({
    title: "Polyphones misread", subtitle: "Characters with several readings, such as 行 xíng / háng. Lower is better.",
    groups: [
      { label: "Commonest reading", note: "one per character", values: [100 - reading.single_character] },
      { label: "zh_frontend", note: "words and rules", values: [100 - reading.rules] },
      { label: "with mili-yomi-zh", note: "1.88 MiB model", values: [100 - reading.mili_yomi_zh] },
    ],
    show: (v) => `${v.toFixed(1)}%`, top: 22, foot: `CPP test set, ${reading.sentences.toLocaleString("en")} sentences, none of them in training`,
  }),
  "benchmarks-quality": () => bars({
    title: "Characters misheard", subtitle: "A speech recognizer listens to the synthesized audio. Lower is better.",
    series: ["Suqing, female", "Luchuan, male", "Linxi, female"],
    groups: [
      { label: "Everyday sentences", note: `test-zh, ${listening.test_zh.utterances.toLocaleString("en")}`, values: VOICES.map((v) => listening.test_zh[v].q8_0) },
      { label: "Repeats, twisters", note: `hardcase, ${listening.hardcase.utterances}`, values: VOICES.map((v) => listening.hardcase[v].q8_0) },
    ],
    show: (v) => `${v.toFixed(2)}%`, top: 7.4, foot: "Seed-TTS-eval Mandarin, character error rate of FunASR paraformer-zh, Q8_0 files",
  }),
  "benchmarks-speed": () => bars({
    title: "Times faster than real time", subtitle: "Reading and speech together, on one CPU thread. Higher is better.",
    groups: [
      { label: "Browser", note: "relaxed SIMD", values: [speed.browser_relaxed_simd] },
      { label: "Browser", note: "SIMD", values: [speed.browser_simd] },
      { label: "Native", note: "x86-64", values: [speed.native] },
    ],
    show: (v) => `${Math.round(v)}×`, top: 36, foot: `${speed.sentences} sentences of test-zh, Q8_0 files, Chromium 161 on a Ryzen 7 8845HS, median of 3 runs`,
  }),
};
const chosen = process.argv.slice(2);
const dir = mkdtempSync(join(tmpdir(), "mili-draw-"));
for (const [name, draw] of Object.entries(pictures)) {
  if (chosen.length && !chosen.includes(name)) continue;
  const { width, height, svg, clear } = draw();
  const page = join(dir, `${name}.html`);
  writeFileSync(page, `<!doctype html><meta charset="utf-8"><style>
    @font-face { font-family: Nunito; src: url("file://${HERE}fonts/Nunito.ttf"); font-weight: 200 1000 }
    body { margin: 0 } svg { display: block }
    text { font-family: Nunito, "Noto Sans CJK SC", sans-serif }
  </style><svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${svg}</svg>`);
  execFileSync(process.env.CHROMIUM ?? "chromium", ["--headless", "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=1",
    "--allow-file-access-from-files", ...(clear ? ["--default-background-color=00000000"] : []), `--window-size=${width},${height}`,
    "--virtual-time-budget=2000", `--screenshot=${join(OUT, `${name}.png`)}`, `file://${page}`], { stdio: "ignore" });
  console.log(`assets/${name}.png ${width}x${height}`);
}
rmSync(dir, { recursive: true });
