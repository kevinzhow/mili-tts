// Builds the demo page into web/dist: the wasm with and without relaxed SIMD, the model files and the site.
// The page offers every voice of every file, in this order. It loads the first file at once and another when its voice is chosen.
//
//   node web/build.mjs <yomi.gguf> <voice.gguf>...
//
// Needs Rust with the wasm32-unknown-unknown target and the wasm-bindgen command of the version Cargo.toml pins.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const [yomi, ...models] = process.argv.slice(2);
if (!models.length) throw new Error("usage: node web/build.mjs <yomi.gguf> <voice.gguf>...");
const ROOT = fileURLToPath(new URL("..", import.meta.url)).replace(/\/$/, "");
const WASM = join(ROOT, "web/wasm"), DIST = join(ROOT, "web/dist"), WORK = join(WASM, "target");
const CARGO = process.env.CARGO_HOME ?? join(homedir(), ".cargo");

rmSync(DIST, { recursive: true, force: true });
cpSync(join(ROOT, "web/site"), DIST, { recursive: true });
for (const picture of ["icon.png", "banner.png", "architecture.png"]) cpSync(join(ROOT, "assets", picture), join(DIST, picture));
cpSync(join(ROOT, "assets/source/fonts/OFL.txt"), join(DIST, "nunito-OFL.txt"));
mkdirSync(join(DIST, "bin"));

/** Copies a file under a name that changes with its contents, so that a cached one is always the right one. */
function add(path, name, extension) {
  const bytes = readFileSync(path);
  const file = `bin/${name}-${createHash("sha256").update(bytes).digest("hex").slice(0, 10)}.${extension}`;
  writeFileSync(join(DIST, file), bytes);
  return { name: file, size: statSync(path).size };
}

/** The names in the header of a voice file: a key, "array", "string", how many, and each with its length before it. */
function voicesIn(path) {
  const bytes = readFileSync(path), key = "chibi-tts.voices", at = bytes.indexOf(key) + key.length;
  if (at < key.length || bytes.readUInt32LE(at) !== 9 || bytes.readUInt32LE(at + 4) !== 8) throw new Error(`${path} names no voices`);
  const names = [];
  for (let i = Number(bytes.readBigUInt64LE(at + 8)), from = at + 16; i > 0; i--) {
    const end = from + 8 + Number(bytes.readBigUInt64LE(from));
    names.push(bytes.toString("utf8", from + 8, end));
    from = end;
  }
  return names;
}

const files = {
  yomi: add(yomi, "yomi", "gguf"),
  voices: models.flatMap((path) => {
    const names = voicesIn(path), file = add(path, names.join("-"), "gguf");
    return names.map((voice, who) => ({ voice, who, file }));
  }),
};
const twice = files.voices.find(({ voice }, i) => files.voices.findIndex((v) => v.voice === voice) < i);
if (twice) throw new Error(`two files hold the voice ${twice.voice}`);
for (const [build, features] of Object.entries({ simd: "+simd128", relaxed: "+simd128,+relaxed-simd" })) {
  const target = join(WORK, build), out = join(WORK, `${build}-bindgen`);
  execFileSync("cargo", ["build", "--locked", "--release", "--target", "wasm32-unknown-unknown", "--target-dir", target], {
    cwd: WASM, stdio: "inherit",
    // Panic messages name source files; without this they would name the builder's home folder.
    env: { ...process.env, RUSTFLAGS: `-C target-feature=${features} --remap-path-prefix=${CARGO}=/cargo --remap-path-prefix=${ROOT}=/mili-tts` },
  });
  execFileSync("wasm-bindgen", ["--target", "web", "--no-typescript", "--remove-name-section", "--remove-producers-section", "--out-dir", out,
    join(target, "wasm32-unknown-unknown/release/mili_web.wasm")], { stdio: "inherit" });
  files[build] = { wasm: add(join(out, "mili_web_bg.wasm"), build, "wasm"), glue: add(join(out, "mili_web.js"), build, "js").name };
}

// A browser keeps the site's own files for ten minutes. With their contents in the address, a new page never meets an old script.
const own = readdirSync(join(ROOT, "web/site")).filter((name) => /\.(js|css|html)$/.test(name)).sort();
const version = createHash("sha256").update(own.map((name) => readFileSync(join(DIST, name), "utf8")).join("\0")).digest("hex").slice(0, 10);
for (const name of own) {
  const path = join(DIST, name);
  writeFileSync(path, readFileSync(path, "utf8").replace(/(["'])((?:\.\/)?(?:page|reading|worker)\.js|style\.css)\1/g, `$1$2?${version}$1`));
}
writeFileSync(join(DIST, "files.json"), JSON.stringify(files, null, 1));
console.log(files);
