// Builds the demo page into web/dist: the wasm with and without relaxed SIMD, the shared trunk,
// the 126 KiB .film.gguf voice adapters, mili-yomi-zh, and the static site.
//
//   node web/build.mjs <yomi.gguf> --trunk <trunk.gguf> <adapter.film.gguf>...
//
// Needs Rust with the wasm32-unknown-unknown target and the wasm-bindgen command of the version Cargo.toml pins.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const usage = "usage: node web/build.mjs <yomi.gguf> --trunk <trunk.gguf> <adapter.film.gguf>...";
const args = process.argv.slice(2);
const yomi = args[0];
const trunkFlag = args.indexOf("--trunk");
if (!yomi || trunkFlag !== 1 || args.length < 4) throw new Error(usage);
const trunkPath = args[2];
const adapterPaths = args.slice(3);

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

/** Reads a GGUF v3 string metadata value (type 8) for `key` from `bytes`. */
function ggufString(bytes, key, path) {
  const at = bytes.indexOf(key) + key.length;
  if (at < key.length || bytes.readUInt32LE(at) !== 8) throw new Error(`${path} is missing string key ${key}`);
  const len = Number(bytes.readBigUInt64LE(at + 4));
  const value = bytes.toString("utf8", at + 12, at + 12 + len).trim();
  if (!value) throw new Error(`${path} has empty ${key}`);
  return value;
}

function validateTrunk(path) {
  const bytes = readFileSync(path);
  const arch = ggufString(bytes, "general.architecture", path);
  if (arch !== "chibi-tts") throw new Error(`${path} has general.architecture=${arch}, expected chibi-tts`);
}

function adapterVoiceName(path) {
  const bytes = readFileSync(path);
  const arch = ggufString(bytes, "general.architecture", path);
  if (arch !== "mili_tts_film_v1") throw new Error(`${path} has general.architecture=${arch}, expected mili_tts_film_v1`);
  return ggufString(bytes, "film.voice_name", path);
}

function readTomlVersion(path, section) {
  const text = readFileSync(path, "utf8");
  const match = text.match(new RegExp(`\\[${section}\\][\\s\\S]*?^version\\s*=\\s*"([^"]+)"`, "m"));
  if (!match) throw new Error(`${path} is missing [${section}] version`);
  return match[1].trim();
}

function readAppVersion() {
  const pyVersion = readTomlVersion(join(ROOT, "pyproject.toml"), "project");
  const cargoVersion = readTomlVersion(join(WASM, "Cargo.toml"), "package");
  if (pyVersion !== cargoVersion) {
    throw new Error(`version mismatch: pyproject.toml has ${pyVersion}, web/wasm/Cargo.toml has ${cargoVersion}`);
  }
  return pyVersion;
}

const appVersion = readAppVersion();
validateTrunk(trunkPath);

const files = {
  version: appVersion,
  yomi: add(yomi, "yomi", "gguf"),
  trunk: add(trunkPath, "trunk", "gguf"),
  voices: adapterPaths.map((path) => {
    const voice = adapterVoiceName(path);
    const file = add(path, voice, "film.gguf");
    return { voice, file };
  }),
};

const twice = files.voices.find(({ voice }, i) => files.voices.findIndex((v) => v.voice === voice) < i);
if (twice) throw new Error(`two adapter files hold the voice ${twice.voice}`);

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
for (const name of own) {
  if (!name.endsWith(".html")) continue;
  const path = join(DIST, name);
  writeFileSync(path, readFileSync(path, "utf8").replaceAll("__APP_VERSION__", appVersion));
}
const assetHash = createHash("sha256").update(own.map((name) => readFileSync(join(DIST, name), "utf8")).join("\0")).digest("hex").slice(0, 10);
for (const name of own) {
  const path = join(DIST, name);
  writeFileSync(path, readFileSync(path, "utf8").replace(/(["'])((?:\.\/)?(?:page|reading|sing|jianpu|mascot|worker)\.js|style\.css)\1/g, `$1$2?${assetHash}$1`));
}
writeFileSync(join(DIST, "files.json"), JSON.stringify(files, null, 1));
console.log(files);
