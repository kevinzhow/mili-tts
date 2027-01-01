<p align="center"><img src="assets/banner.png" alt="mili-tts" width="768"></p>

<p align="center">A small Mandarin Chinese speech synthesizer: text in, 24 kHz speech out, on the device or in the browser.</p>

<p align="center">
  <a href="https://kevinzhow.github.io/mili-tts/">Demo</a> · <a href="https://huggingface.co/kevinzhow/mili-tts">Weights</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training-and-gguf-export">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code license: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 4.5M" src="assets/badges/parameters.svg">
  <a href="https://huggingface.co/kevinzhow/mili-tts"><img alt="Weights: 5.1 MB a voice" src="assets/badges/weights.svg"></a>
  <a href="https://kevinzhow.github.io/mili-tts/"><img alt="Runs in the browser: demo" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11 or later" src="assets/badges/python.svg">
</p>

The weights are at [kevinzhow/mili-tts](https://huggingface.co/kevinzhow/mili-tts) on Hugging Face: three voices, each a model file of its own of `5.1 MB` (`Q8_0`), `suqing` and `linxi` (female) and `luchuan` (male), and `mili-yomi-zh`, the model that picks the readings of polyphones and the pauses (`2.0 MB` in `Q4_1`). The 165-speaker base checkpoint for training your own voice is there too. Code, models and voices are Apache-2.0, for commercial use as well.

中文简介：`mili-tts` 是一个面向端侧的轻量级中文语音合成系统。它包括零外部依赖的纯 Rust 中文前端 `zh_frontend`、可选的 `2.0 MB` 多音字与停顿模型 `mili-yomi-zh`，以及三个声音：苏晴、林溪（女声）和陆川（男声），每个声音是一个 `5.1 MB`（`Q8_0`）的模型文件。在浏览器里单线程合成约为实时的 `30` 倍（Ryzen 7 8845HS，支持 relaxed SIMD 的浏览器）。代码、模型和声音都以 Apache-2.0 许可开放，可以商用。


> **`v0.3.7` (2027-01-01) — Register-Adaptive Acoustic F0 & Glottal-Sync Breath Modulation for Singing**: Improves zero-retrain Singing Mode with clamped melody log-F0 acoustic conditioning (`[-0.35, +0.55]` around `200 Hz`) and RMS-preserved glottal-phase-synchronized breath noise modulation (`glottal_noise_mod = 0.65`) — techniques inspired by [di404/lvdou-tts](https://github.com/di404/lvdou-tts) (MIT) — on top of `v0.3.6` speak-then-stretch legato singing, with an auto-synced web demo version badge and 100% bit-exact Speak and Rap modes (zero weight changes).
>
> **`v0.3.4` (2027-01-01) — Zero-Retrain Web Singing, Crisp Rap, Draggable Jianpu Editor & Animated Mascot Lip-Sync**: Adds browser-side Singing Mode (Solo, 2-Voice Duet, Canon, and Beat-Locked Rap) on top of the unchanged `v0.3.0` frozen trunk and `126 KiB` FiLM adapters (`suqing`, `linxi`) with zero new model weights, a real-time draggable "傻瓜简谱" (Foolproof Jianpu) melody editor with scale snapping, piano preview, bidirectional Jianpu text sync, and automatic diatonic harmony, plus an animated official `mili-tts` rice-grain mascot with real-time 6-viseme acoustic lip-sync across Speak, Sing, and independent 2-voice Duet/Canon modes. Speak mode remains 100% bit-exact with `v0.3.3`. Try it live at [kevinzhow.github.io/mili-tts](https://kevinzhow.github.io/mili-tts/).
>
> **`v0.3.3` (2027-01-01) — Runtime User Pronunciation Dictionaries, Bilingual FiLM Training Recipe & Pronunciation Fixes**: Adds runtime user pronunciation dictionaries with zero rebuild required across `zh_frontend` (`add_pronunciation`, `add_pronunciation_literal`, `load_user_dict`, `--user-dict`), `en_frontend` (`add_override`, `load_user_dict`, `--user-dict`), and WebAssembly `Mili` (`set_user_dict_zh`, `set_user_dict_en`, `clear_user_dicts`), plus a customization guide in this README. Publishes the sanitized `zh-en-l1-1` frozen trunk PyTorch checkpoint (`mili-tts-zh-en/trunk/`) on Hugging Face alongside `mili-tts-zh train-film` and `.pt` support in `export-film-gguf` (#31). Fixes `长按` (`chang2 an4`, #19), default `落下` (`luo4 xia4` with `la4` idiom guards, #14), and `codex` / `codices` stress (`K OW1 D EH2 K S`, #15).
>
> **`v0.3.2` (2027-01-01) — `zh_frontend` Prosodic Word-Boundary, Grammatical Neutral-Tone & OOV Locative Fix**: Frontend-only update (zero model weight changes, drop-in compatible with all `v0.3.1` GGUF weights at [`kevinzhow/mili-tts@v0.3.1`](https://huggingface.co/kevinzhow/mili-tts/tree/v0.3.1)). Constrains neural `#1` prosodic breaks to real word boundaries (suppressing intra-word splits while preserving inter-word breaks except before enclitics/particles), adds a Pass 0 grammatical neutral-tone rule for post-numeral/demonstrative classifier `个` and post-nominal locatives `里`/`上` (preserving lexical tone for `一` sandhi), and splits leading locatives `里`/`上` off HMM OOV tokens after nouns (e.g., `客厅 + 里荡开 -> 客厅 + 里 + 荡开`).
>
> **`v0.3.1` (2026-12-31) — Fixed `luchuan` `126 KiB` `.film.gguf` + `en_frontend` `"live"` Fix + `zh_frontend` Calibrated `merge_neural` Gating**: Drop-in `luchuan` adapter update for the unchanged `v0.3.0` frozen bilingual trunk (`suqing`, `linxi`, and trunk unchanged; `5.45 MB` total for all three voices) fixing vowel-onset lone-pulse pops (`11.63 -> 0.81/min` on 119 unseen ZH, `14.13 -> 0.69/min` on 120 ZH/EN/CS, `0/30` on `eval30`, exact `-18.80 LUFS`, `0` limiter hits, EN `s02` question rise `+2.7 -> +11.4 Hz`), plus `zh_frontend` calibrated `merge_neural` gating with rule-probability & provenance tiers (`58 -> 33` errors on 2,992 unseen modern-Chinese blind test) and `en_frontend` adverbial/object-complement `"live"` (`/laɪv/`) homograph disambiguation. See [`kevinzhow/mili-tts@v0.3.1`](https://huggingface.co/kevinzhow/mili-tts/tree/v0.3.1) (`mili-tts-zh-en/`).
>
> **`v0.3.0` (2026-12-31) — First public ZH-EN Bilingual (`zh-en-l1-1`) Frozen Trunk + `126 KiB` `.film.gguf` Release**: One shared `5.07 MB` (`4.83 MiB`) `Q8_0` frozen bilingual trunk plus three `126 KiB` Rust `.film.gguf` voice adapters (`suqing`, `linxi`, and male `luchuan` — `5.45 MB` total for all three voices, `0.043 ms` bit-exact in-memory hot-swap, `16.8–17.7×` real time on 1 CPU core), blind-tested colon/enumeration pause fix (`：`/`:` → `…`), calibrated per-language default speeds (`zh=0.98`, `en=0.92`, `cs=0.95`), and uniform `-18.8 LUFS` loudness alignment across all three voices. See [`kevinzhow/mili-tts@v0.3.0`](https://huggingface.co/kevinzhow/mili-tts/tree/v0.3.0) (`mili-tts-zh-en/`).

## Benchmarks

The CPP test set asks for the reading of one polyphone in each of 10,254 sentences. For the voices, a speech recognizer listened to the 2,420 Mandarin sentences of Seed-TTS-eval as synthesized, and its transcript was compared with the text. The speed is that of reading and speech together, on one thread of a Ryzen 7 8845HS.

<p align="center"><img src="assets/benchmarks-accuracy.png" alt="Polyphones misread: 19.8% with the commonest reading, 6.3% with zh_frontend, 1.5% with mili-yomi-zh" width="560"></p>

<table><tr>
<td><img src="assets/benchmarks-quality.png" alt="Character error rate of the speech of the three voices" width="420"></td>
<td><img src="assets/benchmarks-speed.png" alt="Times faster than real time in the browser and natively" width="420"></td>
</tr></table>

| `Q8_0` files | |
|---|---:|
| Size of one voice | `4.82 MiB` |
| Character error rate, everyday sentences (`test-zh`), `suqing` / `luchuan` / `linxi` | `1.53%` / `1.70%` / `1.49%` |
| Character error rate, repeats and tongue twisters (`hardcase`), `suqing` / `luchuan` / `linxi` | `6.22%` / `6.55%` / `6.58%` |
| Times faster than real time, browser with relaxed SIMD | `31.5×` |
| Times faster than real time, browser with SIMD | `29.6×` |
| Times faster than real time, native x86-64 | `26.5×` |

In the browser one voice, `mili-yomi-zh` and the frontend together take 72 MiB of WebAssembly memory. The full measurements are [further down](#measurements-in-detail).

## Architecture

<p align="center"><img src="assets/architecture.png" alt="From text to 24 kHz speech in mili-tts" width="900"></p>

`mili-tts` splits synthesis into three modular stages with zero train-inference skew.

1. **Pure-Rust Mandarin frontend (`zh_frontend`).** Runs Unicode NFKC, OpenCC Traditional-to-Simplified conversion, priority-ordered text normalization (dates, times, currency, percentages, units, phone numbers, and English tech acronyms), `jieba-rs` segmentation and POS tagging, delta-compressed phrase-pinyin lookup, ordered tone sandhi (`一`, `不`, AA neutral tone, and word-aware 3-3 sandhi), and curated lexical erhua. Both Python training (`zh-frontend --batch-jsonl`) and Rust runtime inference call the same crate.
2. **Optional neural polyphone and prosody frontend (`mili-yomi-zh` v3).** A `2.69M`-parameter 6-layer Transformer (`d=192`, `ff=512`, `heads=4`) trained on Apache-2.0 CPP, AISHELL-3 spoken polyphones, and zero-leakage Wikipedia distillation data. It disambiguates multi-reading Hanzi with a `0.80` confidence guard (`conf-guard(0.80)`) and predicts `#1` and `#2` prosodic breaks inside unmodified Rust `chibi-core` (`layout = 1`). Enable it in `zh_frontend` with `--features neural-yomi` (`MiliYomiZh` and `to_zh_l1_with_spans_and_neural`). Training, distillation, and GGUF export code live in `mili_tts.mili_tts_zh.yomi`.
3. **Acoustic model and source-filter vocoder (`mili_tts.mili_tts_zh`).** A `4.5M`-parameter network made of a 4-layer Transformer text encoder, a duration predictor (256 samples per frame at 24 kHz), a 2-layer prosody Transformer (pitch, voicing, and energy), a 5-layer acoustic Transformer, and a source-filter harmonic-plus-noise vocoder (`synth_fft = 512`, `noise_fft = 256`, `harmonic_limit = 0.47`). Exported GGUF files use layout-2 wire-format keys so they load unmodified in [simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime).

## Bundled voices and Hugging Face repository layout

The [kevinzhow/mili-tts](https://huggingface.co/kevinzhow/mili-tts) repository follows the layout of `simulacra-inc/chibi-tts`:

```text
kevinzhow/mili-tts/
├── mili-tts-zh-en/
│   ├── mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf      # 4.83 MiB, frozen bilingual trunk
│   ├── mili-tts-zh-en-v0.3.0-trunk-pn1p0-f16.gguf       # 8.83 MiB, frozen bilingual trunk (F16)
│   ├── mili-tts-zh-en-v0.3.0-suqing-pn1p0-q8_0.film.gguf # 126 KiB, female FiLM voice adapter
│   ├── mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf  # 126 KiB, female FiLM voice adapter
│   ├── mili-tts-zh-en-v0.3.0-luchuan-pn1p0-q8_0.film.gguf # 126 KiB, male FiLM voice adapter
│   └── trunk/
│       ├── last.pt                                       # sanitized zh-en-l1-1 trunk + mel_head + critics
│       └── model/                                        # config.json + model.safetensors
├── mili-tts-zh/
│   ├── mili-tts-zh-suqing-q8_0.gguf     # 4.82 MiB, female voice
│   ├── mili-tts-zh-luchuan-q8_0.gguf    # 4.82 MiB, male voice
│   ├── mili-tts-zh-linxi-q8_0.gguf      # 4.82 MiB, female voice
│   └── ...                              # the same voices in Q4_1 (2.96 MiB) and F16 (8.81 MiB)
├── mili-yomi-zh/
│   ├── mili-yomi-zh-q8_0.gguf           # 2.86 MiB, v3 neural polyphone + prosody frontend
│   └── mili-yomi-zh-q4_1.gguf           # 1.88 MiB, v3 neural polyphone + prosody frontend
└── base/
    ├── last.pt                          # 165-speaker Apache-2.0 AISHELL-3 training state
    ├── model/                           # config.json + model.safetensors
    └── replay/                          # manifest.jsonl + wav24/ (1,155 clips for add-voice)
```

- **Native desktop, server, and mobile (`x86_64` and `ARM64`).** Use `Q8_0` (`4.82 MiB` acoustic, `2.86 MiB` yomi) for the best speed on one CPU core.
- **Browser, WebAssembly.** The demo uses `Q8_0` for the voices (`4.82 MiB` each, loaded when chosen) and `Q4_1` for yomi (`1.88 MiB`). A voice in `Q4_1` is `2.96 MiB`, but that moves the timing: over 30 held-out sentences of the earlier two-voice model the sound lengths differed from `F16` by `45.9 ms` on average, against `5.3 ms` for `Q8_0`, and it sounded less natural.

## Mandarin `zh-l1-1` symbol inventory

`zh_frontend/src/symbols.rs` and `src/mili_tts/mili_tts_zh/text.py` share an exact 72-symbol table with `pitch_values = 6`.

| Group | Count | IDs | Symbols |
|---|---:|---|---|
| Specials | 5 | `0..4` | `<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>` |
| Punctuation and breaks | 8 | `5..12` | `#1`, `#2`, `,`, `.`, `?`, `!`, `—`, `…` |
| Initials | 21 | `13..33` | `b`, `p`, `m`, `f`, `d`, `t`, `n`, `l`, `g`, `k`, `h`, `j`, `q`, `x`, `zh`, `ch`, `sh`, `r`, `z`, `c`, `s` |
| Finals | 38 | `34..71` | `a`, `o`, `e`, `i`, `u`, `ü`, `ai`, `ei`, `ao`, `ou`, `ia`, `ie`, `iao`, `iu`, `ua`, `uo`, `uai`, `ui`, `üe`, `an`, `en`, `ang`, `eng`, `ong`, `ian`, `in`, `iang`, `ing`, `iong`, `uan`, `un`, `uang`, `ueng`, `üan`, `ün`, `er`, `ir`, `iz` |

The tone channel (`pitch_values = 6`) assigns `0` to specials, punctuation, prosodic breaks, and initials. It assigns `1` through `4` to lexical or post-sandhi finals, and `5` to neutral-tone finals and erhua `er`.

## Measurements in detail

### Pure-Rust frontend (`zh_frontend`) and `mili-yomi-zh` v2

Measured in release mode with zero C, C++, Python, or ONNX runtime dependencies. `zh_frontend` applies `conf-guard(0.80)` so high-confidence neural disambiguation overrides the rule lexicon while low-confidence predictions fall back safely to phrase-lexicon rules.

| Frontend configuration | Params | Size | CPP `test.sent` (`10,254`) | `AISHELL-3/test` | Py-vs-Rust parity |
|---|---:|---:|---:|---:|---:|
| Single-char `pinyin.txt` baseline | 0 | n/a | `80.18%` | n/a | n/a |
| Pure-Rust `zh_frontend` (rules only) | 0 | `3.57 MiB` CLI (`2.31 MiB` assets) | `93.74%` (`9,612 / 10,254`) | n/a | n/a |
| `mili-yomi-zh` v2 (`6L d=192 ff=512`, `Q8_0`) | `2.69M` | `2.86 MiB` | `98.55%` | `93.00%` | `100%` |
| `mili-yomi-zh` v2 (`6L d=192 ff=512`, `Q4_1`) | `2.69M` | `1.88 MiB` | `98.53%` | `93.00%` | `100%` |

### Official `Seed-TTS-eval` Mandarin CER benchmark

Evaluated end-to-end with Rust `chibi-runtime`, `zh_frontend` (`conf-guard(0.80)`), and `mili-yomi-zh` v2 with zero Python inference and zero train-validation overlap. Audio is transcribed and scored with `FunASR paraformer-zh` using the `lang="zh"` rules from [BytedanceSpeech/seed-tts-eval](https://github.com/BytedanceSpeech/seed-tts-eval).

| Voice (`Q8_0`) | Size | `test-zh` (2,020) Micro CER | `test-zh` Pinyin PER (tone / toneless) | `hardcase` (400) Micro CER | Times faster than real time, 1 core (synth / with frontend) | Hygiene (NaN / clip / fail) |
|---|---|---:|---:|---:|---:|---|
| `suqing` (female) | `4.82 MiB` | `1.533%` | `0.738% / 0.381%` | `6.222%` | `29.0×` / `28.1×` | `0 / 0 / 0` |
| `luchuan` (male) | `4.82 MiB` | `1.704%` | `0.873% / 0.457%` | `6.554%` | `30.5×` / `29.5×` | `0 / 0 / 0` |
| `linxi` (female) | `4.82 MiB` | `1.493%` | `0.722% / 0.381%` | `6.578%` | `28.8×` / `27.9×` | `0 / 0 / 0` |

- **1-core CPU footprint.** 20 sentences, median of 5 passes, `RAYON_NUM_THREADS=1`: `78 MiB` peak RSS with `suqing` and `mili-yomi-zh` loaded.
- **Audio hygiene.** Across `7,522` synthesized utterances, no errors, no NaN, no clipping (`> 0.999`) and no `<unk>` tokens were observed.

### Tone-contour QC gate and voice enrollment

`src/mili_tts/mili_tts_zh/tone_gate.py` checks Mandarin tone contours independently from ASR using `torchfcpe` F0 in speaker-normalized semitones over each aligned syllable final.

`mili-tts-zh add-voice` (`src/mili_tts/mili_tts_zh/add_voice.py`) enrolls new Mandarin voices under a strict commercial license allowlist (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC0-1.0`, and `CC0`):

- **Track A (`--ref-audio`).** Builds a 700-sentence tone-bigram-balanced prompt set from a 10 to 30 second reference clip, synthesizes training audio with Apache-2.0 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, filters clips with audio hygiene, `FunASR`, MFA, and `tone_gate.py`, selects F0-nearest speaker anchors in semitones, fine-tunes, and exports a standalone or multi-voice GGUF.
- **Track B (`--studio-manifest`).** Ingests commercial studio WAV recordings directly with `soxr` 24 kHz mono resampling, peak normalization, `torchfcpe` F0 and `tone_gate.py` filtering, anchor initialization, and GGUF export.

## Install

Requirements:

- Rust toolchain (stable, edition 2021) for `zh_frontend`
- Python 3.11 or later with PyTorch 2.4 or later for training, alignment, and GGUF export

Build the pure-Rust frontend:

```sh
git clone https://github.com/kevinzhow/mili-tts.git
cd mili-tts
cd zh_frontend && cargo build --release && cd ..
```

To build `zh_frontend` with neural `mili-yomi-zh` support (`MiliYomiZh` and `to_zh_l1_with_spans_and_neural`):

```sh
cd zh_frontend && cargo build --release --features neural-yomi && cd ..
```

Install the Python package:

```sh
pip install -e .
```

## Quick start

Run the Rust Mandarin frontend from the command line:

```sh
printf '{"text":"今天是2026年12月28日，一行人去中国银行。"}\n' \
  | ./zh_frontend/target/release/zh-frontend --batch-jsonl
```

Synthesize Mandarin speech from a Python checkpoint directory (`model.safetensors` and `config.json`):

```sh
mili-tts-zh speak \
  --model runs/m2_duo/model \
  --voice suqing \
  --text "你好，欢迎使用中文语音合成。" \
  --output hello.wav
```

Or run synthesis from Python:

```python
from mili_tts.mili_tts_zh import ZhFrontendClient, load, speak

model = load("runs/m2_duo/model")
frontend = ZhFrontendClient()
wave, utterances = speak(model, frontend, "你好，欢迎使用中文语音合成。", "suqing")
```

## Customizing pronunciation rules (自定义前端发音规则)

You can override Mandarin or English pronunciations at runtime without rebuilding the crate, or edit the built-in compile-time rule tables and open a pull request.

### Runtime user pronunciation dictionary (no rebuild required)

Both `zh_frontend` and `en_frontend` accept UTF-8 TSV or whitespace-separated user dictionaries. Blank lines and lines starting with `#` are ignored. Invalid lines return an error with a 1-based line number and leave existing overrides untouched.

Mandarin rules (`zh_user_dict.tsv`) match longest phrases before `jieba` segmentation and take priority over the embedded lexicon, `polyphone_words.txt`, and `mili-yomi-zh`. Add a third column (`literal` or `no_sandhi`) or a trailing `!` to lock exact tones through tone sandhi:

```tsv
# <phrase><TAB><space-separated numbered pinyin>[<TAB>literal|no_sandhi]
长按	chang2 an4
许知遥	xu3 zhi1 yao2
重行	chong2 hang2
一二三	yi1 er4 san1	literal
```

English rules (`en_user_dict.tsv`) match case-insensitively before built-in tech overrides, CMUdict, acronyms, hyphen splits, and OOV rules. Vowels require ARPAbet stress digits (`0`, `1`, or `2`), and consonants take no digit:

```tsv
# <word><TAB><space-separated ARPAbet phones>
codex	K OW1 D EH2 K S
Mili	M IY1 L IY0
CUDA	K UW1 D AH0
```

Rust API:

```rust
use en_frontend::EnFrontend;
use zh_frontend::ZhFrontend;

let mut zh = ZhFrontend::new();
zh.add_pronunciation("许知遥", "xu3 zhi1 yao2")?;
zh.add_pronunciation_literal("一二三", "yi1 er4 san1")?;
zh.load_user_dict(include_str!("zh_user_dict.tsv"))?;
let zh_out = zh.frontend("许知遥数到一二三。");
zh.clear_user_dict();

let mut en = EnFrontend::new();
en.add_override("codex", "K OW1 D EH2 K S")?;
en.load_user_dict(include_str!("en_user_dict.tsv"))?;
let en_out = en.frontend("Run codex on CUDA.");
en.clear_user_dict();
```

CLI (`--user-dict`):

```sh
./zh_frontend/target/release/zh-frontend --user-dict zh_user_dict.tsv --text "许知遥请长按电源键。"
./zh_frontend/target/release/zh-frontend --yomi-gguf mili-yomi-zh-q8_0.gguf --user-dict zh_user_dict.tsv --batch-jsonl < input.jsonl
./en_frontend/target/release/en-frontend --user-dict en_user_dict.tsv --text "Run codex on CUDA."
./en_frontend/target/release/en-frontend --user-dict en_user_dict.tsv --batch-jsonl < input_en.jsonl
```

WebAssembly (`web/wasm`):

```js
const mili = new Mili();
mili.set_user_dict_zh("许知遥\txu3 zhi1 yao2\n一二三\tyi1 er4 san1\tliteral\n");
mili.set_user_dict_en("codex\tK OW1 D EH2 K S\nMili\tM IY1 L IY0\n");
const sentences = JSON.parse(mili.read("许知遥正在测试 codex。"));
mili.clear_user_dicts();
```

### Editing built-in compile-time rules and contributing PRs

To fix a general pronunciation bug for all users, edit the built-in tables directly:

- `zh_frontend/src/polyphone_words.txt`: Context-gated Mandarin polyphone phrase rules.
- `zh_frontend/src/sandhi.rs`: Mandarin tone sandhi passes (grammatical neutral tones, `一`/`不`, AA reduplication, and 3-3 sandhi).
- `en_frontend/src/overrides.rs`: Sorted lowercase `TECH_OVERRIDES`, pronounceable acronyms, and letter-spelled acronyms.

Verify your changes before opening a pull request:

```sh
(cd zh_frontend && cargo test --all-targets)
(cd en_frontend && cargo test --all-targets)
(cd web/wasm && cargo test)
```

## Training and GGUF export

The `mili-tts` (alias `mili-tts-zh`) CLI provides `prepare-features`, `prepare-dataset`, `train`, `train-film`, `checkpoint`, `export-gguf`, `export-film-gguf`, `add-voice`, and `speak`.

The training loop includes `channels_last` discriminators with precomputed MRD STFT magnitudes, in-place `leaky_relu`, Triton-fused FP32 feature-matching L1 loss, single-backward `gan_scale`, deferred metric synchronization, per-voice F0-nearest anchor initialization (`--anchor-voices`), milestone checkpoint export (`--save-milestones`), and multi-voice GGUF slicing (`--voices`).

```sh
# 1. Extract 24 kHz acoustic features (mel, wave, torchfcpe F0)
mili-tts-zh prepare-features --manifest data/manifest.jsonl --output data/features

# 2. Align with Montreal Forced Aligner (mandarin_mfa v3.0) and build zh-l1-1 annotations
mili-tts-zh prepare-dataset \
  --manifest data/manifest.jsonl \
  --features data/features \
  --alignments data/alignments \
  --output data/annotations

# 3. Train a multi-speaker base or branch with per-voice F0-nearest anchors
mili-tts-zh train \
  --train data/annotations/train.jsonl \
  --validation data/annotations/validation.jsonl \
  --output runs/m2_duo \
  --init-from base/last.pt \
  --config data/config_duo.json \
  --anchor-voices "my_voice=<speaker_a>,<speaker_b>" \
  --identity data/identity.json \
  --amp bf16 \
  --vocoder-crop-frames 64 \
  --gan-scale-every 4 \
  --crops 1 \
  --d-every 1 \
  --lr-schedule cosine \
  --save-milestones

# 4. Write model.safetensors and config.json from last.pt
mili-tts-zh checkpoint runs/m2_duo/last.pt runs/m2_duo/model

# 5. Export bundled Duo GGUF or single-voice GGUF (q8 for native, q4 for wasm32)
mili-tts-zh export-gguf runs/m2_duo/model mili-tts-zh-duo-q8_0.gguf \
  --weights q8 --voices suqing,luchuan
mili-tts-zh export-gguf runs/m2_duo/model mili-tts-zh-suqing-q4_1.gguf \
  --weights q4 --voice suqing

# 6. Enroll a new voice (Track A reference audio or Track B studio manifest) with torchfcpe tone-gate QC
mili-tts-zh add-voice --ref-audio ref_15s.wav --voice my_voice_zh --out-dir runs/my_voice --license Apache-2.0 --dry-run
mili-tts-zh add-voice --studio-manifest studio.jsonl --voice my_voice_zh --out-dir runs/my_voice --base-checkpoint base/model --license CC-BY-4.0 --dry-run
```

### Training a new bilingual (`zh-en-l1-1`) FiLM voice adapter

You can train a `126 KiB` `Q8_0` `.film.gguf` voice adapter on top of the frozen `v0.3.0` bilingual `zh-en-l1-1` trunk. Every trunk weight stays bit-exact, so one shared `4.83 MiB` trunk GGUF serves any number of voices.

#### 1. Download the frozen `zh-en-l1-1` trunk checkpoint

Download `mili-tts-zh-en/trunk/` and the matching runtime trunk GGUF from `kevinzhow/mili-tts` on Hugging Face:

```sh
huggingface-cli download kevinzhow/mili-tts \
  mili-tts-zh-en/trunk/last.pt \
  mili-tts-zh-en/trunk/model/config.json \
  mili-tts-zh-en/trunk/model/model.safetensors \
  mili-tts-zh-en/mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf \
  --local-dir checkpoints/
```

Use `mili-tts-zh-en/trunk/last.pt` (matching the `base/last.pt` layout) to include the pretrained `mel_head` and MPD/MRD discriminators. You can also pass `mili-tts-zh-en/trunk/model` (containing `model.safetensors` and `config.json`) to train directly from the safetensors weights.

#### 2. Prepare ZH, EN, or mixed ZH+EN audio and MFA alignments

Build both pure-Rust frontends before preparing data:

```sh
(cd zh_frontend && cargo build --release)
(cd en_frontend && cargo build --release)
```

Extract 24 kHz acoustic features (`mel`, `prosody`, `wave`) into `<dataset_dir>/features/` with `mili-tts-zh prepare-features`, align Mandarin audio with Montreal Forced Aligner (`mandarin_mfa` v3.0) and English audio with `english_us_arpa` v3.0.0, and map each utterance into the `zh-en-l1-1` inventory (111 symbols, `pitch_values = 9`: Mandarin tones `1..5`, English vowel stress `6..8`, non-vowels `0`).

Place `annotations.json`, `train.jsonl`, and `validation.jsonl` inside `<dataset_dir>/annotations/` alongside `<dataset_dir>/features/`:

- `annotations.json` contains `{"complete": true, "fingerprint": "<sha256>", "identity": {"input": <zh-en-l1-1 input dict>}}`.
- Each line of `train.jsonl` and `validation.jsonl` contains `id`, `speaker` (matching `--voice`), `text`, `text_hash`, `path` (relative path under `features/`), `frames`, `tokens` (`list[int]` in `1..110`), `stress` (`list[int]` in `0..8`), `durations` (`list[int]` summing to `frames`), `acoustic` (`Config.acoustic_fingerprint`), `annotation` (matching `annotations.json`), and `input` (matching `annotations.json`).

The adapter supports Mandarin-only, English-only, or mixed ZH+EN manifests.

#### 3. Train the FiLM adapter

Run `mili-tts-zh train-film` on CUDA (uses `bf16` automatically) or CPU (`--device cpu --no-gan` for smoke checks):

```sh
mili-tts-zh train-film \
  --trunk-checkpoint checkpoints/mili-tts-zh-en/trunk/last.pt \
  --train data/my_voice/annotations/train.jsonl \
  --validation data/my_voice/annotations/validation.jsonl \
  --output runs/my_voice_film \
  --voice my_voice \
  --base-voice-index -1 \
  --steps 5000
```

Set `--base-voice-index -1` (mean of the trunk voices) for a new speaker, or set `--base-voice-index 0` (`suqing`) or `1` (`linxi`) when adapting near one of the trunk voices. Pass `--resume runs/my_voice_film/last_film.pt` to continue an interrupted run. Training writes `last_film.pt`, `best_film.pt`, and FP16 safetensors (`my_voice_best_film_fp16.safetensors` and `my_voice_best_film_meta.json`), and verifies that the trunk SHA256 is unchanged before exiting.

#### 4. Export to `.film.gguf` and run inference

Export the trained checkpoint (`best_film.pt` or `*_best_film_fp16.safetensors`) to a `126 KiB` `Q8_0` `.film.gguf` adapter (or pass `--export-gguf` directly to `train-film`):

```sh
mili-tts-zh export-film-gguf \
  --checkpoint runs/my_voice_film/best_film.pt \
  --trunk-gguf checkpoints/mili-tts-zh-en/mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf \
  --voice-name my_voice \
  --license Apache-2.0 \
  --quant q8_0 \
  --film-1d-dtype f16 \
  --phase-noise 1.0 \
  --out runs/my_voice_film/mili-tts-zh-en-my_voice-q8_0.film.gguf
```

Run Python inference against the frozen trunk and exported `.film.gguf`:

```python
import soundfile as sf
from mili_tts.mili_tts_zh.export_film_gguf import load_film_adapter_from_gguf
from mili_tts.mili_tts_zh.film_adapter import MiliTTSV1FiLM
from mili_tts.mili_tts_zh.train_film import load_frozen_trunk

loaded = load_frozen_trunk("checkpoints/mili-tts-zh-en/trunk/model", device="cpu")
adapter, base_voice_index, _ = load_film_adapter_from_gguf(
    "runs/my_voice_film/mili-tts-zh-en-my_voice-q8_0.film.gguf", device="cpu"
)
model = MiliTTSV1FiLM(loaded.trunk, adapter=adapter, base_voice_index=base_voice_index).eval()

sym_to_id = loaded.input_spec.symbol_to_id
symbols = ["<bos>", "n", "i", ",", "h", "ao", "<eos>"]
tones = [0, 0, 2, 0, 0, 3, 0]
wave = model.synthesize_tokens([sym_to_id[s] for s in symbols], tones, phase_noise=1.0, seed=0)
sf.write("my_voice_hello.wav", wave.numpy(), loaded.trunk.config.sample_rate, subtype="PCM_16")
```

### Training and exporting `mili-yomi-zh`

The `mili_tts.mili_tts_zh.yomi` package contains the teacher training, soft-target distillation, student training, and layout-1 GGUF export scripts:

```sh
# 1. Fine-tune the Mainland Putonghua BERT teacher
python -m mili_tts.mili_tts_zh.yomi.train_teacher \
  --data-dir data/yomi_prepared \
  --out-dir runs/yomi_teacher \
  --cpp-test-sent data/cpp/test.sent \
  --cpp-test-lb data/cpp/test.lb

# 2. Distill soft candidate probabilities over an unlabeled zero-leakage pool
python -m mili_tts.mili_tts_zh.yomi.distill \
  --teacher-ckpt runs/yomi_teacher/best.pt \
  --vocab data/yomi_prepared/vocab.json \
  --pool-jsonl data/yomi_prepared/distill_pool_unlabeled.jsonl \
  --out-jsonl data/yomi_prepared/distill_g2pw_cpp.jsonl \
  --summary-json data/yomi_prepared/distill_summary.json

# 3. Train the 6L d=192 ff=512 student and export Q8_0 + Q4_1 GGUFs
python -m mili_tts.mili_tts_zh.yomi.train_student \
  --data-dir data/yomi_prepared \
  --distill-jsonl data/yomi_prepared/distill_g2pw_cpp.jsonl \
  --cpp-test-sent data/cpp/test.sent \
  --cpp-test-lb data/cpp/test.lb \
  --out-dir runs/yomi_6l

# 4. Re-export a trained checkpoint to Q8_0 or Q4_1 GGUF
python -m mili_tts.mili_tts_zh.yomi.export_gguf \
  --vocab data/yomi_prepared/vocab.json \
  --ckpt runs/yomi_6l/best.pt \
  --out runs/yomi_6l/mili-yomi-zh-q8_0.gguf \
  --quant q8
```

Dataset preparation and profiling helpers live in `scripts/`:

- `scripts/prepare_m2_aishell3.py`: Clean AISHELL-3 north-speaker splits, features, and annotations
- `scripts/prepare_m2_c1.py`: Single-speaker custom voice preparation with cross-split leakage filtering
- `scripts/merge_m2_datasets.py`: Hardlink-based multi-corpus merger with zero-leakage verification
- `scripts/profile_step.py`: Stage-by-stage training step micro-profiler

## Demo page

The [demo](https://kevinzhow.github.io/mili-tts/) in `web/` runs the frontend, `mili-yomi-zh` and the voice model as one WebAssembly module in a web worker. The text is not sent anywhere. To build it, install the `wasm32-unknown-unknown` target and `wasm-bindgen` 0.2.130, download the voices in `Q8_0` and `mili-yomi-zh` in `Q4_1` from Hugging Face and serve `web/dist`:

```sh
node web/build.mjs mili-yomi-zh-q4_1.gguf mili-tts-zh-{suqing,luchuan,linxi}-q8_0.gguf
python -m http.server --directory web/dist
```

The pictures in this README are drawn by `node assets/source/draw.mjs`.

## Testing

Run the pure-Rust frontend test suite:

```sh
cd zh_frontend
RUSTFLAGS="-D warnings" cargo test --release --all-features
```

Run the Python unit test suite:

```sh
PYTHONPATH=src pytest tests/
```

## Credits and attribution

- **Upstream architecture and runtime compatibility.** Acoustic network, source-filter vocoder, training skeleton, and layout-2 GGUF wire format are derived from [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) (MIT / Apache-2.0) and remain wire-compatible with [simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) (MIT / Apache-2.0). The code of chibi-tts began from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0) by Muhammed Nazeem (n4ze3m).
- **Singing synthesis techniques.** Register-adaptive acoustic log-F0 conditioning and glottal-phase-synchronized breath noise modulation in Singing Mode (`v0.3.7`) are inspired by [di404/lvdou-tts](https://github.com/di404/lvdou-tts) (MIT License).
- **Mandarin lexicons and segmenter.** `jieba-rs` (MIT), `mozillazg/phrase-pinyin-data` and `mozillazg/pinyin-data` (MIT), `BYVoid/OpenCC` (Apache-2.0), and Montreal Forced Aligner `mandarin_mfa` v3.0 (MIT).
- **Open training corpora and teachers.** AISHELL-3 (OpenSLR SLR93, Apache-2.0), `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` and `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Apache-2.0, synthetic voice teacher for `suqing` and `luchuan`), `kakaobrain/g2pM` CPP benchmark (Apache-2.0), `google-bert/bert-base-chinese` (Apache-2.0), and `wikimedia/wikipedia` `20231101.zh` (CC-BY-SA-4.0).

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
