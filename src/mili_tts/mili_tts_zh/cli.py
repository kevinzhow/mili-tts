"""CLI entrypoint for mili-tts-zh."""
import importlib
import sys

COMMANDS = {
    "prepare-features": ("mili_tts.mili_tts_zh.prepare_zh_features", "main", "extract 24 kHz mel/wave/torchfcpe features"),
    "prepare-dataset": ("mili_tts.mili_tts_zh.prepare_zh_dataset", "main", "map M0 zh-frontend + MFA alignments to training JSONLs"),
    "train": ("mili_tts.mili_tts_zh.train", "main", "train, resume, or add-voice branch a zh-l1-1 model"),
    "train-film": ("mili_tts.mili_tts_zh.train_film", "main", "train a 126 KiB FiLM voice adapter on a frozen zh-en-l1-1 trunk"),
    "checkpoint": ("mili_tts.mili_tts_zh.train", "checkpoint_main", "write model.safetensors + config.json from last.pt"),
    "export-gguf": ("mili_tts.mili_tts_zh.export_gguf", "main", "export checkpoint folder to layout-2 GGUF (multi- or single-voice)"),
    "export-film-gguf": ("mili_tts.mili_tts_zh.export_film_gguf", "main", "export FiLMVoiceAdapterV1 (.safetensors, .pt, or --zero-init) to .film.gguf"),
    "add-voice": ("mili_tts.mili_tts_zh.add_voice", "main", "two-track voice enrollment (ref-audio or studio-manifest) with tone-gate QC"),
    "speak": ("mili_tts.mili_tts_zh.infer", "main", "synthesize Mandarin text to 24 kHz WAV"),
}


def usage() -> str:
    lines = ["usage: mili-tts-zh <command> [options]", ""]
    lines += [f"  {name:<18}{summary}" for name, (_, _, summary) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0 if argv else 2
    if argv[0] not in COMMANDS:
        print(f"mili-tts-zh: unknown command {argv[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module, fn, _ = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), fn)(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
