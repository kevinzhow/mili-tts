"""Extract 24 kHz waveform, log-mel, and torchfcpe F0/voicing/energy features per clip."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import soundfile as sf
import torch

from .audio import extract, trim_edges_with_offset
from .config import Config
from .data import INT16_SCALE

MIN_FRAMES = 32
PROVENANCE = ("text_id", "origin", "source_license", "accent", "gender", "age_group")


def pack_compact(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack wave as int16 and mel as float16 while keeping prosody float32."""
    wave = sample["wave"]
    if wave.dtype != torch.int16:
        wave = torch.clamp(torch.round(wave.float() * INT16_SCALE), -32768, 32767).to(torch.int16)
    return {
        "wave": wave,
        "mel": sample["mel"].to(torch.float16),
        "prosody": sample["prosody"].float(),
    }


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _extract_one(task: tuple) -> tuple[bool, dict]:
    row, source_dir, output_dir, split, config, device, trim, compact = task
    try:
        if row["split"] != split or row["voice_id"] not in config.voices:
            raise ValueError(f"clip split={row['split']} voice={row['voice_id']} outside config")
        audio_path = Path(row["audio"])
        if not audio_path.is_absolute():
            audio_path = source_dir / audio_path
        wave, rate = sf.read(audio_path, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if rate != config.sample_rate:
            raise ValueError(f"expected {config.sample_rate} Hz; got {rate}")
        if trim:
            wave, start_sample = trim_edges_with_offset(wave, config)
        else:
            start_sample = 0
        frames = math.ceil(len(wave) / config.hop)
        if not MIN_FRAMES <= frames <= config.max_frames:
            raise ValueError(f"frames={frames} outside [{MIN_FRAMES}, {config.max_frames}]")
        name = hashlib.sha256(row["id"].encode()).hexdigest() + ".pt"
        dest = output_dir / split / name
        if not dest.exists() or dest.stat().st_size == 0:
            sample = extract(wave, config, device=device)
            if compact:
                sample = pack_compact(sample)
            tmp = output_dir / split / f"{name}.{os.getpid()}.tmp"
            with tmp.open("wb") as s:
                torch.save(sample, s)
            os.replace(tmp, dest)
    except (ValueError, RuntimeError, OSError) as err:
        return False, {"id": row["id"], "reason": f"{type(err).__name__}: {err}"}
    return True, {
        "id": row["id"],
        "path": f"{split}/{name}",
        "acoustic": config.acoustic_fingerprint,
        "text_hash": hashlib.sha256(row["text"].strip().encode()).hexdigest(),
        "text": row["text"],
        "speaker": row["voice_id"],
        "frames": frames,
        "trim_offset_sec": round(start_sample / config.sample_rate, 6),
        "provenance": {k: row[k] for k in PROVENANCE if k in row},
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]


def recover(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r+b") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.seek(pos)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                break
            records.append(json.loads(line))
    return records


def append_jsonl(stream, value: dict, sync: bool = True) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    if sync:
        os.fsync(stream.fileno())


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_features(
    source: Path,
    output: Path,
    split: str,
    config: Config,
    device: str | None = None,
    trim: bool = True,
    compact: bool = True,
    workers: int = 1,
):
    """Extract .pt acoustic features for all clips in `source` JSONL ({id, text, voice_id, audio, split})."""
    source, output = Path(source), Path(output)
    manifest = output / f"{split}.jsonl"
    rejects = output / f"{split}.rejected.jsonl"
    metadata_path = output / f"{split}.preparation.json"
    identity = {
        "acoustic": config.acoustic_fingerprint,
        "sources": [{"path": str(source.resolve()), "sha256": file_hash(source)}],
        "speakers": list(config.voices),
        "admission": {"max_frames": config.max_frames, "min_frames": MIN_FRAMES, "trim": trim},
    }
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8"))["identity"] != identity:
        raise ValueError(f"{output} holds {split} features from different clips or settings")
    (output / split).mkdir(parents=True, exist_ok=True)
    atomic_json(output / "features.json", {"fingerprint": config.acoustic_fingerprint, "fields": config.acoustic_config})
    atomic_json(metadata_path, {"identity": identity, "complete": False})

    done = {r["id"] for r in recover(manifest) + recover(rejects)}
    rows = read_jsonl(source)
    pending = [row for row in rows if row["id"] not in done]
    total_pending = len(pending)
    t0 = time.monotonic()
    processed = 0

    def _record(ok_stream, rej_stream, ok: bool, payload: dict) -> None:
        nonlocal processed
        processed += 1
        is_last = processed == total_pending
        if ok:
            append_jsonl(ok_stream, payload, sync=processed % 100 == 0 or is_last)
        else:
            append_jsonl(rej_stream, payload, sync=is_last)
        if total_pending >= 500 and (processed % 2000 == 0 or is_last):
            dt = max(time.monotonic() - t0, 1e-6)
            rate = processed / dt
            eta = (total_pending - processed) / max(rate, 1e-6)
            print(
                f"[{split}] {processed}/{total_pending} ({rate:.1f} wav/s, elapsed {dt:.0f}s, eta {eta:.0f}s)",
                file=sys.stderr,
                flush=True,
            )

    with manifest.open("a", encoding="utf-8") as ok_stream, rejects.open("a", encoding="utf-8") as rej_stream:
        if workers <= 1 or total_pending <= 1:
            for row in pending:
                ok, payload = _extract_one((row, source.parent, output, split, config, device, trim, compact))
                _record(ok_stream, rej_stream, ok, payload)
        else:
            max_in_flight = max(workers * 4, 16)
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("forkserver"),
                initializer=_init_worker,
            ) as pool:
                it = iter(pending)
                in_flight = set()
                for _ in range(min(max_in_flight, total_pending)):
                    row = next(it)
                    in_flight.add(pool.submit(_extract_one, (row, source.parent, output, split, config, device, trim, compact)))
                while in_flight:
                    finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        ok, payload = fut.result()
                        _record(ok_stream, rej_stream, ok, payload)
                        try:
                            row = next(it)
                        except StopIteration:
                            continue
                        in_flight.add(pool.submit(_extract_one, (row, source.parent, output, split, config, device, trim, compact)))

    accepted, refused = len(recover(manifest)), len(recover(rejects))
    atomic_json(metadata_path, {"identity": identity, "complete": True, "accepted": accepted, "rejected": refused})
    if not accepted:
        raise ValueError(f"no clip of {source} passed feature extraction; see {rejects}")
    return accepted, refused


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mili-tts-zh prepare-features")
    parser.add_argument("--source", type=Path, required=True, help="input manifest JSONL")
    parser.add_argument("--output", type=Path, required=True, help="features output directory")
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--voices", help="comma-separated voices")
    parser.add_argument("--voices-file", type=Path, help="file with one voice per line")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--no-compact", action="store_true", help="store float32 wave/mel instead of int16/float16")
    parser.add_argument("--workers", type=int, default=1, help="number of CPU worker processes")
    args = parser.parse_args(argv)
    if args.voices_file:
        voices = tuple(v.strip() for v in args.voices_file.read_text(encoding="utf-8").splitlines() if v.strip())
    elif args.voices:
        voices = tuple(v.strip() for v in args.voices.split(",") if v.strip())
    else:
        rows = read_jsonl(args.source)
        voices = tuple(sorted({r["voice_id"] for r in rows}))
    cfg = Config(voices=voices)
    ok, rej = prepare_features(
        args.source,
        args.output,
        args.split,
        cfg,
        device=args.device,
        trim=not args.no_trim,
        compact=not args.no_compact,
        workers=max(1, args.workers),
    )
    print(json.dumps({"split": args.split, "accepted": ok, "rejected": rej}))


if __name__ == "__main__":
    main()
