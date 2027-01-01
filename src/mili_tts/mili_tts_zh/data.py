"""Training data: 24 kHz acoustic feature files joined with zh-l1-1 or en-l1-1 annotations.

Uses a bounded LRU cache with int16-compressed waveforms + multi-worker pinned-memory DataLoader
so 90k+ AISHELL-3 clips train cleanly under 4 GiB RAM without unbounded preload OOM.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler

from .input_spec import resolve_input_spec

INT16_SCALE = 32767.0


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """(curve, trusted): log pitch made continuous by interpolation, filtering tracker octave errors."""
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


def feature_root(annotations):
    return Path(annotations).parent / "features"


class AnnotatedDataset:
    def __init__(self, manifest, config, cache_max_items: int = 2048, compact_wave: bool = False):
        self.manifest = Path(manifest)
        metadata_path = self.manifest.parent / "annotations.json"
        if not metadata_path.exists():
            raise ValueError(f"{self.manifest} is not an annotation manifest")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete; finish it before training")
        self.annotation = metadata["fingerprint"]
        self.root = feature_root(self.manifest.parent)
        self.root_resolved = self.root.resolve()
        self.fingerprint = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.config = config
        if not self.rows:
            raise ValueError("empty dataset")
        self.input_spec = resolve_input_spec((metadata.get("identity") or {}).get("input"))
        expected_input = self.input_spec.identity
        self.voice_to_id = {v: i for i, v in enumerate(config.voices)}
        for row in self.rows:
            if "durations" not in row:
                raise ValueError(f"manifest row without durations: {row.get('id')}")
            row_input = row.get("input")
            if row_input != expected_input:
                try:
                    matched = isinstance(row_input, dict) and resolve_input_spec(row_input).identity == expected_input
                except ValueError:
                    matched = False
                if not matched:
                    raise ValueError(
                        f"tokens of {row.get('id')} do not match {self.input_spec.layout} "
                        f"({len(self.input_spec.symbols)} symbols, pitch_values={self.input_spec.pitch_values})"
                    )
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in self.input_spec.phone_ids):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= len(self.input_spec.symbols) or min(row["tokens"]) < 1 or row["speaker"] not in self.voice_to_id:
                raise ValueError(f"invalid token or voice: {row['id']}")
            if max(row["stress"]) >= self.input_spec.pitch_values or min(row["stress"]) < 0:
                raise ValueError(f"pitch/stress out of range 0..{self.input_spec.pitch_values - 1}: {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        self.lengths = [r["frames"] for r in self.rows]
        self.cache_max_items = max(0, int(cache_max_items))
        self.compact_wave = bool(compact_wave)
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not isinstance(getattr(self, "_cache", None), OrderedDict):
            self._cache = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def _unpack_cached(self, entry: dict) -> dict:
        wave = entry["wave_i16"] if self.compact_wave else (entry["wave_i16"].float() * (1.0 / INT16_SCALE))
        return {
            "tokens": entry["tokens"],
            "stress": entry["stress"],
            "durations": entry["durations"],
            "voice": entry["voice"],
            "wave": wave,
            "mel": entry["mel"].float(),
            "prosody": entry["prosody"],
            "pitch_trusted": entry["pitch_trusted"],
        }

    def __getitem__(self, index):
        if self.cache_max_items > 0 and index in self._cache:
            entry = self._cache[index]
            self._cache.move_to_end(index)
            return self._unpack_cached(entry)

        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root_resolved):
            raise ValueError("feature file escapes the acoustic root")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        t = row["frames"]
        if stored["mel"].shape != (t, c.n_mels) or stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        if any(not torch.isfinite(stored[k]).all() for k in ("mel", "prosody", "wave")):
            raise ValueError("non-finite features")
        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        vowel = torch.repeat_interleave(
            torch.tensor([tok in self.input_spec.vowel_ids for tok in row["tokens"]]),
            torch.tensor(row["durations"]),
        )
        voiced = torch.maximum(stored["prosody"][:, 1], vowel.to(stored["prosody"].dtype))
        raw_wave = stored["wave"]
        if raw_wave.dtype == torch.int16:
            wave_i16 = raw_wave
            wave_f32 = raw_wave.float() * (1.0 / INT16_SCALE)
        else:
            wave_f32 = raw_wave.float()
            wave_i16 = None
        prosody = torch.stack((pitch, voiced, (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale), dim=-1)
        tokens_t = torch.tensor(row["tokens"], dtype=torch.long)
        stress_t = torch.tensor(row["stress"], dtype=torch.long)
        durations_t = torch.tensor(row["durations"], dtype=torch.long)
        voice_id = self.voice_to_id[row["speaker"]]

        if self.cache_max_items > 0:
            if wave_i16 is None:
                wave_i16 = torch.clamp(torch.round(wave_f32 * INT16_SCALE), -32768, 32767).to(torch.int16)
            entry = {
                "tokens": tokens_t,
                "stress": stress_t,
                "durations": durations_t,
                "voice": voice_id,
                "wave_i16": wave_i16,
                "mel": stored["mel"].to(torch.float16),
                "prosody": prosody,
                "pitch_trusted": trusted,
            }
            self._cache[index] = entry
            if len(self._cache) > self.cache_max_items:
                self._cache.popitem(last=False)

        if self.compact_wave and wave_i16 is None:
            wave_i16 = torch.clamp(torch.round(wave_f32 * INT16_SCALE), -32768, 32767).to(torch.int16)

        return {
            "tokens": tokens_t,
            "stress": stress_t,
            "durations": durations_t,
            "voice": voice_id,
            "wave": wave_i16 if self.compact_wave else wave_f32,
            "mel": stored["mel"].float(),
            "prosody": prosody,
            "pitch_trusted": trusted,
        }


def collate(items, device="cpu"):
    batch = {
        key: pad_sequence([x[key] for x in items], batch_first=True)
        for key in ("tokens", "stress", "durations", "mel", "prosody", "pitch_trusted", "wave")
    }
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], dtype=torch.long)
    frame_lens = [x["mel"].shape[0] for x in items]
    batch["frame_lengths"] = torch.tensor(frame_lens, dtype=torch.long)
    batch["min_frames"] = min(frame_lens)
    batch["voices"] = torch.tensor([x["voice"] for x in items], dtype=torch.long)
    if str(device) != "cpu":
        batch = to_device(batch, device)
    return batch


def collate_cpu(items):
    return collate(items, device="cpu")


def to_device(batch: dict, device, non_blocking: bool = False) -> dict:
    out = {k: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in batch.items()}
    wave = out.get("wave")
    if torch.is_tensor(wave) and wave.dtype == torch.int16:
        out["wave"] = wave.float() * (1.0 / INT16_SCALE)
    return out


class CudaPrefetcher:
    """Overlaps pinned-CPU -> GPU H2D copies and int16 waveform unpacking on a dedicated CUDA stream."""

    def __init__(self, loader_iter, device):
        self.loader_iter = loader_iter
        self.device = device
        self.cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self.stream = torch.cuda.Stream(device=device) if self.cuda else None
        self._next_batch = None
        if self.cuda:
            self._preload()

    def _preload(self):
        try:
            batch_cpu = next(self.loader_iter)
        except StopIteration:
            self._next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self._next_batch = to_device(batch_cpu, self.device, non_blocking=True)

    def __iter__(self):
        return self

    def __next__(self):
        if not self.cuda:
            return to_device(next(self.loader_iter), self.device, non_blocking=False)
        if self._next_batch is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        current = self._next_batch
        for value in current.values():
            if torch.is_tensor(value):
                value.record_stream(torch.cuda.current_stream(self.device))
        self._preload()
        return current


class FixedBatchBucketSampler:
    """Length-bucketed sampler yielding exact fixed-size B batches (drop_last=True) for static-shape CUDAGraphs."""

    def __init__(self, lengths, batch_size: int, seed: int, pool: int | None = None):
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.lengths = lengths
        self.batch_size = int(batch_size)
        default_pool = max(self.batch_size * 32, 2048)
        self.pool = max(self.batch_size, int(pool) if pool is not None else min(default_pool, max(len(lengths), self.batch_size)))
        self.generator = torch.Generator().manual_seed(seed)
        self.pending: list[list[int]] = []

    def next(self) -> list[int]:
        if not self.pending:
            indices = sorted(
                torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(),
                key=lambda i: self.lengths[i],
            )
            n_full = max(1, len(indices) // self.batch_size)
            batches = [indices[i * self.batch_size : (i + 1) * self.batch_size] for i in range(n_full)]
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]


class BucketSampler:
    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(
                torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(),
                key=lambda i: self.lengths[i],
            )
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]


class StepBucketBatchSampler(Sampler[list[int]]):
    """Yields exactly `num_steps` batches from `BucketSampler` for async DataLoader prefetching."""

    def __init__(self, sampler: BucketSampler, num_steps: int):
        self.sampler = sampler
        self.num_steps = num_steps

    def __iter__(self):
        for _ in range(self.num_steps):
            yield self.sampler.next()

    def __len__(self):
        return self.num_steps


def make_batch_loader(
    dataset: AnnotatedDataset,
    sampler: BucketSampler,
    num_steps: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a multi-worker pinned-memory async DataLoader backed by BucketSampler."""
    batch_sampler = StepBucketBatchSampler(sampler, num_steps)
    kwargs = dict(
        batch_sampler=batch_sampler,
        collate_fn=collate_cpu,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
        kwargs["multiprocessing_context"] = "forkserver"
    return DataLoader(dataset, **kwargs)


def split_batch(batch, lengths, frame_budget):
    if frame_budget is None:
        return [list(batch)]
    parts, current = [], []
    for index in sorted(batch, key=lambda i: lengths[i]):
        if current and (len(current) + 1) * lengths[index] > frame_budget:
            parts.append(current)
            current = []
        current.append(index)
    parts.append(current)
    return parts
