"""Training data: 24 kHz acoustic feature files joined with zh-l1-1 annotations.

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

from .text import PHONE_IDS, PITCH_VALUES, SYMBOLS, VOWEL_IDS, annotation_identity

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
    def __init__(self, manifest, config, cache_max_items: int = 2048):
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
        expected_input = annotation_identity()
        self.voice_to_id = {v: i for i, v in enumerate(config.voices)}
        for row in self.rows:
            if "durations" not in row:
                raise ValueError(f"manifest row without durations: {row.get('id')}")
            if row.get("input") != expected_input:
                raise ValueError(f"tokens of {row.get('id')} do not match zh-l1-1 (72 symbols, pitch_values=6)")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= len(SYMBOLS) or min(row["tokens"]) < 1 or row["speaker"] not in self.voice_to_id:
                raise ValueError(f"invalid token or voice: {row['id']}")
            if max(row["stress"]) >= PITCH_VALUES or min(row["stress"]) < 0:
                raise ValueError(f"tone out of range 0..{PITCH_VALUES - 1}: {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        self.lengths = [r["frames"] for r in self.rows]
        self.cache_max_items = max(0, int(cache_max_items))
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def _unpack_cached(self, entry: dict) -> dict:
        return {
            "tokens": entry["tokens"],
            "stress": entry["stress"],
            "durations": entry["durations"],
            "voice": entry["voice"],
            "wave": entry["wave_i16"].float() * (1.0 / INT16_SCALE),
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
            torch.tensor([tok in VOWEL_IDS for tok in row["tokens"]]),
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

        return {
            "tokens": tokens_t,
            "stress": stress_t,
            "durations": durations_t,
            "voice": voice_id,
            "wave": wave_f32,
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
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], dtype=torch.long)
    batch["voices"] = torch.tensor([x["voice"] for x in items], dtype=torch.long)
    if str(device) != "cpu":
        batch = to_device(batch, device)
    return batch


def collate_cpu(items):
    return collate(items, device="cpu")


def to_device(batch: dict, device, non_blocking: bool = False) -> dict:
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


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
