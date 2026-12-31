"""Unit tests for A100 training speedups and zh-en-l1-1 bilingual training support:
  1. FixedBatchBucketSampler exact batch size, padding efficiency, and resumable state().
  2. Compact int16 waveform transport (compact_wave=True) + to_device auto-unpack + CudaPrefetcher CPU passthrough.
  3. run_critics_batched_d numerical parity with separate real/fake critic forward passes.
  4. set_learning_rates respecting per-group lr_mult and 0-d tensor lr (capturable AdamW).
  5. zh-en-l1-1 append-only InputSpec (111 symbols, 9 pitch values, 14 ZH+EN unvoiced obstruents)
     and asymmetric pitch-spread loss + compat_zh_layout export.
  6. recommended_gpu_defaults CPU fallback and GPU tier structure.
"""
import json
import math
from pathlib import Path

import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import (
    AnnotatedDataset,
    CudaPrefetcher,
    FixedBatchBucketSampler,
    collate_cpu,
    make_batch_loader,
    to_device,
)
from mili_tts.mili_tts_zh.input_spec import zh_en_input_spec
from mili_tts.mili_tts_zh.losses import (
    Discriminators,
    TrainingSystem,
    default_unvoiced_obstruent_ids,
    discriminator_loss_scores,
    generator_gan_loss_fast,
    optimize_step,
    precompute_mrd_mags,
    run_critics_batched_d,
    run_critics_fast,
    set_learning_rates,
)
from mili_tts.mili_tts_zh.train import RECIPE, recommended_gpu_defaults, save_checkpoint, should_use_cudagraph_critics


def test_fixed_batch_bucket_sampler_exact_size_and_resumable_state():
    lengths = [80 + (i * 17) % 400 for i in range(128)]
    s1 = FixedBatchBucketSampler(lengths, batch_size=16, seed=42, pool=128)
    b0 = s1.next()
    assert len(b0) == 16
    saved = s1.state()
    seq_a = [s1.next() for _ in range(5)]

    s2 = FixedBatchBucketSampler(lengths, batch_size=16, seed=999, pool=128)
    s2.load_state(saved)
    seq_b = [s2.next() for _ in range(5)]
    assert seq_a == seq_b
    assert all(len(b) == 16 for b in seq_a)


def test_compact_wave_transport_and_prefetcher_cpu_passthrough(tmp_path):
    spec = zh_en_input_spec(compat_zh_layout=False)
    cfg = Config(voices=("suqing",))
    feat_dir = tmp_path / "features" / "train"
    ann_dir = tmp_path / "annotations"
    feat_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    rows = []
    for i in range(4):
        frames = 48 + i * 4
        wave = torch.sin(torch.linspace(0, 12, frames * cfg.hop)) * 0.4
        torch.save(
            {
                "wave": wave.float(),
                "mel": torch.zeros(frames, cfg.n_mels, dtype=torch.float32),
                "prosody": torch.stack((torch.zeros(frames), torch.ones(frames), torch.zeros(frames)), dim=-1),
            },
            feat_dir / f"u{i}.pt",
        )
        rows.append({
            "id": f"u{i}",
            "split": "train",
            "speaker": "suqing",
            "text": f"test {i}",
            "text_hash": f"h{i}",
            "path": f"train/u{i}.pt",
            "frames": frames,
            "tokens": [spec.bos_id, spec.symbol_to_id["sh"], spec.symbol_to_id["a"], spec.eos_id],
            "stress": [0, 0, 1, 0],
            "durations": [4, 12, frames - 20, 4],
            "acoustic": cfg.acoustic_fingerprint,
            "input": spec.identity,
            "annotation": "fp_bilingual",
        })
    (ann_dir / "annotations.json").write_text(
        json.dumps({"complete": True, "fingerprint": "fp_bilingual", "identity": {"input": spec.identity}}),
        encoding="utf-8",
    )
    (ann_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    ds = AnnotatedDataset(ann_dir / "train.jsonl", cfg, cache_max_items=8, compact_wave=True)
    item = ds[0]
    assert item["wave"].dtype == torch.int16
    batch_cpu = collate_cpu([ds[0], ds[1]])
    assert batch_cpu["wave"].dtype == torch.int16
    batch_unpacked = to_device(batch_cpu, "cpu")
    assert batch_unpacked["wave"].dtype == torch.float32
    assert batch_unpacked["wave"].abs().max().item() <= 0.405

    sampler = FixedBatchBucketSampler(ds.lengths, batch_size=2, seed=7, pool=4)
    loader = make_batch_loader(ds, sampler, num_steps=2, num_workers=0, pin_memory=False)
    prefetched = list(CudaPrefetcher(iter(loader), "cpu"))
    assert len(prefetched) == 2
    assert all(b["wave"].dtype == torch.float32 and b["wave"].shape[0] == 2 for b in prefetched)


def test_batched_d_matches_separate_real_fake_passes():
    torch.manual_seed(123)
    critics = Discriminators().eval()
    real = torch.randn(4, 8192)
    fake = torch.randn(4, 8192)
    mags_r = precompute_mrd_mags(critics, real)
    mags_f = precompute_mrd_mags(critics, fake)

    r_scores, r_feats_sep = run_critics_fast(critics, real, mags_r, channels_last=False, inplace=False)
    f_scores, _ = run_critics_fast(critics, fake, mags_f, channels_last=False, inplace=False)
    d_loss_sep = discriminator_loss_scores(r_scores, f_scores)

    d_loss_cat, r_feats_cat = run_critics_batched_d(
        critics, real, fake, mags_r, mags_f, channels_last=False, inplace=False
    )
    assert torch.allclose(d_loss_cat, d_loss_sep, atol=1e-5, rtol=1e-5)
    assert len(r_feats_cat) == len(r_feats_sep)
    for a, b in zip(r_feats_cat, r_feats_sep):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

    adv, fm = generator_gan_loss_fast(r_feats_cat, f_scores, r_feats_sep, use_compiled_fm=False)
    assert math.isfinite(float(adv.detach())) and float(fm.detach()) < 1e-5


def test_set_learning_rates_supports_lr_mult_and_tensor_lr():
    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(4))
    pc = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([
        {"params": [p1], "lr": 1e-4, "lr_mult": 0.25},
        {"params": [p2], "lr": 4e-4, "lr_mult": 1.0},
    ])
    copt = torch.optim.AdamW([pc], lr=torch.tensor(4e-4, dtype=torch.float32))
    recipe = {**RECIPE, "learning_rate": 4e-4, "warmup": 10, "lr_schedule": "cosine", "total_steps": 100}
    set_learning_rates(opt, copt, step=9, recipe=recipe)
    assert math.isclose(opt.param_groups[0]["lr"], 1e-4, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], 4e-4, rel_tol=1e-6)
    assert torch.is_tensor(copt.param_groups[0]["lr"])
    expected_c_lr = 4e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (9 - 1) / (100 - 1))))
    assert math.isclose(float(copt.param_groups[0]["lr"].item()), expected_c_lr, rel_tol=1e-5)


def test_zh_en_spec_14_obstruents_and_compat_export(tmp_path):
    spec = zh_en_input_spec(compat_zh_layout=False)
    assert len(spec.symbols) == 111
    assert spec.pitch_values == 9
    obs = default_unvoiced_obstruent_ids(spec)
    assert len(obs) == 14
    for sym in ("f", "h", "x", "s", "sh", "q", "c", "ch", "F", "TH", "S", "SH", "HH", "CH"):
        assert spec.symbol_to_id[sym] in obs

    cfg = Config(voices=("suqing", "linxi", "luchuan"))
    system = TrainingSystem(cfg, input_spec=spec)
    assert int(system.unvoiced_obstruent_tokens.sum().item()) == 14

    out_dir = tmp_path / "ckpt_compat"
    identity = {
        "name": "test",
        "version": "1",
        "license": "Apache-2.0",
        "data": [{"name": "unit", "license": "Apache-2.0"}],
    }
    save_checkpoint(out_dir, system.model, identity, step=10, compat_zh_layout=True)
    meta = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert meta["input"]["layout"] == "zh-l1-1"
    assert len(meta["input"]["symbols"]) == 111
    assert meta["input"]["pitch_values"] == 9


def test_recommended_gpu_defaults_cpu_safe():
    assert recommended_gpu_defaults("cpu") == {}


def test_cudagraph_critics_auto_disabled_when_vocoder_crop_frames_zero():
    base_recipe = {
        **RECIPE,
        "cudagraph_critics": True,
        "fixed_batch": 16,
        "gan_ratio": 0.7,
        "vocoder_crop_frames": 64,
    }
    assert should_use_cudagraph_critics(base_recipe, cuda=True) is True
    assert should_use_cudagraph_critics({**base_recipe, "vocoder_crop_frames": 0}, cuda=True) is False
    assert should_use_cudagraph_critics({**base_recipe, "vocoder_crop_frames": None}, cuda=True) is False
    assert should_use_cudagraph_critics(base_recipe, cuda=False) is False
    assert should_use_cudagraph_critics({**base_recipe, "cudagraph_critics": False}, cuda=True) is False
    assert should_use_cudagraph_critics({**base_recipe, "fixed_batch": None}, cuda=True) is False
    assert should_use_cudagraph_critics({**base_recipe, "gan_ratio": 0.0}, cuda=True) is False
