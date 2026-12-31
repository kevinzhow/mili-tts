import json

import pytest
import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.losses import (
    WEIGHTS,
    Discriminators,
    TrainingSystem,
    build_unvoiced_harmonic_mask,
    optimize_step,
    unvoiced_harmonic_loss,
)
from mili_tts.mili_tts_zh.model import SourceFilter
from mili_tts.mili_tts_zh.text import (
    SYMBOL_TO_ID,
    SYMBOLS,
    VOICELESS_FRICATIVE_AFFRICATE_IDS,
    VOICELESS_FRICATIVE_AFFRICATES,
    annotation_identity,
)
from mili_tts.mili_tts_zh.train import (
    RECIPE,
    added_voices,
    freeze_encoder_modules,
    parse_args,
    set_model_dropout,
    validate,
)


def _obstruent_table():
    table = torch.zeros(len(SYMBOLS), dtype=torch.bool)
    table[sorted(VOICELESS_FRICATIVE_AFFRICATE_IDS)] = True
    return table


def _make_batch(cfg, tokens_list, durations_list, voicing_list, seed=0):
    gen = torch.Generator().manual_seed(seed)
    b = len(tokens_list)
    n_max = max(len(t) for t in tokens_list)
    t_max = max(sum(d) for d in durations_list)
    tokens = torch.zeros(b, n_max, dtype=torch.long)
    stress = torch.zeros(b, n_max, dtype=torch.long)
    durations = torch.zeros(b, n_max, dtype=torch.long)
    token_lengths = torch.tensor([len(t) for t in tokens_list], dtype=torch.long)
    frame_lengths = torch.tensor([sum(d) for d in durations_list], dtype=torch.long)
    voicing = torch.zeros(b, t_max, dtype=torch.float32)
    for i, (toks, durs, v) in enumerate(zip(tokens_list, durations_list, voicing_list)):
        tokens[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
        durations[i, : len(durs)] = torch.tensor(durs, dtype=torch.long)
        voicing[i, : len(v)] = torch.tensor(v, dtype=torch.float32)
    wave = torch.randn(b, t_max * cfg.hop, generator=gen) * 0.1
    for i in range(b):
        wave[i, frame_lengths[i] * cfg.hop :] = 0.0
    prosody = torch.stack((torch.zeros(b, t_max), voicing, torch.zeros(b, t_max)), dim=-1)
    return {
        "tokens": tokens,
        "stress": stress,
        "durations": durations,
        "token_lengths": token_lengths,
        "frame_lengths": frame_lengths,
        "voices": torch.zeros(b, dtype=torch.long),
        "wave": wave,
        "mel": torch.randn(b, t_max, cfg.n_mels, generator=gen),
        "prosody": prosody,
        "pitch_trusted": torch.ones(b, t_max),
    }


def _mask_inputs():
    tokens = torch.tensor(
        [
            [SYMBOL_TO_ID["s"], SYMBOL_TO_ID["f"], SYMBOL_TO_ID["sh"], SYMBOL_TO_ID["ch"], SYMBOL_TO_ID["a"]],
            [SYMBOL_TO_ID["b"], SYMBOL_TO_ID["a"], 0, 0, 0],
        ],
        dtype=torch.long,
    )
    durations = torch.tensor([[1, 2, 3, 5, 4], [3, 5, 0, 0, 0]], dtype=torch.long)
    frame_lengths = torch.tensor([15, 8], dtype=torch.long)
    voicing = torch.ones(2, 15, dtype=torch.float32)
    voicing[1, 1] = 0.0
    voicing[1, 5] = 0.0
    voicing[1, 8:] = 0.0
    expected_0 = [i in {4, 7, 8, 9} for i in range(15)]
    expected_1 = [i in {1, 5} for i in range(15)]
    return tokens, durations, voicing, frame_lengths, expected_0, expected_1


def _init_training_system(seed=5):
    torch.manual_seed(seed)
    cfg = Config(voices=("spk0",))
    system = TrainingSystem(cfg)
    with torch.no_grad():
        system.model.vocoder.harmonic.weight.normal_(0.0, 0.01)
        system.model.vocoder.noise.weight.normal_(0.0, 0.01)
    return cfg, system


def _fricative_batch(cfg, seed=17):
    return _make_batch(
        cfg,
        [
            [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["sh"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]],
            [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["s"], SYMBOL_TO_ID["i"], SYMBOL_TO_ID["<eos>"]],
        ],
        [[3, 6, 8, 3], [2, 5, 6, 2]],
        [[1.0] * 20, [1.0] * 15],
        seed=seed,
    )


def _base_cli_args(tmp_path):
    return [
        "--train", str(tmp_path / "train.jsonl"),
        "--validation", str(tmp_path / "val.jsonl"),
        "--output", str(tmp_path / "out"),
        "--init-from", str(tmp_path / "last.pt"),
    ]


def test_source_filter_return_components_bit_identical_and_additive():
    torch.manual_seed(7)
    cfg = Config(voices=("spk0",))
    voc = SourceFilter(cfg).eval()
    with torch.no_grad():
        voc.harmonic.weight.normal_(0.0, 0.02)
        voc.noise.weight.normal_(0.0, 0.02)

    lengths = torch.tensor([24, 15], dtype=torch.long)
    t_max = int(lengths.max())
    hidden = torch.randn(2, t_max, cfg.channels)
    f0 = torch.full((2, t_max), 160.0)
    noise = torch.randn(2, t_max * cfg.hop)
    phase = torch.tensor([0.3, 1.7])

    wave_default = voc(hidden, f0, lengths, noise=noise, phase=phase, return_components=False)
    wave_comp, h_wave, n_wave = voc(hidden, f0, lengths, noise=noise, phase=phase, return_components=True)

    assert torch.equal(wave_default, wave_comp)
    assert torch.allclose(h_wave + n_wave, wave_comp, atol=1e-6, rtol=0.0)
    assert torch.equal(h_wave[1, 15 * cfg.hop :], torch.zeros((t_max - 15) * cfg.hop))
    assert torch.equal(n_wave[1, 15 * cfg.hop :], torch.zeros((t_max - 15) * cfg.hop))

    h_explicit = voc(hidden, f0, lengths, noise=torch.zeros_like(noise), phase=phase)
    assert torch.allclose(h_wave, h_explicit, atol=1e-6, rtol=0.0)

    eps = 1e-2
    wave_eps = voc(hidden, f0, lengths, noise=noise * eps, phase=phase)
    n_from_eps = (wave_eps - h_explicit) / eps
    assert torch.allclose(n_wave, n_from_eps, atol=1e-4, rtol=1e-4)


def test_build_unvoiced_harmonic_mask_erosion_and_voicing():
    assert VOICELESS_FRICATIVE_AFFRICATES == ("f", "h", "x", "s", "sh", "q", "c", "ch")
    assert len(VOICELESS_FRICATIVE_AFFRICATE_IDS) == 8
    tokens, durations, voicing, frame_lengths, expected_0, expected_1 = _mask_inputs()

    mask = build_unvoiced_harmonic_mask(tokens, durations, voicing, frame_lengths, _obstruent_table())
    assert mask.dtype == torch.bool
    assert mask[0].tolist() == expected_0
    assert mask[1].tolist() == expected_1


def test_build_unvoiced_harmonic_mask_cropping():
    tokens, durations, voicing, frame_lengths, expected_0, expected_1 = _mask_inputs()
    starts = torch.tensor([3, 1], dtype=torch.long)
    crop_lengths = torch.tensor([8, 5], dtype=torch.long)

    cropped = build_unvoiced_harmonic_mask(
        tokens, durations, voicing, frame_lengths, _obstruent_table(), starts=starts, crop_lengths=crop_lengths
    )
    assert cropped.shape == (2, 8)
    assert cropped[0].tolist() == expected_0[3:11]
    assert cropped[1, :5].tolist() == expected_1[1:6]
    assert cropped[1, 5:].tolist() == [False, False, False]


def test_objective_zero_weight_is_bit_identical_and_state_dict_unchanged():
    cfg = Config(voices=("spk0",))
    system = TrainingSystem(cfg)
    assert "unvoiced_obstruent_tokens" not in system.state_dict()
    assert WEIGHTS["unvoiced_harmonic"] == 0.0

    batch = _make_batch(
        cfg,
        [[SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["s"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]]],
        [[4, 5, 6, 4]],
        [[0.0] * 4 + [0.0] * 5 + [1.0] * 6 + [0.0] * 4],
        seed=11,
    )
    legacy_weights = {k: v for k, v in WEIGHTS.items() if k != "unvoiced_harmonic"}

    torch.manual_seed(123)
    loss_with_zero, terms_with_zero, _ = system.objective(batch, teacher_probability=1.0, weights=WEIGHTS, random_phase=False)
    grads_with_zero = torch.autograd.grad(loss_with_zero, [p for p in system.parameters() if p.requires_grad], allow_unused=True)

    torch.manual_seed(123)
    loss_legacy, terms_legacy, _ = system.objective(batch, teacher_probability=1.0, weights=legacy_weights, random_phase=False)
    grads_legacy = torch.autograd.grad(loss_legacy, [p for p in system.parameters() if p.requires_grad], allow_unused=True)

    assert torch.equal(loss_with_zero, loss_legacy)
    assert float(terms_with_zero["unvoiced_harmonic"].detach()) == 0.0
    assert "unvoiced_harmonic_share" not in terms_with_zero
    assert "unvoiced_harmonic_share" not in terms_legacy
    for g1, g2 in zip(grads_with_zero, grads_legacy):
        if g1 is None:
            assert g2 is None
        else:
            assert torch.equal(g1, g2)


def test_objective_positive_weight_backprops_to_harmonic_and_acoustic():
    cfg, system = _init_training_system()
    weights = {**WEIGHTS, "unvoiced_harmonic": 0.5}
    batch = _fricative_batch(cfg)

    loss, terms, _ = system.objective(batch, teacher_probability=1.0, weights=weights, random_phase=False)
    assert torch.isfinite(loss)
    assert float(terms["unvoiced_harmonic"].detach()) > 0.0
    assert 0.0 <= float(terms["unvoiced_harmonic_share"].detach()) <= 1.0

    system.zero_grad(set_to_none=True)
    terms["unvoiced_harmonic"].backward()
    harm_grad = system.model.vocoder.harmonic.weight.grad
    assert harm_grad is not None and torch.isfinite(harm_grad).all() and float(harm_grad.abs().max()) > 0.0
    ac_grad_max = max(float(p.grad.abs().max()) for p in system.model.acoustic_stack.parameters() if p.grad is not None)
    assert ac_grad_max > 0.0


def test_objective_positive_weight_with_vocoder_crop():
    cfg, system = _init_training_system()
    weights = {**WEIGHTS, "unvoiced_harmonic": 0.5}
    batch = _fricative_batch(cfg)

    loss_crop, terms_crop, _ = system.objective(
        batch, teacher_probability=1.0, weights=weights, random_phase=False, vocoder_crop_frames=12
    )
    assert torch.isfinite(loss_crop)
    assert "unvoiced_harmonic_share" in terms_crop
    loss_crop.backward()


def test_objective_all_voiced_batch_produces_zero_unvoiced_loss_and_finite_grads():
    cfg, system = _init_training_system()
    weights = {**WEIGHTS, "unvoiced_harmonic": 0.5}
    voiced_batch = _make_batch(
        cfg,
        [[SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["o"], SYMBOL_TO_ID["<eos>"]]],
        [[2, 5, 5, 2]],
        [[1.0] * 14],
        seed=23,
    )

    loss_v, terms_v, _ = system.objective(voiced_batch, teacher_probability=1.0, weights=weights, random_phase=False)
    assert torch.isfinite(loss_v)
    assert float(terms_v["unvoiced_harmonic"].detach()) == 0.0
    assert float(terms_v["unvoiced_harmonic_share"].detach()) == 0.0
    loss_v.backward()
    for p in system.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_unvoiced_harmonic_loss_empty_mask_returns_connected_zero():
    cfg = Config(voices=("spk0",))
    h = torch.randn(1, 4 * cfg.hop, requires_grad=True)
    t = torch.randn(1, 4 * cfg.hop)
    z = unvoiced_harmonic_loss(h, t, torch.zeros(1, 4, dtype=torch.bool), torch.tensor([4]), cfg.hop)
    assert float(z.detach()) == 0.0 and z.requires_grad
    z.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))


def test_stage_b_cli_flags_parse(tmp_path):
    base = _base_cli_args(tmp_path)
    args = parse_args(
        base
        + [
            "--init-same-voices",
            "--freeze-encoder",
            "--dropout", "0.25",
            "--unvoiced-harmonic-weight", "0.3",
            "--duration-weight", "0.5",
            "--pause-weight", "0.5",
            "--stft-weight", "2.0",
            "--mel-weight", "10.0",
            "--no-gan",
            "--batch-frames", "4000",
            "--max-batch", "16",
            "--warmup", "200",
            "--teacher-final", "0.3",
            "--min-learning-rate", "1e-5",
        ]
    )
    assert args.init_same_voices is True
    assert args.freeze_encoder is True
    assert args.dropout == pytest.approx(0.25)
    assert args.unvoiced_harmonic_weight == pytest.approx(0.3)
    assert args.no_gan is True
    assert args.teacher_final == pytest.approx(0.3)

    args_unfrozen = parse_args(base + ["--no-freeze-encoder", "--unvoiced-harmonic-weight", "0.0"])
    assert args_unfrozen.freeze_encoder is False
    assert args_unfrozen.unvoiced_harmonic_weight == 0.0


def test_stage_b_cli_rejects_invalid_weights_and_flag_combinations(tmp_path):
    base = _base_cli_args(tmp_path)
    for bad in (
        ["--unvoiced-harmonic-weight", "-0.1"],
        ["--unvoiced-harmonic-weight", "nan"],
        ["--dropout", "1.0"],
        ["--no-gan", "--gan-ratio", "0.5"],
    ):
        with pytest.raises(SystemExit):
            parse_args(base + bad)

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--train", str(tmp_path / "train.jsonl"),
                "--validation", str(tmp_path / "val.jsonl"),
                "--output", str(tmp_path / "out"),
                "--identity", str(tmp_path / "id.json"),
                "--voices", "spk0",
                "--init-same-voices",
            ]
        )


def test_stage_b_dropout_and_freeze_encoder_helpers():
    c1 = Config(voices=("spk0",), dropout=0.1)
    c2 = Config(voices=("spk0",), dropout=0.25)
    assert added_voices(c1, c2) == []

    system = TrainingSystem(c1)
    updated = set_model_dropout(system.model, 0.25)
    assert updated > 0 and system.model.config.dropout == pytest.approx(0.25)
    frozen = freeze_encoder_modules(system)
    assert frozen > 0
    assert all(not p.requires_grad for p in system.model.encoder.parameters())
    assert any(p.requires_grad for p in system.model.acoustic_stack.parameters())


def test_optimize_step_no_gan_and_frozen_encoder_clips_trainable_only():
    c1 = Config(voices=("spk0",), dropout=0.1)
    system = TrainingSystem(c1)
    freeze_encoder_modules(system)
    critics = Discriminators()
    trainable = [p for p in system.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    c_opt = torch.optim.AdamW(critics.parameters(), lr=1e-4)
    batch = _make_batch(
        c1,
        [[SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["s"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]]],
        [[4, 5, 6, 4]],
        [[0.0] * 4 + [0.0] * 5 + [1.0] * 6 + [0.0] * 4],
        seed=29,
    )
    recipe = {
        **RECIPE,
        "gan_start": 0,
        "gan_ratio": 0.0,
        "weights": {**WEIGHTS, "unvoiced_harmonic": 0.2},
    }
    metrics = optimize_step(system, critics, opt, c_opt, batch, step=10, recipe=recipe)
    assert "discriminator" not in metrics
    assert metrics["unvoiced_harmonic"] > 0.0
    assert "unvoiced_harmonic_share" in metrics


def test_validate_logs_unvoiced_harmonic_metrics_only_when_weighted(tmp_path):
    c1 = Config(voices=("spk0",), dropout=0.1)
    system = TrainingSystem(c1)
    feat_dir = tmp_path / "features" / "val"
    ann_dir = tmp_path / "annotations"
    feat_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    frames = 20
    torch.save(
        {
            "wave": torch.randn(frames * c1.hop) * 0.1,
            "mel": torch.zeros(frames, c1.n_mels),
            "prosody": torch.stack((torch.zeros(frames), torch.ones(frames), torch.zeros(frames)), dim=-1),
        },
        feat_dir / "v0.pt",
    )
    row = {
        "id": "v0",
        "split": "val",
        "speaker": "spk0",
        "text": "测试",
        "text_hash": "hv0",
        "path": "val/v0.pt",
        "frames": frames,
        "tokens": [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["s"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]],
        "stress": [0, 0, 1, 0],
        "durations": [4, 6, 6, 4],
        "acoustic": c1.acoustic_fingerprint,
        "input": annotation_identity(),
        "annotation": "fp_val",
    }
    (ann_dir / "annotations.json").write_text(json.dumps({"complete": True, "fingerprint": "fp_val"}), encoding="utf-8")
    (ann_dir / "val.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    ds = AnnotatedDataset(ann_dir / "val.jsonl", c1)

    val_zero = validate(system, ds, [0], "cpu", WEIGHTS, batch_size=1)
    assert "validation_teacher_forced_unvoiced_harmonic" not in val_zero
    assert "validation_teacher_forced_unvoiced_harmonic_share" not in val_zero

    val_pos = validate(system, ds, [0], "cpu", {**WEIGHTS, "unvoiced_harmonic": 0.25}, batch_size=1)
    assert val_pos["validation_teacher_forced_unvoiced_harmonic"] > 0.0
    assert 0.0 <= val_pos["validation_teacher_forced_unvoiced_harmonic_share"] <= 1.0


def test_default_unvoiced_obstruent_ids_zh_and_en():
    from mili_tts.mili_tts_zh.input_spec import en_input_spec, zh_input_spec
    from mili_tts.mili_tts_zh.losses import EN_VOICELESS_FRICATIVE_AFFRICATES, default_unvoiced_obstruent_ids
    from mili_tts.mili_tts_zh.text import VOICELESS_FRICATIVE_AFFRICATES

    zh_spec = zh_input_spec()
    en_spec = en_input_spec()

    zh_expected = frozenset(zh_spec.symbol_to_id[s] for s in VOICELESS_FRICATIVE_AFFRICATES)
    en_expected = frozenset(en_spec.symbol_to_id[s] for s in EN_VOICELESS_FRICATIVE_AFFRICATES)

    assert default_unvoiced_obstruent_ids(zh_spec) == zh_expected
    assert default_unvoiced_obstruent_ids(en_spec) == en_expected
    assert len(en_expected) == len(EN_VOICELESS_FRICATIVE_AFFRICATES) == 6
    assert en_expected != zh_expected

    cfg = Config(voices=("spk0",))
    zh_sys = TrainingSystem(cfg, input_spec=zh_spec)
    en_sys = TrainingSystem(cfg, input_spec=en_spec)
    assert zh_sys.unvoiced_obstruent_tokens.shape == (len(zh_spec.symbols),)
    assert en_sys.unvoiced_obstruent_tokens.shape == (len(en_spec.symbols),)
    assert frozenset(zh_sys.unvoiced_obstruent_tokens.nonzero(as_tuple=True)[0].tolist()) == zh_expected
    assert frozenset(en_sys.unvoiced_obstruent_tokens.nonzero(as_tuple=True)[0].tolist()) == en_expected


def test_annotated_dataset_pickles_cleanly_under_forkserver_with_populated_cache(tmp_path):
    import pickle
    from mili_tts.mili_tts_zh.data import BucketSampler, make_batch_loader

    c1 = Config(voices=("spk0",))
    feat_dir = tmp_path / "features" / "train"
    ann_dir = tmp_path / "annotations"
    feat_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    frames = 20
    torch.save(
        {
            "wave": torch.randn(frames * c1.hop) * 0.1,
            "mel": torch.zeros(frames, c1.n_mels),
            "prosody": torch.stack((torch.zeros(frames), torch.ones(frames), torch.zeros(frames)), dim=-1),
        },
        feat_dir / "t0.pt",
    )
    row = {
        "id": "t0",
        "split": "train",
        "speaker": "spk0",
        "text": "测试",
        "text_hash": "ht0",
        "path": "train/t0.pt",
        "frames": frames,
        "tokens": [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["s"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]],
        "stress": [0, 0, 1, 0],
        "durations": [4, 6, 6, 4],
        "acoustic": c1.acoustic_fingerprint,
        "input": annotation_identity(),
        "annotation": "fp_train",
    }
    (ann_dir / "annotations.json").write_text(json.dumps({"complete": True, "fingerprint": "fp_train"}), encoding="utf-8")
    (ann_dir / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    ds = AnnotatedDataset(ann_dir / "train.jsonl", c1, cache_max_items=8)
    _ = ds[0]
    assert len(ds._cache) == 1

    restored = pickle.loads(pickle.dumps(ds))
    assert len(restored._cache) == 0

    sampler = BucketSampler(ds.lengths, 100, 4, 0)
    loader = make_batch_loader(ds, sampler, num_steps=1, num_workers=1, pin_memory=False)
    batch = next(iter(loader))
    assert batch["min_frames"] == frames
    assert batch["tokens"].shape[0] >= 1
