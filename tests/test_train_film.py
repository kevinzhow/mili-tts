"""CPU unit and end-to-end tests for `mili-tts-zh train-film` and `.film.gguf` checkpoint export."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mili_tts.mili_tts_zh import add_voice, cli, config as checkpoint
from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.export_film_gguf import (
    export_film_gguf,
    load_film_adapter_from_gguf,
    read_film_gguf,
)
from mili_tts.mili_tts_zh.export_gguf import convert_checkpoint
from mili_tts.mili_tts_zh.film_adapter import FiLMVoiceAdapterV1, MiliTTSV1FiLM, trunk_checksum
from mili_tts.mili_tts_zh.input_spec import zh_en_input_spec, zh_input_spec
from mili_tts.mili_tts_zh.losses import Discriminators, TrainingSystem
from mili_tts.mili_tts_zh.train import TRAINING_FORMAT
from mili_tts.mili_tts_zh.train_film import (
    load_frozen_trunk,
    parse_base_voice_index,
)


def _clean_zh_en_identity() -> dict:
    ident = zh_en_input_spec().identity
    return {
        "layout": ident["layout"],
        "devoice": ident["devoice"],
        "symbols": list(ident["symbols"]),
        "pitch_values": int(ident["pitch_values"]),
        "not_phones": list(ident["not_phones"]),
        "vowels": list(ident["vowels"]),
    }


def _make_tiny_bilingual_trunk(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    torch.manual_seed(11)
    cfg = Config(
        voices=("suqing", "linxi"),
        channels=32,
        heads=2,
        feedforward=64,
        kernel=3,
        encoder_layers=1,
        prosody_layers=1,
        acoustic_layers=1,
        predictor_channels=32,
        phase_noise=(1.0, 1.0),
        dropout=0.0,
    )
    spec = zh_en_input_spec()
    system = TrainingSystem(cfg, input_spec=spec).eval()
    critics = Discriminators().eval()
    clean_input = _clean_zh_en_identity()
    identity = {
        "name": "mili-tts-zh-en-tiny",
        "version": "0.3.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "test"},
        "data": [{"name": "synthetic", "license": "Apache-2.0"}],
    }

    pt_path = tmp_path / "trunk_last.pt"
    torch.save(
        {
            "format": TRAINING_FORMAT,
            "step": 100,
            "config": cfg.to_dict(),
            "input": clean_input,
            "identity": identity,
            "system": {k: v.detach().float().cpu().contiguous() for k, v in system.state_dict().items()},
            "critics": {k: v.detach().float().cpu().contiguous() for k, v in critics.state_dict().items()},
        },
        pt_path,
    )

    st_dir = tmp_path / "trunk_model"
    checkpoint.save(st_dir, system.model, identity, step=100, input_identity_override=clean_input)
    # Strip optional span metadata so config.json stays strictly bilingual
    card = json.loads((st_dir / "config.json").read_text(encoding="utf-8"))
    card["input"] = clean_input
    (st_dir / "config.json").write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    trunk_gguf = tmp_path / "trunk_q8.gguf"
    convert_checkpoint(st_dir, trunk_gguf, weights="q8", compat_zh_layout=True)

    expected_sha = str(trunk_checksum(system.model)["sha256"])
    return pt_path, st_dir, trunk_gguf, expected_sha


def _make_bilingual_dataset(
    ds_root: Path,
    cfg: Config,
    voice: str,
    *,
    input_identity: dict | None = None,
) -> tuple[Path, Path]:
    spec = zh_en_input_spec() if input_identity is None else zh_input_spec()
    ident = _clean_zh_en_identity() if input_identity is None else input_identity
    sym_to_id = spec.symbol_to_id

    ann_dir = ds_root / "annotations"
    feat_dir = ds_root / "features"
    ann_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = "test_ann_fp_001"
    (ann_dir / "annotations.json").write_text(
        json.dumps(
            {
                "complete": True,
                "fingerprint": fingerprint,
                "identity": {"input": ident},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if input_identity is None:
        samples = [
            ("tr_zh_01", "你好", ["<bos>", "n", "i", ",", "h", "ao", "<eos>"], [0, 0, 2, 0, 0, 3, 0], [4, 5, 10, 4, 5, 10, 4]),
            ("tr_en_02", "hello world", ["<bos>", "HH", "AH", "L", "OW", "#1", "W", "ER", "L", "D", "<eos>"], [0, 0, 6, 0, 7, 0, 0, 7, 0, 0, 0], [4, 4, 6, 4, 8, 2, 4, 8, 4, 4, 4]),
            ("va_cs_01", "你好 hello", ["<bos>", "n", "i", "#1", "HH", "AH", "L", "OW", "<eos>"], [0, 0, 3, 0, 0, 6, 0, 7, 0], [4, 5, 8, 2, 4, 6, 4, 8, 4]),
        ]
    else:
        samples = [
            ("tr_zh_only", "你好", ["<bos>", "n", "i", "h", "ao", "<eos>"], [0, 0, 2, 0, 3, 0], [4, 5, 10, 5, 10, 4]),
            ("va_zh_only", "世界", ["<bos>", "sh", "ir", "j", "ie", "<eos>"], [0, 0, 4, 0, 4, 0], [4, 5, 10, 5, 10, 4]),
        ]

    rng = np.random.default_rng(7)
    train_rows, val_rows = [], []
    for utt_id, text, syms, stress, durs in samples:
        frames = int(sum(durs))
        t_samples = frames * cfg.hop
        t_axis = np.linspace(0.0, t_samples / cfg.sample_rate, t_samples, endpoint=False, dtype=np.float32)
        wave = (0.15 * np.sin(2.0 * np.pi * 220.0 * t_axis) + 0.01 * rng.standard_normal(t_samples)).astype(np.float32)
        mel = torch.full((frames, cfg.n_mels), -5.0, dtype=torch.float32)
        prosody = torch.zeros((frames, 3), dtype=torch.float32)
        prosody[:, 0] = 0.05
        prosody[:, 1] = 1.0
        prosody[:, 2] = -4.0
        rel_path = f"{utt_id}.pt"
        torch.save({"mel": mel, "prosody": prosody, "wave": torch.from_numpy(wave)}, feat_dir / rel_path)

        row = {
            "id": utt_id,
            "speaker": voice,
            "text": text,
            "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "path": rel_path,
            "frames": frames,
            "tokens": [sym_to_id[s] for s in syms],
            "stress": list(stress),
            "durations": list(durs),
            "acoustic": cfg.acoustic_fingerprint,
            "annotation": fingerprint,
            "input": ident,
        }
        if utt_id.startswith("tr_"):
            train_rows.append(row)
        else:
            val_rows.append(row)

    train_jsonl = ann_dir / "train.jsonl"
    val_jsonl = ann_dir / "validation.jsonl"
    train_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    val_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows), encoding="utf-8")
    return train_jsonl, val_jsonl


def test_cli_train_film_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["train-film", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--trunk-checkpoint" in out
    assert "--base-voice-index" in out
    assert "--resume" in out
    assert "--export-gguf" in out


def test_train_film_pt_and_safetensors_end_to_end_cpu(tmp_path):
    pt_trunk, st_trunk_dir, trunk_gguf, expected_sha = _make_tiny_bilingual_trunk(tmp_path)
    loaded_pt = load_frozen_trunk(pt_trunk, device="cpu")
    loaded_st = load_frozen_trunk(st_trunk_dir, device="cpu")
    assert loaded_pt.trunk_sha256 == expected_sha
    assert loaded_st.trunk_sha256 == expected_sha
    assert loaded_pt.mel_head is not None
    assert loaded_pt.critics_state is not None
    assert loaded_st.mel_head is None
    assert all(not p.requires_grad for p in loaded_pt.trunk.parameters())
    assert all(not p.requires_grad for p in loaded_st.trunk.parameters())

    train_jsonl, val_jsonl = _make_bilingual_dataset(tmp_path / "ds", loaded_pt.trunk.config, voice="my_voice")

    # 1. Train from .pt trunk on CPU (with GAN enabled on small crops), verify trunk frozen & adapter updates
    run_pt = tmp_path / "run_pt"
    rc = cli.main([
        "train-film",
        "--trunk-checkpoint", str(pt_trunk),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--output", str(run_pt),
        "--voice", "my_voice",
        "--base-voice-index", "-1",
        "--steps", "2",
        "--warmup", "1",
        "--eval-every", "2",
        "--save-every", "2",
        "--log-every", "1",
        "--batch-frames", "200",
        "--max-batch", "2",
        "--encoder-rank", "4",
        "--prosody-rank", "4",
        "--acoustic-rank", "4",
        "--vocoder-rank", "4",
        "--crop-samples", "512",
        "--crops", "1",
        "--gan-scale-every", "1",
        "--device", "cpu",
    ])
    assert rc == 0

    summary_pt = json.loads((run_pt / "train_film_summary.json").read_text(encoding="utf-8"))
    assert summary_pt["frozen_trunk_bit_exact"] is True
    assert summary_pt["frozen_trunk_sha256"] == expected_sha
    assert summary_pt["steps"] == 2
    assert np.isfinite(summary_pt["best_val_tf_mel"])
    assert (run_pt / "last_film.pt").is_file()
    assert (run_pt / "best_film.pt").is_file()
    assert (run_pt / "my_voice_best_film_fp16.safetensors").is_file()

    # Verify adapter weights actually moved away from zero-init
    best_ckpt = torch.load(run_pt / "best_film.pt", map_location="cpu", weights_only=True)
    zero_adapter = FiLMVoiceAdapterV1.for_trunk(
        loaded_pt.trunk, encoder_rank=4, prosody_rank=4, acoustic_rank=4, vocoder_rank=4
    )
    moved_params = [
        k for k in ("token_voice_delta", "frame_voice_delta", "harmonic_bias", "noise_bias", "encoder_films.0.beta")
        if float((best_ckpt["adapter"][k] - zero_adapter.state_dict()[k]).abs().max().item()) > 0.0
    ]
    assert len(moved_params) >= 2, f"expected FiLM parameters to update, got moved={moved_params}"

    # 2. Resume from last_film.pt -> step 3 on CPU
    rc_resume = cli.main([
        "train-film",
        "--trunk-checkpoint", str(pt_trunk),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--output", str(run_pt),
        "--voice", "my_voice",
        "--base-voice-index", "-1",
        "--resume", str(run_pt / "last_film.pt"),
        "--steps", "3",
        "--warmup", "1",
        "--eval-every", "1",
        "--save-every", "1",
        "--batch-frames", "200",
        "--max-batch", "2",
        "--encoder-rank", "4",
        "--prosody-rank", "4",
        "--acoustic-rank", "4",
        "--vocoder-rank", "4",
        "--crop-samples", "512",
        "--crops", "1",
        "--device", "cpu",
    ])
    assert rc_resume == 0
    summary_resumed = json.loads((run_pt / "train_film_summary.json").read_text(encoding="utf-8"))
    assert summary_resumed["steps"] == 3
    assert summary_resumed["frozen_trunk_sha256"] == expected_sha

    # 3. Export best_film.pt to BOTH f16 and q8_0 .film.gguf (Python API + CLI --checkpoint)
    out_q8 = tmp_path / "my_voice_q8_0.film.gguf"
    out_f16 = tmp_path / "my_voice_f16.film.gguf"
    info_q8 = export_film_gguf(
        run_pt / "best_film.pt",
        out_q8,
        license_str="Apache-2.0",
        quant="q8_0",
        film_1d_dtype="f16",
        trunk_gguf=trunk_gguf,
        phase_noise=1.0,
    )
    assert cli.main([
        "export-film-gguf",
        "--checkpoint", str(run_pt / "best_film.pt"),
        "--trunk-gguf", str(trunk_gguf),
        "--license", "Apache-2.0",
        "--quant", "f16",
        "--film-1d-dtype", "f16",
        "--phase-noise", "1.0",
        "--out", str(out_f16),
    ]) == 0

    parsed_q8 = read_film_gguf(out_q8)
    parsed_f16 = read_film_gguf(out_f16)
    assert info_q8["weights"] == "q8_0"
    assert parsed_q8["voice_name"] == "my_voice"
    assert parsed_q8["base_voice_index"] == -1
    assert parsed_f16["weights"] == "f16"
    assert parsed_f16["voice_name"] == "my_voice"

    # 4. Load exported trunk + .film.gguf into MiliTTSV1FiLM and synthesize finite non-silent ZH & EN audio
    for gguf_p in (out_q8, out_f16):
        adapter, bvi, _meta = load_film_adapter_from_gguf(gguf_p, device="cpu")
        wrapper = MiliTTSV1FiLM(loaded_st.trunk, adapter=adapter, base_voice_index=bvi).eval()
        sym_to_id = loaded_st.input_spec.symbol_to_id

        zh_syms = ["<bos>", "n", "i", ",", "h", "ao", "<eos>"]
        zh_tones = [0, 0, 2, 0, 0, 3, 0]
        en_syms = ["<bos>", "HH", "AH", "L", "OW", "<eos>"]
        en_stress = [0, 0, 6, 0, 7, 0]

        for syms, tones in ((zh_syms, zh_tones), (en_syms, en_stress)):
            wave = wrapper.synthesize_tokens([sym_to_id[s] for s in syms], tones, phase_noise=1.0, seed=0)
            assert wave.ndim == 1 and wave.numel() >= loaded_st.trunk.config.hop
            assert torch.isfinite(wave).all()
            assert float(wave.abs().max().item()) > 1e-4

    # 5. Train from safetensors trunk folder with --no-gan and inline --export-gguf
    run_st = tmp_path / "run_st"
    inline_gguf = tmp_path / "inline_q8_0.film.gguf"
    rc_st = cli.main([
        "train-film",
        "--trunk-checkpoint", str(st_trunk_dir),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--output", str(run_st),
        "--voice", "my_voice",
        "--base-voice-index", "suqing",
        "--steps", "2",
        "--warmup", "1",
        "--eval-every", "2",
        "--save-every", "2",
        "--batch-frames", "200",
        "--max-batch", "2",
        "--encoder-rank", "4",
        "--prosody-rank", "4",
        "--acoustic-rank", "4",
        "--vocoder-rank", "4",
        "--no-gan",
        "--device", "cpu",
        "--export-gguf", str(inline_gguf),
        "--trunk-gguf", str(trunk_gguf),
        "--phase-noise", "1.0",
    ])
    assert rc_st == 0
    summary_st = json.loads((run_st / "train_film_summary.json").read_text(encoding="utf-8"))
    assert summary_st["trunk_source_kind"] == "safetensors"
    assert summary_st["base_voice_index"] == 0
    assert summary_st["frozen_trunk_bit_exact"] is True
    assert summary_st["frozen_trunk_sha256"] == expected_sha
    assert inline_gguf.is_file()
    assert read_film_gguf(inline_gguf)["base_voice_index"] == 0


def test_train_film_boundary_validation(tmp_path):
    pt_trunk, st_trunk_dir, _trunk_gguf, _sha = _make_tiny_bilingual_trunk(tmp_path)
    loaded = load_frozen_trunk(st_trunk_dir, device="cpu")

    assert parse_base_voice_index("-1", ("suqing", "linxi")) is None
    assert parse_base_voice_index("mean", ("suqing", "linxi")) is None
    assert parse_base_voice_index("suqing", ("suqing", "linxi")) == 0
    assert parse_base_voice_index("1", ("suqing", "linxi")) == 1
    with pytest.raises(ValueError, match="out of range"):
        parse_base_voice_index("2", ("suqing", "linxi"))
    with pytest.raises(ValueError, match="invalid base_voice_index"):
        parse_base_voice_index("unknown_voice", ("suqing", "linxi"))

    # Mismatched zh-l1-1 dataset against zh-en-l1-1 trunk fails loudly
    zh_train, zh_val = _make_bilingual_dataset(
        tmp_path / "ds_zh",
        loaded.trunk.config,
        voice="my_voice",
        input_identity=zh_input_spec().identity,
    )
    with pytest.raises(ValueError, match="does not match trunk"):
        cli.main([
            "train-film",
            "--trunk-checkpoint", str(pt_trunk),
            "--train", str(zh_train),
            "--validation", str(zh_val),
            "--output", str(tmp_path / "bad_out"),
            "--voice", "my_voice",
            "--steps", "1",
            "--no-gan",
            "--device", "cpu",
        ])


def test_add_voice_runtime_error_guides_to_train_film_and_train(tmp_path):
    ref_wav = tmp_path / "ref_5s.wav"
    sr = 24000
    t = np.linspace(0.0, 5.0, sr * 5, endpoint=False, dtype=np.float32)
    sf.write(str(ref_wav), (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")

    args = add_voice.build_parser().parse_args([
        "--ref-audio", str(ref_wav),
        "--voice", "new_voice",
        "--out-dir", str(tmp_path / "av_out"),
    ])
    with pytest.raises(RuntimeError) as exc:
        add_voice.run_add_voice(args)
    msg = str(exc.value)
    assert "mili-tts-zh train-film" in msg
    assert "mili-tts-zh train" in msg
