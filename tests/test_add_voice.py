"""Unit and end-to-end smoke tests for two-track `mili-tts-zh add-voice` CLI."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mili_tts.mili_tts_zh import cli, config as checkpoint, export_gguf
from mili_tts.mili_tts_zh.add_voice import (
    ALLOWED_COMMERCIAL_LICENSES,
    build_balanced_prompt_set,
    main as add_voice_main,
    select_f0_nearest_anchors,
    validate_commercial_license,
)
from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.model import MiliTTS


def _write_test_wav(path: Path, sr: int = 44100, duration_s: float = 5.0, stereo: bool = False) -> None:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 240.0 * t).astype(np.float32)
    if stereo:
        wave = np.stack([wave, wave * 0.8], axis=-1)
    sf.write(str(path), wave, sr, subtype="PCM_16")


def _write_tiny_checkpoint(ckpt_dir: Path, voices=("spk_low", "spk_mid", "spk_high")) -> None:
    cfg = Config(
        voices=voices,
        channels=32,
        heads=2,
        feedforward=64,
        kernel=3,
        encoder_layers=1,
        prosody_layers=1,
        acoustic_layers=1,
        predictor_channels=32,
    )
    model = MiliTTS(cfg).eval()
    identity = {
        "name": "tiny-zh-base",
        "version": "0.1.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/kevinzhow/mili-tts", "commit": "test"},
        "data": [{"name": "synthetic", "license": "CC0-1.0"}],
    }
    checkpoint.save(ckpt_dir, model, identity, step=10)


def test_cli_add_voice_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["add-voice", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--ref-audio" in out
    assert "--studio-manifest" in out
    assert "--dry-run" in out


@pytest.mark.parametrize("lic", sorted(ALLOWED_COMMERCIAL_LICENSES))
def test_commercial_license_allowlist_accepts_valid(lic):
    assert validate_commercial_license(lic) in ALLOWED_COMMERCIAL_LICENSES
    assert validate_commercial_license(lic.lower()) in ALLOWED_COMMERCIAL_LICENSES


@pytest.mark.parametrize("bad_lic", ["CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0", "AGPL-3.0", "non-commercial", "research-only", "MIT-NC", ""])
def test_commercial_license_allowlist_rejects_non_commercial(bad_lic):
    with pytest.raises(ValueError):
        validate_commercial_license(bad_lic)


def test_balanced_prompt_set_covers_all_16_tone_bigrams():
    prompts = build_balanced_prompt_set(700)
    assert len(prompts) == 700
    bigrams = {p["tone_bigram"] for p in prompts}
    assert len(bigrams) == 16
    counts = {b: sum(1 for p in prompts if p["tone_bigram"] == b) for b in bigrams}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_select_f0_nearest_anchors_in_semitones():
    base_f0 = {"male_a": 110.0, "male_b": 135.0, "alto_a": 195.0, "soprano_a": 270.0, "soprano_b": 295.0}
    anchors = select_f0_nearest_anchors(base_f0, target_f0_hz=280.0, top_k=2)
    assert anchors == ["soprano_a", "soprano_b"]


def test_track_a_dry_run_and_license_rejection(tmp_path):
    ref_wav = tmp_path / "ref_10s.wav"
    _write_test_wav(ref_wav, sr=24000, duration_s=10.0)
    ckpt_dir = tmp_path / "single_voice_base"
    _write_tiny_checkpoint(ckpt_dir, voices=("base_zh",))
    f0_json = tmp_path / "base_f0.json"
    f0_json.write_text(json.dumps({"base_zh": 280.0}), encoding="utf-8")

    # Non-commercial teacher license must be rejected cleanly
    rc_bad = add_voice_main([
        "--ref-audio", str(ref_wav),
        "--voice", "new_zh",
        "--out-dir", str(tmp_path / "bad_out"),
        "--teacher-license", "CC-BY-NC-4.0",
        "--dry-run",
    ])
    assert rc_bad == 2

    # Valid Track A dry-run succeeds, writes plan.json + 700-sentence prompts.jsonl, enables critic warmup
    out_dir = tmp_path / "track_a_out"
    rc = add_voice_main([
        "--ref-audio", str(ref_wav),
        "--voice", "new_zh",
        "--out-dir", str(out_dir),
        "--base-checkpoint", str(ckpt_dir),
        "--base-f0-json", str(f0_json),
        "--target-f0-hz", "275.0",
        "--dry-run",
    ])
    assert rc == 0
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["track"] == "track_a_ref_audio"
    assert plan["license"] == "Apache-2.0"
    assert plan["teacher_x_vector_only"] is True
    assert plan["n_prompts_or_clips"] == 700
    assert plan["critic_warmup_steps"] == 500
    assert plan["anchor_speakers"] == ["base_zh"]
    assert len((out_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines()) == 700


def test_track_b_end_to_end_smoke_ingest_tone_gate_anchor_and_gguf(tmp_path):
    # Create two studio clips (44.1 kHz stereo -> resampled to 24 kHz mono): one clean, one tone-inverted mutant
    wav_clean = tmp_path / "studio_clean.wav"
    wav_mutant = tmp_path / "studio_mutant.wav"
    _write_test_wav(wav_clean, sr=44100, duration_s=1.0, stereo=True)
    _write_test_wav(wav_mutant, sr=44100, duration_s=1.0, stereo=True)

    # Synthetic 10-syllable clean contour + 2-syllable T2->T4 / T4->T2 mutant contour
    base_hz = 260.0
    def make_f0(curves):
        parts = [np.zeros(4, dtype=np.float32)]
        syms, tones, durs = ["<bos>"], [0], [4]
        for tone, st in curves:
            syms.extend(["m", "a"])
            tones.extend([0, tone])
            durs.extend([3, len(st)])
            parts.append(np.zeros(3, dtype=np.float32))
            parts.append((base_hz * (2.0 ** (np.asarray(st, dtype=np.float32) / 12.0))).astype(np.float32))
        syms.append("<eos>")
        tones.append(0)
        durs.append(4)
        parts.append(np.zeros(4, dtype=np.float32))
        return " ".join(syms), tones, durs, np.concatenate(parts).tolist()

    clean_curves = [
        (1, np.full(12, 2.5)),
        (2, np.linspace(-2.0, 2.5, 12)),
        (3, np.full(12, -3.0)),
        (4, np.linspace(3.0, -2.5, 12)),
        (1, np.full(12, 2.0)),
        (4, np.linspace(2.8, -2.2, 12)),
    ]
    mutant_curves = [
        (1, np.full(12, 2.5)),
        (2, np.linspace(3.5, -3.0, 12)),   # inverted T2 (falling!)
        (4, np.linspace(-2.5, 3.5, 12)),   # inverted T4 (rising!)
        (3, np.full(12, -3.0)),
    ]
    s_c, t_c, d_c, f0_c = make_f0(clean_curves)
    s_m, t_m, d_m, f0_m = make_f0(mutant_curves)

    manifest = tmp_path / "studio.jsonl"
    manifest.write_text(
        json.dumps({"id": "clip_clean", "wav": str(wav_clean), "text": "测试一", "license": "CC-BY-4.0", "symbols": s_c, "tones": t_c, "durations": d_c, "f0_hz": f0_c}) + "\n"
        + json.dumps({"id": "clip_mutant", "wav": str(wav_mutant), "text": "测试二", "license": "Apache-2.0", "symbols": s_m, "tones": t_m, "durations": d_m, "f0_hz": f0_m}) + "\n",
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "base_multi"
    _write_tiny_checkpoint(ckpt_dir, voices=("spk_low", "spk_mid", "spk_high"))
    f0_json = tmp_path / "base_f0.json"
    f0_json.write_text(json.dumps({"spk_low": 120.0, "spk_mid": 195.0, "spk_high": 270.0}), encoding="utf-8")

    out_dir = tmp_path / "track_b_out"
    rc = add_voice_main([
        "--studio-manifest", str(manifest),
        "--voice", "spk_high",
        "--out-dir", str(out_dir),
        "--base-checkpoint", str(ckpt_dir),
        "--base-f0-json", str(f0_json),
        "--weights", "q8",
        "--phase-noise", "0.4",
        "--skip-train",
    ])
    assert rc == 0

    ingest = json.loads((out_dir / "ingest_summary.json").read_text(encoding="utf-8"))
    assert ingest["total"] == 2
    assert ingest["accepted"] == 1
    assert ingest["rejected"] == 1
    assert ingest["accepted_rows"][0]["id"] == "clip_clean"
    assert ingest["rejected_rows"][0]["id"] == "clip_mutant"
    assert ingest["rejected_rows"][0]["reasons"][0].startswith("tone_inversion:")

    # Verify resampled 24 kHz WAV
    resampled_wav, resampled_sr = sf.read(ingest["accepted_rows"][0]["wav_24k"], dtype="float32")
    assert resampled_sr == 24000
    assert resampled_wav.ndim == 1
    assert abs(float(np.max(np.abs(resampled_wav))) - 0.95) < 0.02

    # Verify exported standalone Q8_0 GGUF
    gguf_path = out_dir / "spk_high_q8.gguf"
    assert gguf_path.exists()
    keys, tensors = export_gguf.read_gguf(gguf_path)
    assert keys["chibi-tts.voices"] == ["spk_high"]
    assert keys["chibi.weights"] == "q8"
    assert pytest.approx(keys["chibi-tts.phase_noise"], abs=1e-4) == [0.4]
    assert len(tensors) > 0
