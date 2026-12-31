"""Checkpoint settings and reading/writing for mili-tts.

Uses layout-compatible checkpoint metadata (model='chibi-tts', format=1) so exported GGUFs load
unmodified in chibi-runtime, with zh-l1-1 and en-l1-1 input specs, power-of-2 vocoder FFT invariants
enforced at construction, and harmonic_limit=0.47 (11.28 kHz at 24 kHz).
"""
import math
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .input_spec import resolve_input_spec
from .text import identity as input_identity

# Wire-format compatibility keys so exported checkpoints and GGUFs load unmodified in chibi-runtime.
FORMAT = 1
MODEL = "chibi-tts"
REPOSITORY = "https://github.com/kevinzhow/mili-tts"
IDENTITY = ("name", "version", "license", "source", "data")


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_optional_profile(
    hz: tuple[float, ...],
    vals: tuple[float, ...],
    hz_name: str,
    val_name: str,
    *,
    require_non_negative: bool,
    max_abs_val: float | None = None,
) -> None:
    if not hz and not vals:
        return
    if not hz or not vals:
        raise ValueError(f"{hz_name} and {val_name} must be provided together")
    if len(hz) < 2:
        raise ValueError(f"{hz_name} needs at least 2 knots, got {len(hz)}")
    if len(hz) != len(vals):
        raise ValueError(f"{hz_name} has {len(hz)} knots but {val_name} has {len(vals)}")
    for i, f in enumerate(hz):
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"{hz_name}[{i}] must be finite and >= 0, got {f}")
        if i > 0 and f <= hz[i - 1]:
            raise ValueError(f"{hz_name} must be strictly increasing at index {i}: {f} <= {hz[i - 1]}")
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            raise ValueError(f"{val_name}[{i}] must be finite, got {v}")
        if require_non_negative and v < 0.0:
            raise ValueError(f"{val_name}[{i}] must be >= 0, got {v}")
        if max_abs_val is not None and abs(v) > max_abs_val:
            raise ValueError(f"{val_name}[{i}] magnitude {v} exceeds +/-{max_abs_val}")


OPTIONAL_PROFILE_FIELDS = (
    "phase_noise_profile_hz",
    "phase_noise_profile_val",
    "ola_gain_profile_hz",
    "ola_gain_profile_db",
)


@dataclass(frozen=True)
class Config:
    voices: tuple[str, ...]
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 1100.0
    edge_lead: float = 0.15
    edge_trail: float = 0.25
    edge_threshold_db: float = 40.0
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    phase_noise: tuple[float, ...] = ()
    phase_noise_start: float = 500.0
    phase_noise_full: float = 2000.0
    phase_noise_smooth: int = 2
    phase_noise_profile_hz: tuple[float, ...] = ()
    phase_noise_profile_val: tuple[float, ...] = ()
    ola_gain_profile_hz: tuple[float, ...] = ()
    ola_gain_profile_db: tuple[float, ...] = ()
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        object.__setattr__(self, "voices", tuple(self.voices))
        object.__setattr__(
            self,
            "phase_noise",
            tuple(float(v) for v in self.phase_noise) or (0.0,) * len(self.voices),
        )
        for field_name in OPTIONAL_PROFILE_FIELDS:
            object.__setattr__(self, field_name, tuple(float(v) for v in getattr(self, field_name)))
        if not self.voices or len(set(self.voices)) != len(self.voices):
            raise ValueError("voice names must be unique and there must be at least one")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        # chibi-runtime crates/tts/src/fft.rs requires power-of-2 FFT sizes.
        for name, val in (("n_fft", self.n_fft), ("synth_fft", self.synth_fft), ("noise_fft", self.noise_fft)):
            if not _is_power_of_two(val):
                raise ValueError(f"{name}={val} must be a power of 2 for chibi-runtime fft.rs compatibility")
        for fft, hop in ((self.synth_fft, self.synth_hop), (self.noise_fft, self.noise_hop)):
            if fft != 4 * hop or self.hop % hop:
                raise ValueError("synthesis windows need 4x overlap and a hop dividing the acoustic hop")
        if self.cep_causal + self.cep_anti >= self.synth_fft // 2 or self.noise_cep >= self.noise_fft // 2:
            raise ValueError("cepstrum orders must be well below half the synthesis FFT size")
        if min(self.encoder_layers, self.prosody_layers, self.acoustic_layers, self.kernel) < 1 or not self.kernel % 2:
            raise ValueError("layer counts must be positive and the kernel odd")
        if min(self.mel_scale, self.energy_scale) <= 0 or not 0 < self.harmonic_limit < 0.5:
            raise ValueError("invalid normalization scale or harmonic limit")
        if len(self.phase_noise) != len(self.voices) or min(self.phase_noise) < 0:
            raise ValueError("phase_noise needs one non-negative value per voice")
        if not 0 <= self.phase_noise_start < self.phase_noise_full or self.phase_noise_smooth < 0:
            raise ValueError("phase noise needs 0 <= start < full and a non-negative smoothing")
        _validate_optional_profile(
            self.phase_noise_profile_hz,
            self.phase_noise_profile_val,
            "phase_noise_profile_hz",
            "phase_noise_profile_val",
            require_non_negative=True,
        )
        _validate_optional_profile(
            self.ola_gain_profile_hz,
            self.ola_gain_profile_db,
            "ola_gain_profile_hz",
            "ola_gain_profile_db",
            require_non_negative=False,
            max_abs_val=60.0,
        )
        if len(self.voices) > 1 and (self.phase_noise_profile_hz or self.ola_gain_profile_hz):
            raise ValueError(
                "global phase_noise_profile_* and ola_gain_profile_* are only supported for single-voice configs"
            )

    def to_dict(self):
        value = asdict(self)
        out = {**value, "voices": list(self.voices), "phase_noise": list(self.phase_noise)}
        for field_name in OPTIONAL_PROFILE_FIELDS:
            vals = getattr(self, field_name)
            if vals:
                out[field_name] = list(vals)
            else:
                out.pop(field_name, None)
        return out

    @classmethod
    def from_dict(cls, value):
        names = {f.name for f in fields(cls)}
        required = names - set(OPTIONAL_PROFILE_FIELDS)
        missing, extra = required - set(value), set(value) - names
        if missing or extra:
            raise ValueError(f"configuration fields missing {sorted(missing)}, unknown {sorted(extra)}")
        return cls(**value)

    @property
    def acoustic_config(self):
        keys = (
            "sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max",
            "edge_lead", "edge_trail", "edge_threshold_db",
        )
        return {
            **{key: getattr(self, key) for key in keys},
            "feature_version": 3,
            "f0_estimator": "fcpe",
            "pitch_reference_hz": 200,
            "log_floor": 1e-5,
        }

    @property
    def acoustic_fingerprint(self):
        return digest(self.acoustic_config)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source():
    commit = os.environ.get("MILI_TTS_COMMIT")
    if commit is None:
        here = Path(__file__).resolve().parent

        def run(*arguments):
            return subprocess.run(
                ["git", *arguments], cwd=here, capture_output=True, text=True, check=True
            ).stdout.strip()

        try:
            commit = run("rev-parse", "HEAD") + ("+modified" if run("status", "--porcelain", "--", ".") else "")
        except (OSError, subprocess.CalledProcessError):
            commit = "mili-tts-zh-local"
    return {"repository": REPOSITORY, "commit": commit}


def check_identity(identity):
    missing = [key for key in IDENTITY if not identity.get(key)]
    if missing:
        raise ValueError(f"a checkpoint needs {', '.join(missing)}")
    if not isinstance(identity["data"], list) or not all(isinstance(d, dict) for d in identity["data"]):
        raise ValueError("data is a list of credits, one object each")


def save(folder, model, identity, step, input_identity_override=None):
    from safetensors.torch import save_file

    check_identity(identity)
    if input_identity_override is not None:
        if not isinstance(input_identity_override, dict):
            raise ValueError("input_identity_override must be a valid input identity dict")
        card_input = resolve_input_spec(input_identity_override).identity
    elif getattr(model, "input_spec", None) is not None:
        card_input = model.input_spec.identity
    else:
        card_input = input_identity()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = {name: tensor.detach().float().cpu().contiguous() for name, tensor in model.state_dict().items()}
    temporary = folder / "model.safetensors.tmp"
    save_file(weights, str(temporary))
    os.replace(temporary, folder / "model.safetensors")
    card = {
        "format": FORMAT,
        "model": MODEL,
        **{key: identity[key] for key in IDENTITY},
        "step": int(step),
        "input": card_input,
        **model.config.to_dict(),
    }
    temporary = folder / "config.json.tmp"
    temporary.write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, folder / "config.json")


def read(folder):
    path = Path(folder) / "config.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    if card.get("format") != FORMAT or card.get("model") != MODEL:
        raise ValueError(f"{path} is not a {MODEL} checkpoint of format {FORMAT}")
    if not isinstance(card.get("input"), dict):
        raise ValueError(f"{path} is missing a valid input identity")
    resolve_input_spec(card["input"])
    check_identity(card)
    names = {f.name for f in fields(Config)}
    unknown = set(card) - names - {"format", "model", "step", "input", *IDENTITY}
    if unknown:
        raise ValueError(f"{path} has keys this version does not know: {sorted(unknown)}")
    config = Config.from_dict({key: value for key, value in card.items() if key in names})
    return config, {key: value for key, value in card.items() if key not in names}


def load(folder):
    from safetensors.torch import load_file

    config, card = read(folder)
    return config, card, load_file(str(Path(folder) / "model.safetensors"))
