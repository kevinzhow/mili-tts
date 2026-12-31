from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import infer as v1_infer
from .model import MiliTTS, UtteranceTooLong, cepstrum_response, length_mask, pulse_train, rotary_table


DEFAULT_HARMONIC_OUT_DIM = 80 + 16 + 2
DEFAULT_NOISE_OUT_DIM = 32 + 4


@dataclass(frozen=True)
class FiLMV1Config:
    channels: int = 192
    predictor_channels: int = 128
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    harmonic_out_dim: int = DEFAULT_HARMONIC_OUT_DIM
    noise_out_dim: int = DEFAULT_NOISE_OUT_DIM
    encoder_rank: int = 16
    prosody_rank: int = 24
    acoustic_rank: int = 24
    vocoder_rank: int = 24

    def __post_init__(self) -> None:
        positive = (
            ("channels", self.channels),
            ("predictor_channels", self.predictor_channels),
            ("encoder_layers", self.encoder_layers),
            ("prosody_layers", self.prosody_layers),
            ("acoustic_layers", self.acoustic_layers),
            ("harmonic_out_dim", self.harmonic_out_dim),
            ("noise_out_dim", self.noise_out_dim),
        )
        for name, val in positive:
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        ranks = (
            ("encoder_rank", self.encoder_rank),
            ("prosody_rank", self.prosody_rank),
            ("acoustic_rank", self.acoustic_rank),
            ("vocoder_rank", self.vocoder_rank),
        )
        for name, val in ranks:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FiLMV1Config":
        return cls(**data)


class FiLMAffine(nn.Module):
    """Zero-initialized affine modulation: y = x * (1 + gamma) + beta."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + self.gamma) + self.beta


class LowRankResidual(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(max(in_dim, 1)))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class FiLMVoiceAdapterV1(nn.Module):
    def __init__(self, config: FiLMV1Config | None = None):
        super().__init__()
        self.config = c = config or FiLMV1Config()

        self.token_voice_delta = nn.Parameter(torch.zeros(c.channels))
        self.frame_voice_delta = nn.Parameter(torch.zeros(c.channels))

        self.encoder_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.encoder_layers))
        self.encoder_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.encoder_rank) for _ in range(c.encoder_layers))
            if c.encoder_rank > 0
            else None
        )

        self.duration_film = FiLMAffine(c.predictor_channels)
        self.duration_bias = nn.Parameter(torch.zeros(2))

        self.prosody_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.prosody_layers))
        self.prosody_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.prosody_rank) for _ in range(c.prosody_layers))
            if c.prosody_rank > 0
            else None
        )
        self.prosody_out_film = FiLMAffine(c.channels)
        self.prosody_head_bias = nn.Parameter(torch.zeros(3))
        self.prosody_proj_film = FiLMAffine(c.channels)

        self.acoustic_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.acoustic_layers))
        self.acoustic_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.acoustic_rank) for _ in range(c.acoustic_layers))
            if c.acoustic_rank > 0
            else None
        )
        self.acoustic_out_film = FiLMAffine(c.channels)

        self.vocoder_in_film = FiLMAffine(c.channels)
        self.harmonic_lr = LowRankResidual(c.channels, c.harmonic_out_dim, c.vocoder_rank) if c.vocoder_rank > 0 else None
        self.harmonic_bias = nn.Parameter(torch.zeros(c.harmonic_out_dim))
        self.noise_lr = LowRankResidual(c.channels, c.noise_out_dim, c.vocoder_rank) if c.vocoder_rank > 0 else None
        self.noise_bias = nn.Parameter(torch.zeros(c.noise_out_dim))

    @classmethod
    def for_trunk(cls, trunk: MiliTTS, **overrides) -> "FiLMVoiceAdapterV1":
        c = trunk.config
        h_dim = int(trunk.vocoder.harmonic.out_features)
        n_dim = int(trunk.vocoder.noise.out_features)
        cfg = FiLMV1Config(
            channels=c.channels,
            predictor_channels=c.predictor_channels,
            encoder_layers=c.encoder_layers,
            prosody_layers=c.prosody_layers,
            acoustic_layers=c.acoustic_layers,
            harmonic_out_dim=h_dim,
            noise_out_dim=n_dim,
            **overrides,
        )
        return cls(cfg)

    def param_summary(self) -> dict[str, int | float]:
        total = sum(p.numel() for p in self.parameters())
        film_only = sum(p.numel() for n, p in self.named_parameters() if "_lr." not in n)
        q8_bytes = 0
        for p in self.parameters():
            if p.ndim >= 2:
                if p.numel() % 32 == 0:
                    q8_bytes += (p.numel() // 32) * 34
                else:
                    q8_bytes += p.numel() * 2
            else:
                q8_bytes += p.numel() * 4
        return {
            "total_params": total,
            "film_only_params": film_only,
            "low_rank_params": total - film_only,
            "fp16_bytes": total * 2,
            "fp16_kb": round(total * 2 / 1024.0, 2),
            "q8_0_est_bytes": q8_bytes,
            "q8_0_est_kb": round(q8_bytes / 1024.0, 2),
        }

    def save(self, folder: Path | str, voice_name: str, extra_meta: dict | None = None) -> Path:
        from safetensors.torch import save_file

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        weights_path = folder / f"{voice_name}_film_fp16.safetensors"
        weights = {k: v.detach().to(dtype=torch.float16).cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(weights, str(weights_path))
        meta = {
            "voice": voice_name,
            "adapter_config": self.config.to_dict(),
            "param_summary": self.param_summary(),
            "fp16_file_bytes": weights_path.stat().st_size,
            **(extra_meta or {}),
        }
        (folder / f"{voice_name}_film_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return weights_path

    @classmethod
    def load(cls, folder: Path | str, voice_name: str, device: str = "cpu") -> "FiLMVoiceAdapterV1":
        from safetensors.torch import load_file

        folder = Path(folder)
        meta = json.loads((folder / f"{voice_name}_film_meta.json").read_text(encoding="utf-8"))
        adapter = cls(FiLMV1Config.from_dict(meta["adapter_config"]))
        state = load_file(str(folder / f"{voice_name}_film_fp16.safetensors"))
        adapter.load_state_dict({k: v.float() for k, v in state.items()})
        return adapter.to(device)


def trunk_checksum(trunk: MiliTTS) -> dict[str, str | float | int]:
    """Bit-exact checksum and double-precision parameter sum of the frozen trunk."""
    h = hashlib.sha256()
    dsum = 0.0
    n_tensors = 0
    state = trunk.state_dict()
    for k in sorted(state.keys()):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
        dsum += float(t.double().sum().item())
        n_tensors += 1
    return {"sha256": h.hexdigest(), "double_sum": dsum, "n_tensors": n_tensors}


def _run_stack_with_film(stack, x, mask, films=None, low_ranks=None, out_film=None):
    table = rotary_table(x.shape[1], stack.width, x.device)
    keep = mask[..., None]
    for idx, block in enumerate(stack.blocks):
        if films is not None:
            x = films[idx](x) * keep
        if low_ranks is not None:
            x = (x + low_ranks[idx](x)) * keep
        x = block(x, mask, table)
    x = stack.norm(x)
    if out_film is not None:
        x = out_film(x)
    return x * keep


def _run_duration_with_film(predictor, x, mask, adapter: FiLMVoiceAdapterV1 | None):
    h = predictor.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
    h = predictor.drop(predictor.norm1(F.gelu(h))) * mask[..., None]
    if adapter is not None:
        h = adapter.duration_film(h) * mask[..., None]
    h = predictor.conv2(h.transpose(1, 2)).transpose(1, 2)
    h = predictor.drop(predictor.norm2(F.gelu(h)))
    out = predictor.out(h)
    if adapter is not None:
        out = out + adapter.duration_bias
    return out * mask[..., None]


class MiliTTSV1FiLM(nn.Module):
    def __init__(self, trunk: MiliTTS, adapter: FiLMVoiceAdapterV1 | None = None, base_voice_index: int | None = 0):
        super().__init__()
        if base_voice_index is not None:
            if isinstance(base_voice_index, bool) or not isinstance(base_voice_index, int):
                raise ValueError(f"base_voice_index must be an int or None, got {base_voice_index!r}")
            if not 0 <= base_voice_index < len(trunk.config.voices):
                raise ValueError(
                    f"base_voice_index {base_voice_index} out of range for trunk with {len(trunk.config.voices)} voices"
                )
        self.trunk = trunk
        self.config = trunk.config
        self.adapter = adapter
        self.base_voice_index = base_voice_index

    def freeze_trunk(self) -> None:
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.trunk.eval()

    def _base_token_voice(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.base_voice_index is None:
            v = self.trunk.voices.weight.mean(dim=0, keepdim=True).expand(batch_size, -1)
        else:
            idx = torch.full((batch_size,), self.base_voice_index, dtype=torch.long, device=device)
            v = self.trunk.voices(idx)
        return v.to(dtype=dtype)

    def _base_frame_voice(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.base_voice_index is None:
            v = self.trunk.frame_voices.weight.mean(dim=0, keepdim=True).expand(batch_size, -1)
        else:
            idx = torch.full((batch_size,), self.base_voice_index, dtype=torch.long, device=device)
            v = self.trunk.frame_voices(idx)
        return v.to(dtype=dtype)

    def encode(self, tokens: torch.Tensor, stress: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.trunk
        mask = length_mask(lengths, tokens.shape[1])
        tok_e = m.tokens(tokens) + m.stress(stress)
        v_emb = self._base_token_voice(tokens.shape[0], tokens.device, tok_e.dtype)
        if self.adapter is not None:
            v_emb = v_emb + self.adapter.token_voice_delta[None, :].to(v_emb.dtype)
        x = (tok_e + v_emb[:, None]) * mask[..., None]
        if self.adapter is None:
            return m.encoder(x, mask), mask
        return _run_stack_with_film(m.encoder, x, mask, films=self.adapter.encoder_films, low_ranks=self.adapter.encoder_lr), mask

    def duration_logits(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return _run_duration_with_film(self.trunk.duration, hidden, mask, self.adapter).float()

    def predict_durations(self, hidden: torch.Tensor, mask: torch.Tensor, tokens: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
        m = self.trunk
        output = self.duration_logits(hidden, mask)
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        present = m.phone_tokens[tokens] | m.edge_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    def expand(self, hidden: torch.Tensor, durations: torch.Tensor, token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.trunk
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()):
            raise ValueError("utterance has no frames")
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        v_emb = self._base_frame_voice(hidden.shape[0], hidden.device, hidden.dtype)
        if self.adapter is not None:
            v_emb = v_emb + self.adapter.frame_voice_delta[None, :].to(v_emb.dtype)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(features) + v_emb[:, None]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames: torch.Tensor, frame_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.trunk
        if self.adapter is None:
            return m.predict_prosody(frames, frame_mask)
        hidden = _run_stack_with_film(
            m.prosody_stack,
            frames,
            frame_mask,
            films=self.adapter.prosody_films,
            low_ranks=self.adapter.prosody_lr,
            out_film=self.adapter.prosody_out_film,
        )
        pred = (m.prosody_head(hidden) + self.adapter.prosody_head_bias.to(hidden.dtype)) * frame_mask[..., None]
        return hidden, pred

    def decode(self, prosody_hidden: torch.Tensor, condition: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        m = self.trunk
        x = (prosody_hidden + m.prosody_projection(condition)) * frame_mask[..., None]
        if self.adapter is None:
            return m.acoustic_stack(x, frame_mask)
        x = self.adapter.prosody_proj_film(x) * frame_mask[..., None]
        return _run_stack_with_film(
            m.acoustic_stack,
            x,
            frame_mask,
            films=self.adapter.acoustic_films,
            low_ranks=self.adapter.acoustic_lr,
            out_film=self.adapter.acoustic_out_film,
        )

    def vocode(
        self,
        hidden: torch.Tensor,
        f0: torch.Tensor,
        lengths: torch.Tensor,
        noise=None,
        phase=None,
        harmonic_phase=None,
        harmonic_gain=None,
        return_components: bool = False,
    ):
        voc = self.trunk.vocoder
        c = voc.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden_f = hidden.float()
            if self.adapter is not None:
                hidden_f = self.adapter.vocoder_in_film(hidden_f)
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            h = voc.harmonic(hidden_f)
            n = voc.noise(hidden_f)
            if self.adapter is not None:
                if self.adapter.harmonic_lr is not None:
                    h = h + self.adapter.harmonic_lr(hidden_f)
                h = h + self.adapter.harmonic_bias
                if self.adapter.noise_lr is not None:
                    n = n + self.adapter.noise_lr(hidden_f)
                n = n + self.adapter.noise_bias

            split = c.cep_causal + c.cep_anti
            sub = voc._subframes(frames, lengths, voc.harmonic_steps)
            here, following = sub // voc.harmonic_steps, torch.minimum((sub + 1) // voc.harmonic_steps, last)
            causal = 0.5 * (voc._take(h[..., : c.cep_causal], here) + voc._take(h[..., : c.cep_causal], following)) * voc.causal_lifter
            anti = 0.5 * (voc._take(h[..., c.cep_causal : split], here) + voc._take(h[..., c.cep_causal : split], following)) * voc.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            if harmonic_phase is not None:
                harmonic_response = harmonic_response * torch.polar(torch.ones_like(harmonic_phase), harmonic_phase.float())
            if harmonic_gain is not None:
                harmonic_response = harmonic_response * harmonic_gain.to(harmonic_response.real.dtype)

            sub_n = voc._subframes(frames, lengths, voc.noise_steps)
            shape = voc._take(n[..., : c.noise_cep], sub_n // voc.noise_steps) * voc.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep :].flatten(1).gather(1, sub_n)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)

            f0_f = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0_f, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden_f.shape[0], samples, device=hidden_f.device)
            harmonic_wave = voc._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, voc.synth_window)
            noise_wave = voc._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, voc.noise_window)
            wave = (harmonic_wave + noise_wave) * audible
            if return_components:
                return wave, harmonic_wave * audible, noise_wave * audible
            return wave

    def _effective_phase_config(
        self,
        phase_noise_start_hz: float | None = None,
        phase_noise_full_hz: float | None = None,
        phase_noise_smooth: int | None = None,
    ):
        c = self.config
        if phase_noise_start_hz is None and phase_noise_full_hz is None and phase_noise_smooth is None:
            return c
        return replace(
            c,
            phase_noise_start=c.phase_noise_start if phase_noise_start_hz is None else float(phase_noise_start_hz),
            phase_noise_full=c.phase_noise_full if phase_noise_full_hz is None else float(phase_noise_full_hz),
            phase_noise_smooth=c.phase_noise_smooth if phase_noise_smooth is None else int(phase_noise_smooth),
        )

    @torch.inference_mode()
    def synthesize(
        self,
        ids: torch.Tensor,
        stress: torch.Tensor,
        lengths: torch.Tensor,
        *,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        seed: int = 0,
        pitch_range: float = 1.0,
        fixed_durations: torch.Tensor | None = None,
        phase_noise: float | None = None,
        phase_noise_start_hz: float | None = None,
        phase_noise_full_hz: float | None = None,
        phase_noise_smooth: int | None = None,
        fade_edges: bool = True,
        voiced_f0_gate: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        """Stage-by-stage synthesis matching infer.py & Rust chibi_tts_flutter by default.

        When `fade_edges=True` and `voiced_f0_gate=False`, matches `infer.synthesize(trunk, ...)` exactly
        (`f0 = trunk.frequency(prosody[..., 0] + pitch_shift)` and edge fade applied).
        Set `voiced_f0_gate=True, fade_edges=False` for legacy `film_v1_adapter.py` behavior.
        """
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        c = self.config
        phase_cfg = self._effective_phase_config(phase_noise_start_hz, phase_noise_full_hz, phase_noise_smooth)

        out: dict[str, torch.Tensor | None] = {}
        out["hidden"], mask = self.encode(ids, stress, lengths)
        if fixed_durations is None:
            out["durations"] = self.predict_durations(out["hidden"], mask, ids, speed=speed)
        elif fixed_durations.shape != ids.shape:
            raise ValueError("durations must give frames for every token")
        else:
            out["durations"] = fixed_durations.to(ids.device) * mask
        out["frames"], frame_mask, out["frame_lengths"] = self.expand(out["hidden"], out["durations"], mask)

        phid, pred = self.predict_prosody(out["frames"], frame_mask)
        ends = out["durations"].cumsum(1)
        frame_idx = torch.arange(out["frames"].shape[1], device=ids.device)[None].expand(ids.shape[0], -1).contiguous()
        owner = torch.searchsorted(ends, frame_idx, right=True).clamp(max=ids.shape[1] - 1)
        vowel = self.trunk.vowel_tokens[ids].gather(1, owner) & frame_mask
        pred = torch.cat(
            (pred[..., :1], torch.where(vowel, pred[..., 1].clamp_min(2.0), pred[..., 1])[..., None], pred[..., 2:]),
            dim=-1,
        )
        pred = v1_infer.widen_pitch(pred, frame_mask, pitch_range)
        out["prosody_hidden"] = phid
        out["prosody"] = pred

        hard = MiliTTS.hard_prosody(pred)
        out["acoustic"] = self.decode(phid, hard, frame_mask)
        out["noise"] = v1_infer.noise(out["frame_lengths"], c.hop, seed)

        if phase_noise is None:
            if self.base_voice_index is not None:
                pn_val = float(c.phase_noise[self.base_voice_index])
            else:
                pn_val = float(sum(c.phase_noise) / len(c.phase_noise))
        else:
            pn_val = float(phase_noise)

        if phase_cfg.phase_noise_profile_hz and phase_noise is None:
            bins = phase_cfg.synth_fft // 2 + 1
            curve = v1_infer.eval_phase_noise_curve(
                phase_cfg.phase_noise_profile_hz,
                phase_cfg.phase_noise_profile_val,
                bins,
                phase_cfg.sample_rate,
                phase_cfg.synth_fft,
                device=ids.device,
            )
            if bool((curve > 0).any()):
                white = v1_infer.phase_noise_white(out["frame_lengths"], out["acoustic"].shape[1], phase_cfg, seed).to(ids.device)
                out["phase"] = v1_infer.phase_field_with_curve(white, curve, phase_cfg)
            else:
                out["phase"] = None
        elif pn_val > 0.0:
            white = v1_infer.phase_noise_white(out["frame_lengths"], out["acoustic"].shape[1], phase_cfg, seed).to(ids.device)
            depth = torch.full((ids.shape[0],), pn_val, device=ids.device, dtype=torch.float32)
            out["phase"] = v1_infer.phase_field(white, depth, phase_cfg)
        else:
            out["phase"] = None

        out["harmonic_gain"] = v1_infer.harmonic_ola_gain(c, out["acoustic"].device)
        if voiced_f0_gate:
            f0 = self.trunk.frequency(hard[..., 0] + pitch_shift) * hard[..., 1]
        else:
            f0 = self.trunk.frequency(pred[..., 0] + pitch_shift)
        out["source_filter"] = self.vocode(
            out["acoustic"],
            f0,
            out["frame_lengths"],
            noise=out["noise"].to(out["acoustic"].device),
            harmonic_phase=out["phase"],
            harmonic_gain=out["harmonic_gain"],
        )
        if fade_edges:
            out["wave"] = v1_infer.fade_edges(self.trunk, out["source_filter"], ids, lengths, out["durations"], out["frame_lengths"])
        else:
            out["wave"] = out["source_filter"]
        out["samples"] = out["frame_lengths"] * c.hop
        out["frame_mask"] = frame_mask
        return out

    @torch.inference_mode()
    def synthesize_tokens(
        self,
        token_ids: list[int],
        tones: list[int],
        phase_noise: float | None = 1.0,
        seed: int = 0,
        speed: float = 1.0,
        pitch_range: float = 1.0,
        *,
        pitch_shift: float = 0.0,
        fade_edges: bool = False,
        voiced_f0_gate: bool = True,
        limit_peak: bool = True,
        phase_noise_start_hz: float | None = None,
        phase_noise_full_hz: float | None = None,
        phase_noise_smooth: int | None = None,
    ) -> torch.Tensor:
        """Deterministic end-to-end single-utterance synthesis.

        Defaults match legacy `film_v1_adapter.py` (`fade_edges=False, voiced_f0_gate=True, limit_peak=True`).
        Pass `fade_edges=True, voiced_f0_gate=False, limit_peak=False` to match `infer.utterance` / Rust exactly.
        """
        device = next(self.trunk.parameters()).device
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        st = torch.tensor([tones], dtype=torch.long, device=device)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long, device=device)
        out = self.synthesize(
            ids,
            st,
            lengths,
            speed=speed,
            pitch_shift=pitch_shift,
            seed=seed,
            pitch_range=pitch_range,
            phase_noise=phase_noise,
            phase_noise_start_hz=phase_noise_start_hz,
            phase_noise_full_hz=phase_noise_full_hz,
            phase_noise_smooth=phase_noise_smooth,
            fade_edges=fade_edges,
            voiced_f0_gate=voiced_f0_gate,
        )
        n_samples = int(out["samples"][0].item())
        w = out["wave"][0, :n_samples].float()
        if limit_peak:
            w = v1_infer.limit_peak(w, v1_infer.PEAK)
        return w.cpu()
