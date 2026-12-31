"""MiliTTS network supporting zh-l1-1 (72 symbols, 6 tones) and en-l1-1 (52 symbols, 4 stresses) via InputSpec.

Tensor names and shapes match layout-2 GGUF wire-format conventions for unmodified runtime loading.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .input_spec import resolve_input_spec


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than max_frames: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


PHASE_STEPS = 1 << 24


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None):
    knots = torch.log(f0.float().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    ramp = torch.arange(hop, device=f0.device, dtype=torch.float32) / hop
    frequency = torch.exp(knots[:, :-1, None] * (1 - ramp) + knots[:, 1:, None] * ramp)
    within = torch.cumsum(frequency / sample_rate, dim=2)
    frame_cycles = within[:, :, -1]
    steps = torch.round((frame_cycles - torch.floor(frame_cycles)) * PHASE_STEPS).long()
    start = torch.remainder(torch.cumsum(steps, dim=1) - steps, PHASE_STEPS).to(within.dtype) / PHASE_STEPS
    cycles = (within + start[:, :, None]).flatten(1)
    if phase is not None:
        cycles = cycles + phase.float()[:, None] / (2 * math.pi)
    theta = 2 * math.pi * (cycles - torch.floor(cycles))
    frequency = frequency.flatten(1)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-6
    core = torch.where(
        tiny,
        whole,
        torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5,
    )
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return wave * torch.sqrt(2.0 / harmonics)


def filtered(source, response, fft, hop, window):
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal, anticausal, fft):
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., : causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1] :] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0
            return scale

        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, : source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None, harmonic_phase=None, harmonic_gain=None, return_components: bool = False):
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = 0.5 * (self._take(h[..., : c.cep_causal], here) + self._take(h[..., : c.cep_causal], following)) * self.causal_lifter
            anti = 0.5 * (self._take(h[..., c.cep_causal : split], here) + self._take(h[..., c.cep_causal : split], following)) * self.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            if harmonic_phase is not None:
                harmonic_response = harmonic_response * torch.polar(torch.ones_like(harmonic_phase), harmonic_phase.float())
            if harmonic_gain is not None:
                harmonic_response = harmonic_response * harmonic_gain.to(harmonic_response.real.dtype)
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., : c.noise_cep], sub // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep :].flatten(1).gather(1, sub)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            harmonic_wave = self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window)
            noise_wave = self._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window)
            wave = (harmonic_wave + noise_wave) * audible
            if return_components:
                return wave, harmonic_wave * audible, noise_wave * audible
            return wave


class MiliTTS(nn.Module):
    def __init__(self, config, input_spec=None):
        super().__init__()
        self.config = c = config
        self.input_spec = spec = resolve_input_spec(input_spec)
        self.tokens = nn.Embedding(len(spec.symbols), c.channels, padding_idx=0)
        self.stress = nn.Embedding(spec.pitch_values, c.channels)
        self.voices = nn.Embedding(len(c.voices), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.voices), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)
        phones = torch.zeros(len(spec.symbols), dtype=torch.bool)
        phones[sorted(spec.phone_ids)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(len(spec.symbols), dtype=torch.bool)
        vowels[sorted(spec.vowel_ids)] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)
        edges = torch.zeros(len(spec.symbols), dtype=torch.bool)
        edges[[spec.bos_id, spec.eos_id]] = True
        self.register_buffer("edge_tokens", edges, persistent=False)

    def encode(self, tokens, stress, lengths, voices):
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or voices.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], voices[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(voices)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def predict_durations(self, hidden, mask, tokens, speed=1.0):
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        present = self.phone_tokens[tokens] | self.edge_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    def expand(self, hidden, durations, token_mask, voices):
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
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_voices(voices)[:, None]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        return torch.stack(
            (
                prediction[..., 0].clamp(-2.0, 1.8),
                (prediction[..., 1] > 0).to(prediction.dtype),
                prediction[..., 2].clamp(-4.5, 3.0),
            ),
            dim=-1,
        )

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)
