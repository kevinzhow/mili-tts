"""Training losses, deduplicated multi-resolution STFT/mel, cropped vocoder, BF16 AMP, async GPU gan_scale, fast channels_last critics, and static-shape CUDAGraph critics."""
from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .model import MiliTTS
from .text import SYMBOLS, VOICELESS_FRICATIVE_AFFRICATE_IDS

WEIGHTS = {
    "duration": 1.0,
    "pause": 1.0,
    "pitch": 2.0,
    "pitch_spread": 2.0,
    "voicing": 1.0,
    "energy": 1.0,
    "mel_head": 2.0,
    "stft": 2.0,
    "mel": 10.0,
    "unvoiced_harmonic": 0.0,
}
SEMITONES = 12 / math.log(2)


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))

    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


class SpectralLoss(nn.Module):
    """Multi-resolution STFT and log-mel loss; reuses shared (fft, hop) magnitude spectra to avoid duplicate STFTs."""

    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        self.resolutions, self.mel = tuple(resolutions), tuple(mel)
        for fft in {fft for fft, _ in self.resolutions} | {self.mel[0]}:
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel_from_mag(self, mag):
        return torch.log((self.filters @ mag).clamp_min(1e-5))

    def log_mel(self, wave):
        fft, hop, _ = self.mel
        return self.log_mel_from_mag(magnitude(wave, fft, hop, getattr(self, f"window_{fft}")))

    def forward(self, predicted, target, lengths):
        with torch.amp.autocast(device_type=predicted.device.type, enabled=False):
            predicted = predicted.float()
            target = target.float()
            total = predicted.new_zeros((), dtype=torch.float32)
            cached: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
            for fft, hop in self.resolutions:
                window = getattr(self, f"window_{fft}")
                p, t = magnitude(predicted, fft, hop, window), magnitude(target, fft, hop, window)
                cached[(fft, hop)] = (p, t)
                mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
                logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (
                    mask.sum() * p.shape[1]
                ).clamp_min(1)
                convergence = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
                total = total + logarithmic + convergence.mean()
            mel_fft, mel_hop, _ = self.mel
            if (mel_fft, mel_hop) in cached:
                p_mag, t_mag = cached[(mel_fft, mel_hop)]
                p_mel, t_mel = self.log_mel_from_mag(p_mag), self.log_mel_from_mag(t_mag)
            else:
                p_mel, t_mel = self.log_mel(predicted), self.log_mel(target)
            mask = (torch.arange(p_mel.shape[-1], device=p_mel.device)[None] * mel_hop < lengths[:, None]).float()[:, None]
            mel = ((p_mel - t_mel).abs() * mask).sum() / (mask.sum() * p_mel.shape[1]).clamp_min(1)
            return total / len(self.resolutions), mel


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:])
        )
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        x = wave.reshape(wave.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        with torch.amp.autocast(device_type=wave.device.type, enabled=False):
            mag = magnitude(wave, self.fft, self.hop, self.window)
        x = mag.to(self.layers[0].weight.dtype).transpose(1, 2)[:, None]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.networks = nn.ModuleList(
            [PeriodDiscriminator(p) for p in periods] + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions]
        )

    def forward(self, wave):
        return [network(wave) for network in self.networks]


def discriminator_loss(real, fake):
    return sum((r.float() - 1).square().mean() + f.float().square().mean() for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake):
    adversarial = sum((f.float() - 1).square().mean() for f, _ in fake) / len(fake)
    matching = sum(F.l1_loss(f.float(), r.float().detach()) for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    matching = matching / sum(len(fs) for _, fs in fake)
    return adversarial, matching


def precompute_mrd_mags(critics: Discriminators, wave: torch.Tensor) -> list[torch.Tensor]:
    """Compute SpectrogramDiscriminator STFT magnitudes once per waveform in FP32."""
    mags = []
    with torch.amp.autocast(device_type=wave.device.type, enabled=False):
        for net in critics.networks:
            if isinstance(net, SpectrogramDiscriminator):
                mags.append(magnitude(wave, net.fft, net.hop, net.window))
    return mags


def run_critics_fast(
    critics: Discriminators,
    wave: torch.Tensor,
    mrd_mags: list[torch.Tensor],
    channels_last: bool = True,
    inplace: bool = True,
):
    """Run MPD and MRD in channels_last with precomputed MRD magnitudes and in-place leaky_relu."""
    scores = []
    feats = []
    mrd_idx = 0
    for net in critics.networks:
        if isinstance(net, PeriodDiscriminator):
            w = F.pad(wave, (0, (-wave.shape[-1]) % net.period))
            x = w.reshape(w.shape[0], 1, -1, net.period)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            for layer in net.layers:
                x = F.leaky_relu(layer(x), 0.1, inplace=inplace)
                feats.append(x)
            scores.append(net.output(x))
        else:
            x = mrd_mags[mrd_idx].transpose(1, 2)[:, None]
            mrd_idx += 1
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            for layer in net.layers:
                x = F.leaky_relu(layer(x), 0.1, inplace=inplace)
                feats.append(x)
            scores.append(net.output(x))
    return scores, feats


def discriminator_loss_scores(real_scores, fake_scores):
    return sum((r.float() - 1).square().mean() + f.float().square().mean() for r, f in zip(real_scores, fake_scores)) / len(real_scores)


def generator_gan_loss_fast(real_feats, fake_scores, fake_feats, use_compiled_fm: bool = False):
    """Compute LSGAN adversarial loss and BF16-subtract / FP32-accumulated L1 feature matching loss."""
    adversarial = sum((s.float() - 1).square().mean() for s in fake_scores) / len(fake_scores)
    matching = sum((f - r.detach()).abs().mean(dtype=torch.float32) for r, f in zip(real_feats, fake_feats)) / len(fake_feats)
    return adversarial, matching


def run_critics_batched_d(
    critics: Discriminators,
    real: torch.Tensor,
    fake_detached: torch.Tensor,
    mags_r: list[torch.Tensor],
    mags_f_det: list[torch.Tensor],
    channels_last: bool = True,
    inplace: bool = True,
):
    """Single batched D pass on cat([real, fake_detached]) halving weight_norm evaluations and kernel launches."""
    n = real.shape[0]
    wave_cat = torch.cat((real, fake_detached), dim=0)
    mags_cat = [torch.cat((mr, mf), dim=0) for mr, mf in zip(mags_r, mags_f_det)]
    scores_cat, feats_cat = run_critics_fast(critics, wave_cat, mags_cat, channels_last=channels_last, inplace=inplace)
    d_loss = sum(
        (s[:n].float() - 1).square().mean() + s[n:].float().square().mean()
        for s in scores_cat
    ) / len(scores_cat)
    r_feats = [f[:n].detach() for f in feats_cat]
    return d_loss, r_feats


class CudaGraphCritics:
    """Captures Critic D step (batched cat fwd+bwd+clip+fused AdamW) and Critic G step (fake fwd+FM+adv+dgan/dfake)
    into native torch.cuda.CUDAGraphs for fixed crop batch shapes.

    Enables torch.backends.cudnn.benchmark ONLY during static-shape warmup/capture and restores it immediately
    so variable-length generator Conv1d layers never trigger cuDNN autotune stalls.
    """

    def __init__(
        self,
        critics: Discriminators,
        critic_optimizer: torch.optim.Optimizer,
        n_crops: int,
        crop_samples: int,
        feature_matching: float,
        amp: str | None = "bf16",
        grad_clip: float = 10.0,
        support_d_every: bool = False,
    ):
        self.critics = critics
        self.critic_optimizer = critic_optimizer
        self.n_crops = int(n_crops)
        self.crop_samples = int(crop_samples)
        self.feature_matching = float(feature_matching)
        self.amp = amp
        self.grad_clip = float(grad_clip)
        self.support_d_every = bool(support_d_every)
        device = next(critics.parameters()).device
        self.device = device
        self.pool = torch.cuda.graph_pool_handle()

        self.buf_real = torch.zeros(self.n_crops, self.crop_samples, device=device, dtype=torch.float32)
        self.buf_fake_d = torch.zeros(self.n_crops, self.crop_samples, device=device, dtype=torch.float32)
        self.buf_fake_g = torch.zeros(self.n_crops, self.crop_samples, device=device, dtype=torch.float32, requires_grad=True)

        # Save initial weights/optimizer state so warmup capture steps do not perturb training step 0.
        saved_weights = {k: v.detach().clone() for k, v in critics.state_dict().items()}
        saved_opt = {
            "state": {k: {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()} for k, v in critic_optimizer.state_dict()["state"].items()},
            "param_groups": [dict(g) for g in critic_optimizer.state_dict()["param_groups"]],
        }

        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        try:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._eager_d_step()
                for _ in range(3):
                    self._eager_g_step()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)

            self.g_d = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_d, pool=self.pool):
                self.buf_d_loss, self.buf_r_feats = self._eager_d_step()

            self.g_r_only = None
            if self.support_d_every:
                self.critics.requires_grad_(False)
                self.g_r_only = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g_r_only, pool=self.pool):
                    with torch.no_grad():
                        mags_r = precompute_mrd_mags(self.critics, self.buf_real)
                        with autocast_ctx("cuda", self.amp):
                            _, rf = run_critics_fast(self.critics, self.buf_real, mags_r, channels_last=True, inplace=True)
                        for dst, src in zip(self.buf_r_feats, rf):
                            dst.copy_(src)
                self.critics.requires_grad_(True)

            self.critics.requires_grad_(False)
            self.g_g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_g, pool=self.pool):
                self.buf_adv, self.buf_fm, self.buf_gan, self.buf_fake_grad = self._eager_g_step_with_rfeats(self.buf_r_feats)
            self.critics.requires_grad_(True)
            torch.cuda.synchronize(device)
        finally:
            torch.backends.cudnn.benchmark = prev_bench

        # Restore exact pre-capture critic weights & zero optimizer state tensors in-place so graph addresses stay valid.
        with torch.no_grad():
            for name, tensor in critics.state_dict().items():
                tensor.copy_(saved_weights[name])
            for param, pstate in critic_optimizer.state.items():
                for sk, sv in pstate.items():
                    if torch.is_tensor(sv):
                        sv.zero_()
            if saved_opt["state"]:
                # If resuming from a non-empty critic optimizer state, copy saved state in-place.
                critic_optimizer.load_state_dict(saved_opt)

    def _eager_d_step(self):
        self.critic_optimizer.zero_grad(set_to_none=False)
        wave_cat = torch.cat((self.buf_real, self.buf_fake_d), dim=0)
        mags_cat = precompute_mrd_mags(self.critics, wave_cat)
        n = self.n_crops
        with autocast_ctx("cuda", self.amp):
            scores_cat, feats_cat = run_critics_fast(self.critics, wave_cat, mags_cat, channels_last=True, inplace=True)
            d_loss = sum(
                (s[:n].float() - 1).square().mean() + s[n:].float().square().mean()
                for s in scores_cat
            ) / len(scores_cat)
        d_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), self.grad_clip, error_if_nonfinite=False)
        self.critic_optimizer.step()
        r_feats = [f[:n].detach().clone() for f in feats_cat]
        return d_loss.detach(), r_feats

    def _eager_g_step(self):
        with torch.no_grad():
            mags_r = precompute_mrd_mags(self.critics, self.buf_real)
            with autocast_ctx("cuda", self.amp):
                _, r_feats = run_critics_fast(self.critics, self.buf_real, mags_r, channels_last=True, inplace=True)
        self.critics.requires_grad_(False)
        try:
            return self._eager_g_step_with_rfeats([f.detach() for f in r_feats])
        finally:
            self.critics.requires_grad_(True)

    def _eager_g_step_with_rfeats(self, r_feats):
        mags_f = precompute_mrd_mags(self.critics, self.buf_fake_g)
        with autocast_ctx("cuda", self.amp):
            f_scores, f_feats = run_critics_fast(self.critics, self.buf_fake_g, mags_f, channels_last=True, inplace=True)
            adv, fm = generator_gan_loss_fast(r_feats, f_scores, f_feats, use_compiled_fm=False)
        gan = adv + self.feature_matching * fm
        grad_fake = torch.autograd.grad(gan.float(), self.buf_fake_g)[0]
        return adv.detach(), fm.detach(), gan.detach(), grad_fake.detach()

    def matches(self, real: torch.Tensor) -> bool:
        return real.is_cuda and real.shape == (self.n_crops, self.crop_samples)

    def step(self, real: torch.Tensor, fake: torch.Tensor, update_d: bool = True):
        self.buf_real.copy_(real)
        if update_d:
            self.buf_fake_d.copy_(fake.detach())
            self.g_d.replay()
        else:
            if self.g_r_only is None:
                raise RuntimeError("CudaGraphCritics initialized with support_d_every=False cannot skip D update")
            self.g_r_only.replay()
        self.buf_fake_g.detach().copy_(fake.detach())
        self.g_g.replay()
        return (self.buf_d_loss if update_d else None), self.buf_adv, self.buf_fm, self.buf_gan, self.buf_fake_grad


def masked_std(value, mask):
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


def crop_vocoder_inputs(
    acoustic: torch.Tensor,
    log_f0: torch.Tensor,
    target_wave: torch.Tensor,
    lengths: torch.Tensor,
    hop: int,
    crop_frames: int,
    starts: torch.Tensor | None = None,
):
    """Extract aligned random (or explicit `starts`) N-frame crops per utterance for SourceFilter + SpectralLoss.

    Utterances shorter than `crop_frames` keep their full length (start=0) with zero padding up to `S_max`.
    Returns `(acoustic_crop, log_f0_crop, target_wave_crop, crop_lengths, starts)`.
    """
    b, t_max, c = acoustic.shape
    device = acoustic.device
    crop_lengths = lengths.clamp(max=crop_frames)
    s_max = min(t_max, int(crop_frames))
    if starts is None:
        max_start = (lengths - crop_lengths).clamp_min(0)
        starts = (torch.rand(b, device=device) * (max_start.float() + 1.0)).long().clamp(max=max_start)
    else:
        starts = starts.to(device=device, dtype=torch.long)

    frame_offsets = torch.arange(s_max, device=device)[None, :]
    frame_idx = (starts[:, None] + frame_offsets).clamp(max=t_max - 1)
    valid_f = frame_offsets < crop_lengths[:, None]

    acoustic_crop = acoustic.gather(1, frame_idx[..., None].expand(-1, -1, c)) * valid_f[..., None].to(acoustic.dtype)
    log_f0_crop = log_f0.gather(1, frame_idx)

    sample_offsets = torch.arange(s_max * hop, device=device)[None, :]
    sample_idx = (starts[:, None] * hop + sample_offsets).clamp(max=target_wave.shape[1] - 1)
    valid_s = sample_offsets < (crop_lengths * hop)[:, None]
    wave_crop = target_wave.gather(1, sample_idx) * valid_s.to(target_wave.dtype)
    return acoustic_crop, log_f0_crop, wave_crop, crop_lengths, starts


def autocast_ctx(device_type: str, amp: str | None):
    if amp == "bf16":
        return torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
    return nullcontext()


def build_unvoiced_harmonic_mask(
    tokens: torch.Tensor,
    durations: torch.Tensor,
    voicing: torch.Tensor,
    frame_lengths: torch.Tensor,
    obstruent_tokens: torch.Tensor,
    starts: torch.Tensor | None = None,
    crop_lengths: torch.Tensor | None = None,
    s_max: int | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    b, n = tokens.shape
    t_max = voicing.shape[1]
    device = tokens.device
    if precomputed is not None:
        frame, tok_idx, owned, offset = precomputed
    else:
        ends = durations.cumsum(1)
        frame = torch.arange(t_max, device=device)[None, :].expand(b, t_max).contiguous()
        tok_idx = torch.searchsorted(ends, frame, right=True).clamp(max=n - 1)
        owned = durations.gather(1, tok_idx)
        offset = frame - (ends.gather(1, tok_idx) - owned)
    frame_tokens = tokens.gather(1, tok_idx)
    fric_interior = obstruent_tokens[frame_tokens] & (offset >= 1) & (offset < owned - 1)
    unvoiced_v = voicing < 0.5
    full_mask = (unvoiced_v | fric_interior) & (frame < frame_lengths[:, None])
    if starts is not None and crop_lengths is not None:
        crop_s = int(s_max) if s_max is not None else int(crop_lengths.max().item())
        frame_offsets = torch.arange(crop_s, device=device)[None, :]
        frame_idx = (starts[:, None] + frame_offsets).clamp(max=t_max - 1)
        return full_mask.gather(1, frame_idx) & (frame_offsets < crop_lengths[:, None])
    return full_mask


def unvoiced_harmonic_loss(
    harmonic_wave: torch.Tensor,
    target_wave: torch.Tensor,
    unv_mask: torch.Tensor,
    voc_lengths: torch.Tensor,
    hop: int,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=harmonic_wave.device.type, enabled=False):
        b, s_max = unv_mask.shape
        h_frames = harmonic_wave.float().reshape(b, s_max, hop)
        harm_rms = (h_frames.square().mean(-1) + 1e-12).sqrt()
        utt_rms = (target_wave.float().square().sum(1) / (voc_lengths * hop).clamp_min(1) + 1e-8).sqrt()
        return masked_mean(harm_rms / (utt_rms[:, None] + 1e-4), unv_mask.float())


EN_VOICELESS_FRICATIVE_AFFRICATES = ("F", "TH", "S", "SH", "HH", "CH")
ZH_VOICELESS_FRICATIVE_AFFRICATES = ("f", "h", "x", "s", "sh", "q", "c", "ch")


def default_unvoiced_obstruent_ids(input_spec) -> frozenset[int]:
    """Return voiceless fricative/affricate symbol IDs for ZH, EN, or unified ZH+EN input_specs."""
    sym_to_id = input_spec.symbol_to_id
    ids: set[int] = set()
    if "sh" in sym_to_id and "q" in sym_to_id:
        ids.update(sym_to_id[s] for s in ZH_VOICELESS_FRICATIVE_AFFRICATES if s in sym_to_id)
    if "SH" in sym_to_id and "TH" in sym_to_id:
        ids.update(sym_to_id[s] for s in EN_VOICELESS_FRICATIVE_AFFRICATES if s in sym_to_id)
    if ids:
        return frozenset(ids)
    return frozenset(i for i in VOICELESS_FRICATIVE_AFFRICATE_IDS if i < len(input_spec.symbols))


class TrainingSystem(nn.Module):
    def __init__(self, config, input_spec=None, unvoiced_obstruent_ids=None):
        super().__init__()
        self.model = MiliTTS(config, input_spec=input_spec)
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.spectral = SpectralLoss(config.sample_rate)
        spec = self.model.input_spec
        if unvoiced_obstruent_ids is None:
            unvoiced_obstruent_ids = default_unvoiced_obstruent_ids(spec)
        obstruents = torch.zeros(len(spec.symbols), dtype=torch.bool)
        if unvoiced_obstruent_ids:
            obstruents[sorted(unvoiced_obstruent_ids)] = True
        self.register_buffer("unvoiced_obstruent_tokens", obstruents, persistent=False)

    def objective(
        self,
        batch,
        teacher_probability,
        weights=WEIGHTS,
        random_phase=True,
        vocoder_crop_frames: int = 0,
        amp: str | None = None,
        skip_input_checks: bool = False,
        compute_extra_metrics: bool = True,
    ):
        m, c = self.model, self.model.config
        device_type = batch["tokens"].device.type
        with autocast_ctx(device_type, amp):
            if skip_input_checks:
                tokens, stress, tok_lens, voices = batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"]
                token_mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] < tok_lens[:, None]
                x = (m.tokens(tokens) + m.stress(stress) + m.voices(voices)[:, None]) * token_mask[..., None]
                hidden = m.encoder(x, token_mask)
            else:
                hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"])
            output = m.duration(hidden, token_mask).float()
            present = batch["durations"] > 0
            duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
            pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
            pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
            precomputed_align = None
            if skip_input_checks:
                durations = batch["durations"]
                lengths = batch["frame_lengths"]
                size = batch["mel"].shape[1]
                ends = durations.cumsum(1)
                frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
                idx = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
                raw_owned = durations.gather(1, idx)
                owned = raw_owned.clamp_min(1)
                offset = frame - (ends.gather(1, idx) - raw_owned)
                precomputed_align = (frame, idx, raw_owned, offset)
                relative = (offset.to(hidden.dtype) + 0.5) / owned
                features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
                frame_mask = frame < lengths[:, None]
                expanded = hidden.gather(1, idx[..., None].expand(-1, -1, hidden.shape[-1]))
                expanded = expanded + m.frame_position(features) + m.frame_voices(batch["voices"])[:, None]
                frames = expanded * frame_mask[..., None]
            else:
                frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["voices"])
                if not torch.equal(lengths, batch["frame_lengths"]):
                    raise ValueError("durations do not sum to the acoustic frame count")
            prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
            prediction, target = prediction.float(), batch["prosody"]
            trusted = batch["pitch_trusted"]
            pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
            sung = frame_mask * target[..., 1] * trusted
            enough = (sung.sum(1) >= 10).float()
            predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
            # Symmetric std L1 + 1.5x asymmetric under-spread hinge prevents voiced log-F0 prosody collapse
            under_spread = F.relu(recorded_spread - predicted_spread)
            pitch_spread = masked_mean((predicted_spread - recorded_spread).abs() + 1.5 * under_spread, enough)
            voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
            energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
            teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
            condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
            acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
            mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
            mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)

        # Vocoder and SpectralLoss always execute in FP32; optionally cropped to N aligned frames per utterance.
        if vocoder_crop_frames and vocoder_crop_frames > 0:
            ac_in, f0_log_in, target_wave, voc_lengths, crop_starts = crop_vocoder_inputs(
                acoustic, target[..., 0], batch["wave"], lengths, c.hop, vocoder_crop_frames
            )
        else:
            ac_in, f0_log_in, target_wave, voc_lengths, crop_starts = acoustic, target[..., 0], batch["wave"], lengths, None

        phase = 2 * math.pi * torch.rand(len(voc_lengths), device=voc_lengths.device) if random_phase else None
        unv_weight = float(weights.get("unvoiced_harmonic", 0.0))
        unv_share = None
        if unv_weight > 0.0:
            wave, harmonic_wave, noise_wave = m.vocoder(
                ac_in, m.frequency(f0_log_in), voc_lengths, phase=phase, return_components=True
            )
            unv_mask = build_unvoiced_harmonic_mask(
                batch["tokens"],
                batch["durations"],
                target[..., 1],
                lengths,
                self.unvoiced_obstruent_tokens,
                starts=crop_starts,
                crop_lengths=voc_lengths if crop_starts is not None else None,
                s_max=ac_in.shape[1] if crop_starts is not None else None,
                precomputed=precomputed_align,
            )
            unvoiced_harmonic = unvoiced_harmonic_loss(harmonic_wave, target_wave, unv_mask, voc_lengths, c.hop)
            if compute_extra_metrics:
                with torch.no_grad():
                    b, s_max = unv_mask.shape
                    mask_f = unv_mask.float()
                    e_h = (harmonic_wave.float().reshape(b, s_max, c.hop).square().sum(-1) * mask_f).sum()
                    e_n = (noise_wave.float().reshape(b, s_max, c.hop).square().sum(-1) * mask_f).sum()
                    unv_share = e_h / (e_h + e_n + 1e-12)
        else:
            wave = m.vocoder(ac_in, m.frequency(f0_log_in), voc_lengths, phase=phase)
            unvoiced_harmonic = wave.new_zeros(())

        stft, mel = self.spectral(wave, target_wave, voc_lengths * c.hop)
        terms = dict(
            duration=duration,
            pause=pause,
            pitch=pitch,
            pitch_spread=pitch_spread,
            voicing=voicing,
            energy=energy,
            mel_head=mel_head,
            stft=stft,
            mel=mel,
            unvoiced_harmonic=unvoiced_harmonic,
        )
        loss = sum(float(weights.get(name, 0.0)) * value for name, value in terms.items())
        with torch.no_grad():
            terms["base_loss"] = loss.detach()
            if unv_share is not None:
                terms["unvoiced_harmonic_share"] = unv_share
            if compute_extra_metrics:
                with autocast_ctx(device_type, amp):
                    predicted = m.predict_durations(hidden, token_mask, batch["tokens"])
                predicted_frames = predicted.sum(1)
                pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
                terms.update(
                    teacher_fraction=teacher.float().mean(),
                    pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), sung),
                    pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                    voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                    pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                    pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                    duration_length_ratio=(predicted_frames / lengths).mean(),
                    duration_length_error=((predicted_frames - lengths).abs() / lengths).mean(),
                )
        return loss, terms, {
            "wave": wave,
            "target_wave": target_wave,
            "wave_lengths": voc_lengths * c.hop,
            "reconstruction": weights["stft"] * stft + weights["mel"] * mel,
        }


def crops(fake, real, lengths, size, count, min_length: int | None = None):
    size = min(size, min_length if min_length is not None else int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(
    step,
    base,
    warmup,
    half_life,
    start=0,
    schedule: str = "exp",
    total_steps: int = 100000,
    min_lr_ratio: float = 0.05,
):
    warm = min(1.0, (step - start + 1) / max(warmup, 1))
    if schedule == "cosine":
        if step - start < warmup:
            return base * warm
        decay_steps = max(1, total_steps - start - warmup)
        progress = min(1.0, max(0.0, (step - start - warmup) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    if schedule != "exp":
        raise ValueError(f"unsupported lr_schedule {schedule!r}; expected 'exp' or 'cosine'")
    return base * warm * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def set_learning_rates(optimizer, critic_optimizer, step, recipe):
    start = (recipe.get("branched_from") or {}).get("step", 0)
    schedule = recipe.get("lr_schedule", "exp")
    total_steps = recipe.get("total_steps", 100000)
    min_lr_ratio = recipe.get("min_lr_ratio", 0.05)
    base_lr = learning_rate(
        step,
        recipe["learning_rate"],
        recipe["warmup"],
        recipe["lr_half_life"],
        start=start,
        schedule=schedule,
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
    )
    for group in optimizer.param_groups:
        lr_val = base_lr * float(group.get("lr_mult", 1.0))
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(lr_val)
        else:
            group["lr"] = lr_val
    critic_lr = learning_rate(
        step,
        recipe["learning_rate"],
        1,
        recipe["lr_half_life"],
        start=start,
        schedule=schedule,
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
    )
    for group in critic_optimizer.param_groups:
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(critic_lr)
        else:
            group["lr"] = critic_lr


def gan_scale(reconstruction, gan, wave, index, step, recipe):
    reconstruction_gradient = torch.autograd.grad(reconstruction.float(), wave, retain_graph=True)[0].gather(1, index)
    gan_gradient = torch.autograd.grad(gan.float(), wave, retain_graph=True)[0].gather(1, index)
    ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
    scale = recipe["gan_ratio"] * ramp * reconstruction_gradient.float().norm() / gan_gradient.float().norm().clamp_min(1e-12)
    return scale.clamp(max=recipe["gan_scale_max"]).detach()


def resolve_gan_scale(reconstruction, gan, wave, index, step, recipe, gan_state: dict | None = None):
    """Compute exact gan_scale (when gan_scale_every == 1) or EMA-cached gan_scale every N steps."""
    every = max(1, int(recipe.get("gan_scale_every", 1)))
    if every == 1 or gan_state is None:
        return gan_scale(reconstruction, gan, wave, index, step, recipe)
    cached = gan_state.get("scale")
    last_step = gan_state.get("last_step")
    if cached is None or last_step is None or (step - last_step) >= every:
        fresh = float(gan_scale(reconstruction, gan, wave, index, step, recipe).item())
        updated = fresh if cached is None else 0.5 * fresh + 0.5 * float(cached)
        gan_state["scale"] = updated
        gan_state["last_step"] = int(step)
        return wave.new_tensor(updated, dtype=torch.float32)
    return wave.new_tensor(float(cached), dtype=torch.float32)


def optimize_step(
    system,
    critics,
    optimizer,
    critic_optimizer,
    batch,
    step,
    recipe,
    gan_state: dict | None = None,
    compute_extra_metrics: bool = True,
    defer_metric_sync: bool = False,
    check_finite: bool = True,
    cudagraph_critics: CudaGraphCritics | None = None,
):
    weights = recipe["weights"]
    amp = recipe.get("amp")
    crop_frames = int(recipe.get("vocoder_crop_frames", 0) or 0)
    device_type = batch["tokens"].device.type
    fast_critics = bool(recipe.get("fast_critics", True)) and device_type == "cuda"
    d_every = max(1, int(recipe.get("d_every", 1)))
    reuse_d_real = bool(recipe.get("reuse_d_real", True if fast_critics else False))

    set_learning_rates(optimizer, critic_optimizer, step, recipe)
    optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    loss, metrics, auxiliary = system.objective(
        batch,
        probability,
        weights,
        vocoder_crop_frames=crop_frames,
        amp=amp,
        skip_input_checks=fast_critics,
        compute_extra_metrics=compute_extra_metrics,
    )
    if step >= recipe["gan_start"] and float(recipe.get("gan_ratio", 0.7)) > 0.0:
        wave = auxiliary["wave"]
        min_frames = batch.get("min_frames")
        min_wave_len = None
        if min_frames is not None:
            eff_min_frames = min(int(min_frames), crop_frames) if crop_frames > 0 else int(min_frames)
            min_wave_len = eff_min_frames * system.model.config.hop
        fake, real, index = crops(
            wave,
            auxiliary["target_wave"],
            auxiliary["wave_lengths"],
            recipe["crop_samples"],
            recipe["crops"],
            min_length=min_wave_len,
        )
        update_d = ((step - recipe["gan_start"]) % d_every == 0)
        every = max(1, int(recipe.get("gan_scale_every", 1)))
        cached_raw = gan_state.get("scale") if gan_state is not None else None
        cached_t = (
            cached_raw.to(device=wave.device, dtype=torch.float32)
            if torch.is_tensor(cached_raw)
            else (wave.new_tensor(float(cached_raw), dtype=torch.float32) if cached_raw is not None else None)
        )
        last_s = gan_state.get("last_step") if gan_state is not None else None
        need_scale = gan_state is None or every == 1 or cached_t is None or last_s is None or (step - last_s) >= every

        if cudagraph_critics is not None and cudagraph_critics.matches(real):
            d_loss, adversarial, matching, gan_val, grad_fake = cudagraph_critics.step(real, fake, update_d=update_d)
            if need_scale:
                g_gan_wave = torch.autograd.grad((fake * grad_fake).sum(), wave, retain_graph=True)[0]
                g_rec_wave = torch.autograd.grad(auxiliary["reconstruction"].float(), wave, retain_graph=True)[0]
                ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
                sc = (
                    recipe["gan_ratio"]
                    * ramp
                    * g_rec_wave.gather(1, index).float().norm()
                    / g_gan_wave.gather(1, index).float().norm().clamp_min(1e-12)
                ).clamp(max=recipe["gan_scale_max"]).detach()
                scale = sc if (cached_t is None or gan_state is None or every == 1) else (0.5 * sc + 0.5 * cached_t)
                if gan_state is not None:
                    gan_state["scale"] = scale.detach()
                    gan_state["last_step"] = int(step)
                logged_loss = (loss + scale * gan_val).detach()
                (loss + (wave * (scale * g_gan_wave.detach())).sum()).backward()
            else:
                scale = cached_t
                logged_loss = (loss + scale * gan_val).detach()
                (loss + (fake * (scale * grad_fake)).sum()).backward()
            if d_loss is not None:
                metrics["discriminator"] = d_loss.detach()
            metrics.update(adversarial=adversarial.detach(), feature_matching=matching.detach(), gan_scale=scale.detach())
        elif fast_critics:
            mags_r = precompute_mrd_mags(critics, real)
            mags_f = precompute_mrd_mags(critics, fake)
            mags_f_det = [m.detach() for m in mags_f]
            d_loss = None
            d_real_feats = None
            if update_d:
                critic_optimizer.zero_grad(set_to_none=True)
                with autocast_ctx(device_type, amp):
                    if reuse_d_real:
                        d_loss, d_real_feats = run_critics_batched_d(
                            critics, real, fake.detach(), mags_r, mags_f_det, channels_last=True, inplace=True
                        )
                    else:
                        r_scores, _ = run_critics_fast(critics, real, mags_r, channels_last=True, inplace=True)
                        f_scores, _ = run_critics_fast(critics, fake.detach(), mags_f_det, channels_last=True, inplace=True)
                        d_loss = discriminator_loss_scores(r_scores, f_scores)
                d_loss.backward()
                nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=check_finite)
                critic_optimizer.step()

            critics.requires_grad_(False)
            try:
                with autocast_ctx(device_type, amp):
                    if d_real_feats is not None:
                        real_feats = d_real_feats
                    else:
                        with torch.no_grad():
                            _, real_feats = run_critics_fast(critics, real, mags_r, channels_last=True, inplace=True)
                    f_scores, f_feats = run_critics_fast(critics, fake, mags_f, channels_last=True, inplace=True)
                    adversarial, matching = generator_gan_loss_fast(real_feats, f_scores, f_feats, use_compiled_fm=False)
                gan = adversarial + recipe["feature_matching"] * matching

                if need_scale:
                    # Single critic backward: compute d(gan)/d(wave) once and free the critic graph immediately.
                    g_gan_wave = torch.autograd.grad(gan.float(), wave, retain_graph=False)[0]
                    g_rec_wave = torch.autograd.grad(auxiliary["reconstruction"].float(), wave, retain_graph=True)[0]
                    ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
                    sc = (
                        recipe["gan_ratio"]
                        * ramp
                        * g_rec_wave.gather(1, index).float().norm()
                        / g_gan_wave.gather(1, index).float().norm().clamp_min(1e-12)
                    ).clamp(max=recipe["gan_scale_max"]).detach()
                    scale = sc if (cached_t is None or gan_state is None or every == 1) else (0.5 * sc + 0.5 * cached_t)
                    if gan_state is not None:
                        gan_state["scale"] = scale.detach()
                        gan_state["last_step"] = int(step)
                    logged_loss = (loss + scale * gan).detach()
                    (loss + (wave * (scale * g_gan_wave.detach())).sum()).backward()
                else:
                    scale = cached_t
                    total = loss + scale * gan
                    logged_loss = total.detach()
                    total.backward()

                if d_loss is not None:
                    metrics["discriminator"] = d_loss.detach()
                metrics.update(adversarial=adversarial.detach(), feature_matching=matching.detach(), gan_scale=scale.detach())
            finally:
                critics.requires_grad_(True)
        else:
            critic_optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device_type, amp):
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=check_finite)
            critic_optimizer.step()
            critics.requires_grad_(False)
            try:
                with autocast_ctx(device_type, amp):
                    with torch.no_grad():
                        real_features = critics(real)
                    adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = adversarial + recipe["feature_matching"] * matching
                scale = resolve_gan_scale(auxiliary["reconstruction"], gan, wave, index, step, recipe, gan_state)
                loss = loss + scale * gan
                logged_loss = loss.detach()
                metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
                loss.backward()
            finally:
                critics.requires_grad_(True)
    else:
        logged_loss = loss.detach()
        loss.backward()

    trainable = [p for p in system.parameters() if p.requires_grad]
    grad = nn.utils.clip_grad_norm_(trainable, recipe["grad_clip"], error_if_nonfinite=check_finite)
    optimizer.step()
    if defer_metric_sync:
        out = {k: v.detach() for k, v in metrics.items()}
        out["loss"] = logged_loss
        out["grad_norm"] = grad.detach() if torch.is_tensor(grad) else wave_scalar(logged_loss, grad)
        out["frames"] = batch["frame_lengths"].sum()
        out["utterances"] = len(batch["frame_lengths"])
        return out
    return {
        **{k: float(v.detach()) for k, v in metrics.items()},
        "loss": float(logged_loss),
        "grad_norm": float(grad),
        "frames": int(batch["frame_lengths"].sum()),
        "utterances": len(batch["frame_lengths"]),
    }


def wave_scalar(ref: torch.Tensor, value: float) -> torch.Tensor:
    return ref.new_tensor(float(value), dtype=torch.float32)


GAN_METRICS = ("discriminator", "adversarial", "feature_matching", "gan_scale")


def accumulate_step(system, critics, optimizer, critic_optimizer, parts, step, recipe, gan_state: dict | None = None):
    weights = recipe["weights"]
    amp = recipe.get("amp")
    crop_frames = int(recipe.get("vocoder_crop_frames", 0) or 0)
    device_type = parts[0]["tokens"].device.type
    set_learning_rates(optimizer, critic_optimizer, step, recipe)
    optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    hop = system.model.config.hop
    frames = sum(int(part["frame_lengths"].sum()) for part in parts)
    utterances = sum(len(part["frame_lengths"]) for part in parts)
    min_seg_frames = min(int(part["frame_lengths"].min()) for part in parts)
    if crop_frames > 0:
        min_seg_frames = min(min_seg_frames, crop_frames)
    crop = min(recipe["crop_samples"], min_seg_frames * hop)
    adversarial_phase = step >= recipe["gan_start"] and float(recipe.get("gan_ratio", 0.7)) > 0.0
    totals = {}
    for part_idx, part in enumerate(parts):
        share, count = int(part["frame_lengths"].sum()) / frames, len(part["frame_lengths"]) / utterances
        loss, metrics, auxiliary = system.objective(
            part, probability, weights, vocoder_crop_frames=crop_frames, amp=amp
        )
        loss = share * loss
        if adversarial_phase:
            wave = auxiliary["wave"]
            fake, real, index = crops(wave, auxiliary["target_wave"], auxiliary["wave_lengths"], crop, recipe["crops"])
            with autocast_ctx(device_type, amp):
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            (count * d_loss).backward()
            critics.requires_grad_(False)
            try:
                with autocast_ctx(device_type, amp):
                    with torch.no_grad():
                        real_features = critics(real)
                    adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = count * (adversarial + recipe["feature_matching"] * matching)
                # Update cached scale at most once per step (on part 0)
                part_state = gan_state if part_idx == 0 else ({"scale": gan_state.get("scale"), "last_step": step} if gan_state else None)
                scale = resolve_gan_scale(share * auxiliary["reconstruction"], gan, wave, index, step, recipe, part_state)
                loss = loss + scale * gan
                metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
                loss.backward()
            finally:
                critics.requires_grad_(True)
        else:
            loss.backward()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + (count if key in GAN_METRICS else share) * float(value.detach())
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
        del loss, metrics, auxiliary
    if adversarial_phase:
        nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
        critic_optimizer.step()
    trainable = [p for p in system.parameters() if p.requires_grad]
    grad = nn.utils.clip_grad_norm_(trainable, recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "grad_norm": float(grad), "frames": frames, "utterances": utterances}
