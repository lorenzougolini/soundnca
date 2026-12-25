"""Neural Cellular Automaton on a [C, F, T] log-mel grid, sample pool, damage, training step.

Follows Mordvintsev et al., "Growing Neural Cellular Automata" (Distill 2020):
  perception = fixed depthwise filters (identity, Sobel, Laplacian)
  update     = 1x1 conv -> ReLU -> 1x1 conv (zero-init) ; residual ; stochastic per-cell fire
  training   = BPTT over a random-length rollout from pool samples (Exp. 2), with the
               worst sample re-seeded and the best samples damaged (Exp. 3).
Adapted for spectrograms:
  * boundaries: circular in time (textures loop), replicate in frequency (no wrap-around
    between the lowest and highest bands -- they are physically unrelated).
  * frequency information (NOTES.md §5), `nca.freq_mode`:
      none  - none; the rule is frequency-equivariant
      seed  - a frequency ramp is WRITTEN into hidden channel(s) of the seed; it is ordinary
              mutable state afterwards, the rule itself stays position-blind   [default]
      fixed - the ramp is concatenated to the perception vector at every step (stage 1)
  * noise seed instead of a single centre cell (no privileged origin in a texture).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import NCAConfig, PoolConfig

# --------------------------------------------------------------------------------------
# Perception filter banks. Kernels are [K, kh, kw] with kh along FREQUENCY, kw along TIME.
# --------------------------------------------------------------------------------------


def _growing_bank() -> torch.Tensor:
    ident = torch.zeros(3, 3)
    ident[1, 1] = 1.0
    sobel_t = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0  # d/dtime
    sobel_f = sobel_t.T.clone()  # d/dfreq
    lap = torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
    return torch.stack([ident, sobel_t, sobel_f, lap])


def _anisotropic_bank(time_width: int) -> torch.Tensor:
    """3 x W kernels: identity, smoothed d/dtime over W frames, d/dfreq, Laplacian with a
    W-wide time extent, and a W-frame temporal average. Lets one step see further in time
    than in frequency (temporal structure in textures -- e.g. rain-drop density -- lives on
    longer scales than one 10 ms frame)."""
    w = time_width
    half = w // 2
    ident = torch.zeros(3, w)
    ident[1, half] = 1.0
    ramp = torch.arange(-half, half + 1, dtype=torch.float32)
    smooth_f = torch.tensor([1.0, 2.0, 1.0])
    d_t = smooth_f[:, None] * ramp[None, :]
    d_t = d_t / d_t.abs().sum()
    d_f = torch.tensor([-1.0, 0.0, 1.0])[:, None] * torch.ones(1, w)
    d_f = d_f / d_f.abs().sum()
    avg_t = torch.zeros(3, w)
    avg_t[1, :] = 1.0 / w
    box = torch.full((3, w), 1.0 / (3 * w))
    lap = box.clone()
    lap[1, half] -= 1.0
    return torch.stack([ident, d_t, d_f, lap, avg_t])


FILTER_BANKS = {"growing": lambda cfg: _growing_bank(), "anisotropic": lambda cfg: _anisotropic_bank(cfg.perception_time_width)}


def _pad(x: torch.Tensor, ph: int, pw: int, pad_time: str, pad_freq: str) -> torch.Tensor:
    mode = {"circular": "circular", "replicate": "replicate", "zeros": "constant"}
    if pw:
        x = F.pad(x, (pw, pw, 0, 0), mode=mode[pad_time])
    if ph:
        x = F.pad(x, (0, 0, ph, ph), mode=mode[pad_freq])
    return x


class Perception(nn.Module):
    def __init__(self, channels: int, bank: torch.Tensor, pad_time: str, pad_freq: str):
        super().__init__()
        k, kh, kw = bank.shape
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError("perception kernels must have odd sizes")
        self.channels, self.n_filters = channels, k
        self.ph, self.pw = kh // 2, kw // 2
        self.pad_time, self.pad_freq = pad_time, pad_freq
        # grouped conv weight [C*K, 1, kh, kw]; output channel c*K + k = filter k on channel c
        self.register_buffer("weight", bank.repeat(channels, 1, 1).unsqueeze(1), persistent=False)

    @property
    def out_channels(self) -> int:
        return self.channels * self.n_filters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = _pad(x, self.ph, self.pw, self.pad_time, self.pad_freq)
        return F.conv2d(xp, self.weight.to(xp.dtype), groups=self.channels)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class SoundNCA(nn.Module):
    def __init__(self, cfg: NCAConfig, n_mels: int):
        super().__init__()
        self.cfg = cfg
        self.n_mels = n_mels
        self.channels = cfg.visible_channels + cfg.hidden_channels
        self.perception = Perception(self.channels, FILTER_BANKS[cfg.perception](cfg), cfg.pad_time, cfg.pad_freq)
        if cfg.freq_mode not in ("none", "seed", "fixed"):
            raise ValueError(f"unknown freq_mode {cfg.freq_mode!r}")
        if cfg.freq_mode == "seed" and cfg.hidden_channels < cfg.freq_pos_channels:
            raise ValueError("freq_mode=seed needs hidden_channels >= freq_pos_channels")
        n_fixed = cfg.freq_pos_channels if cfg.freq_mode == "fixed" else 0
        in_ch = self.perception.out_channels + n_fixed
        self.fc1 = nn.Conv2d(in_ch, cfg.update_hidden, 1)
        self.fc2 = nn.Conv2d(cfg.update_hidden, self.channels, 1, bias=False)
        nn.init.zeros_(self.fc2.weight)  # initial update is a no-op
        self.register_buffer("freq_pos", self._freq_pos(n_mels, n_fixed), persistent=False)
        # seed mode: the same features, written into hidden channels 1..n at seed time
        n_seed = cfg.freq_pos_channels if cfg.freq_mode == "seed" else 0
        self.register_buffer("seed_pos", self._freq_pos(n_mels, n_seed), persistent=False)

    @staticmethod
    def _freq_pos(n_mels: int, n: int) -> torch.Tensor:
        """[1, n, F, 1]: channel 0 is a linear ramp -1..1 over mel bins; further channels are
        sin/cos Fourier features of it (frequency-only, so time-equivariance is preserved)."""
        if n == 0:
            return torch.zeros(1, 0, n_mels, 1)
        u = torch.linspace(-1.0, 1.0, n_mels)
        feats = [u]
        k = 1
        while len(feats) < n:
            feats.append(torch.sin(math.pi * k * u))
            if len(feats) < n:
                feats.append(torch.cos(math.pi * k * u))
            k += 1
        return torch.stack(feats).reshape(1, n, n_mels, 1)

    # ---- state helpers -----------------------------------------------------------------

    def seed(self, batch: int, n_frames: int, device, generator: torch.Generator | None = None) -> torch.Tensor:
        c = self.cfg
        shape = (batch, self.channels, self.n_mels, n_frames)
        if c.seed_mode == "zeros":
            x = torch.zeros(shape, device=device)
        else:
            x = torch.randn(shape, device=device, generator=generator) * c.seed_noise_std
        if c.seed_mode in ("noise_hidden", "zeros"):
            x[:, : c.visible_channels] = c.seed_visible_value
        n = self.seed_pos.shape[1]
        if n:  # freq_mode=seed: frequency ramp in the first n hidden channels, then hands off
            v = c.visible_channels
            x[:, v : v + n] = self.seed_pos.to(device=x.device, dtype=x.dtype).expand(batch, -1, -1, n_frames)
        return x

    def floor_state(self, batch: int, n_frames: int, device, log_floor: float) -> torch.Tensor:
        """Visible channel at the log-mel floor (true digital silence), hidden channels 0."""
        x = torch.zeros(batch, self.channels, self.n_mels, n_frames, device=device)
        x[:, : self.cfg.visible_channels] = (log_floor - self.cfg.visible_offset) / self.cfg.visible_scale
        return x

    @property
    def ramp_channels(self) -> slice:
        """State channels that freq_mode=seed writes the frequency ramp into (empty otherwise)."""
        v = self.cfg.visible_channels
        return slice(v, v + self.seed_pos.shape[1])

    def damage_fill(self, kind: str, batch: int, n_frames: int, device, log_floor: float | None = None,
                    state: torch.Tensor | None = None) -> torch.Tensor:
        """What a damaged region is overwritten with (NOTES.md §11):
          seed            - a fresh seed (under freq_mode=seed this hands the ramp back)
          floor           - visible = log-mel floor, hidden = 0: erases the texture AND the ramp
          floor_keep_ramp - as floor, but the ramp channel(s) keep `state`'s current values,
                            i.e. the texture is erased and the positional scaffold is not.
                            Identical to floor when there are no ramp channels (none/fixed).
          zeros           - all channels 0 (a mid-loud block; stage-1 default, ablation only)"""
        if kind == "seed":
            return self.seed(batch, n_frames, device)
        if kind in ("floor", "floor_keep_ramp"):
            if log_floor is None:
                raise ValueError(f"damage fill {kind!r} needs log_floor (the grid's MelSpec.log_floor)")
            fill = self.floor_state(batch, n_frames, device, log_floor)
            if kind == "floor_keep_ramp":
                if state is None:
                    raise ValueError("damage fill 'floor_keep_ramp' needs the current state")
                r = self.ramp_channels
                fill[:, r] = state[:, r].to(fill.dtype)
            return fill
        if kind == "zeros":
            return torch.zeros(batch, self.channels, self.n_mels, n_frames, device=device)
        raise ValueError(f"unknown damage fill {kind!r}")

    def to_logmel(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, F, T] state -> [B, F, T] log-mel in the grid's convention (no flooring)."""
        return x[:, 0] * self.cfg.visible_scale + self.cfg.visible_offset

    def from_logmel(self, logmel: torch.Tensor) -> torch.Tensor:
        return (logmel - self.cfg.visible_offset) / self.cfg.visible_scale

    # ---- dynamics ----------------------------------------------------------------------

    def update(self, x: torch.Tensor) -> torch.Tensor:
        p = self.perception(x)
        if self.freq_pos.shape[1]:
            pos = self.freq_pos.to(p.dtype).expand(p.shape[0], -1, -1, p.shape[-1])
            p = torch.cat([p, pos], dim=1)
        return self.fc2(F.relu(self.fc1(p)))

    def step(self, x: torch.Tensor, fire_mask: torch.Tensor | None = None) -> torch.Tensor:
        dx = self.update(x)
        if fire_mask is None and self.cfg.fire_rate < 1.0:
            fire_mask = torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) < self.cfg.fire_rate
        if fire_mask is not None:
            dx = dx * fire_mask.to(dx.dtype)
        x = x + dx
        if self.cfg.state_clip is not None:
            x = x.clamp(-self.cfg.state_clip, self.cfg.state_clip)
        return x

    def _segment(self, x: torch.Tensor, n: int) -> torch.Tensor:
        for _ in range(n):
            x = self.step(x)
        return x

    def forward(self, x: torch.Tensor, n_steps: int, ckpt_every: int = 0) -> torch.Tensor:
        """Roll out `n_steps`. With ckpt_every > 0 and grad enabled, activations are kept only
        at segment boundaries and recomputed in backward. RNG state (fire masks) is restored on
        recompute (preserve_rng_state), so gradients are identical to the non-checkpointed run."""
        if ckpt_every <= 0 or not torch.is_grad_enabled():
            return self._segment(x, n_steps)
        done = 0
        while done < n_steps:
            n = min(ckpt_every, n_steps - done)
            x = checkpoint(self._segment, x, n, use_reentrant=False, preserve_rng_state=True)
            done += n
        return x


# --------------------------------------------------------------------------------------
# Sample pool
# --------------------------------------------------------------------------------------

_DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


class SamplePool:
    """P states [P, C, F, T] kept on device in reduced precision, plus each state's last loss.

    The stored loss of an entry is the loss of exactly the state stored there (computed on
    the rollout that produced it), so "replace the highest-loss sample" needs no extra
    judge forward. Fresh seeds have loss +inf and are therefore never damaged.
    """

    def __init__(self, states: torch.Tensor, store_dtype: str = "float16"):
        self.dtype = _DTYPES[store_dtype]
        self.states = states.to(self.dtype)
        self.losses = torch.full((states.shape[0],), float("inf"), device=states.device)

    def __len__(self) -> int:
        return self.states.shape[0]

    @property
    def nbytes(self) -> int:
        return self.states.numel() * self.states.element_size()

    def sample(self, batch: int, generator: torch.Generator) -> torch.Tensor:
        return torch.randperm(len(self), generator=generator)[:batch].to(self.states.device)

    def get(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.states[idx].float(), self.losses[idx].clone()

    def commit(self, idx: torch.Tensor, x: torch.Tensor, losses: torch.Tensor) -> None:
        if idx.unique().numel() != idx.numel():
            raise ValueError("duplicate pool indices in commit")
        self.states[idx] = x.detach().to(self.dtype)
        self.losses[idx] = losses.detach().float().to(self.losses.device)

    def state_dict(self) -> dict:
        return {"states": self.states.cpu(), "losses": self.losses.cpu()}

    def load_state_dict(self, d: dict) -> None:
        if d["states"].shape != self.states.shape:
            raise ValueError(f"pool shape mismatch: checkpoint {tuple(d['states'].shape)} vs {tuple(self.states.shape)}")
        self.states.copy_(d["states"].to(self.states.device, self.dtype))
        self.losses.copy_(d["losses"].to(self.losses.device))


# --------------------------------------------------------------------------------------
# Damage (Growing NCA Exp. 3, adapted: time masks and frequency-band masks)
# --------------------------------------------------------------------------------------


def damage_mask(
    batch: int, n_mels: int, n_frames: int, cfg: PoolConfig, generator: torch.Generator, device
) -> torch.Tensor:
    """[batch, 1, F, T] bool, True = damaged. Each sample gets one mask of a random kind."""
    m = torch.zeros(batch, 1, n_mels, n_frames, dtype=torch.bool)
    for b in range(batch):
        kind = cfg.damage_kinds[int(torch.randint(len(cfg.damage_kinds), (1,), generator=generator))]
        if kind == "time":
            w = int(torch.randint(1, max(2, int(cfg.damage_time_max_frac * n_frames) + 1), (1,), generator=generator))
            s = int(torch.randint(n_frames, (1,), generator=generator))
            cols = (torch.arange(w) + s) % n_frames  # circular, like the grid
            m[b, :, :, cols] = True
        else:
            h = int(torch.randint(1, max(2, int(cfg.damage_freq_max_frac * n_mels) + 1), (1,), generator=generator))
            s = int(torch.randint(0, n_mels - h + 1, (1,), generator=generator))
            m[b, :, s : s + h, :] = True
    return m.to(device)


def apply_damage(x: torch.Tensor, mask: torch.Tensor, fill: torch.Tensor | None) -> torch.Tensor:
    fill = torch.zeros_like(x) if fill is None else fill
    return torch.where(mask, fill, x)


# --------------------------------------------------------------------------------------
# Training step
# --------------------------------------------------------------------------------------


def overflow_penalty(x: torch.Tensor, bound: float) -> torch.Tensor:
    """Per-sample: excess |state| beyond `bound`, summed over channels, averaged over cells."""
    excess = (x - x.clamp(-bound, bound)).abs()
    return excess.sum(dim=1).mean(dim=(1, 2))


def normalise_gradients(params, mode: str, eps: float, clip: float) -> float:
    """Returns the pre-normalisation global grad norm (for logging)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.norm(torch.stack([g.detach().float().norm() for g in grads])).item()
    if mode == "per_param":  # Growing NCA: each variable's gradient scaled to unit norm
        for g in grads:
            g.div_(g.norm() + eps)
    elif mode == "clip":
        torch.nn.utils.clip_grad_norm_(params, clip)
    return total


@dataclass
class StepResult:
    loss: float
    texture: float
    overflow: float
    grad_norm: float
    n_steps: int
    skipped: bool
    n_nonfinite: int
    pool_loss_mean: float


def train_step(
    model: SoundNCA,
    pool: SamplePool,
    objective,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg,  # Config
    step: int,
    gen: torch.Generator,
) -> StepResult:
    pc, tc = cfg.pool, cfg.train
    device = pool.states.device
    n_frames = pool.states.shape[-1]

    idx = pool.sample(pc.batch_size, gen)
    x, prev_loss = pool.get(idx)
    order = torch.argsort(prev_loss, descending=True)  # worst first (fresh seeds = inf)
    idx, x, prev_loss = idx[order], x[order], prev_loss[order]
    if pc.replace_worst:
        x[: pc.replace_worst] = model.seed(pc.replace_worst, n_frames, device)
    if pc.damage_n and step >= pc.damage_start_step:
        k = pc.damage_n
        tail = slice(pc.batch_size - k, pc.batch_size)  # lowest-loss samples
        fresh = torch.isfinite(prev_loss[tail]).to(device).view(-1, 1, 1, 1)  # never damage fresh seeds
        mask = damage_mask(k, model.n_mels, n_frames, pc, gen, device) & fresh
        log_floor = objective.spec.log_floor if pc.damage_fill.startswith("floor") else None
        fill = model.damage_fill(pc.damage_fill, k, n_frames, device, log_floor, state=x[tail])
        x[tail] = apply_damage(x[tail], mask, fill)

    n_steps = int(torch.randint(tc.rollout_min, tc.rollout_max + 1, (1,), generator=gen))
    use_amp = tc.amp and device.type == "cuda"
    amp_dtype = _DTYPES[tc.amp_dtype]

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        y = model(x, n_steps, ckpt_every=tc.grad_ckpt_every)
    y = y.float()
    flat = y.detach().flatten(1)
    finite = torch.isfinite(flat).all(dim=1) & (flat.abs().amax(dim=1) <= cfg.loss.reseed_bound)
    n_bad = int((~finite).sum())
    if n_bad:
        # A diverged sample (NaN/inf, or beyond loss.reseed_bound): do not let it reach the
        # judge (whose convention check would raise) or the pool. Re-seed those entries, skip
        # this update, keep going. Logged as `nonfinite`; a persistently non-zero count means
        # the run is unhealthy (raise overflow_weight or lower lr).
        y = torch.where(finite.view(-1, 1, 1, 1), y, model.seed(y.shape[0], n_frames, device))
        y = y.detach()
        losses = torch.where(finite, prev_loss.to(device), torch.full_like(prev_loss.to(device), float("inf")))
        pool.commit(idx, y, losses)
        return StepResult(float("nan"), float("nan"), float("nan"), 0.0, n_steps, True, n_bad, _finite_mean(pool.losses))

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        tex = objective(model.to_logmel(y))  # [B]
    ovf = overflow_penalty(y, cfg.loss.overflow_bound)
    per_sample = tex.float() + cfg.loss.overflow_weight * ovf
    loss = per_sample.mean()

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gnorm = normalise_gradients(list(model.parameters()), tc.grad_norm, tc.grad_norm_eps, tc.grad_clip)
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = scaler.is_enabled() and scaler.get_scale() < scale_before

    pool.commit(idx, y, per_sample)
    return StepResult(
        float(loss.detach()), float(tex.detach().mean()), float(ovf.detach().mean()), gnorm, n_steps, bool(skipped), 0, _finite_mean(pool.losses)
    )


def _finite_mean(t: torch.Tensor) -> float:
    f = t[torch.isfinite(t)]
    return float(f.mean()) if f.numel() else float("nan")
