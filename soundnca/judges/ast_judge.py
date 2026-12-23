"""AST judge (Gong et al., Interspeech 2021), via HuggingFace transformers.

Input convention (asserted, not assumed)
----------------------------------------
The HF checkpoints were trained on `ASTFeatureExtractor` features, which are
`torchaudio.compliance.kaldi.fbank(wave, sample_frequency=16000, window_type="hanning",
num_mel_bins=128)` of FLOAT audio in [-1, 1] (not int16-scaled), then normalised as
(x - (-4.2677393)) / (2 * 4.5689974), laid out [B, time=1024, freq=128].
`AST_MEL_SPEC` below is that front end expressed as a MelSpec; `audio.MelTransform` with
this spec reproduces the HF features to ~1e-3 (tests/test_audio.py).

Lengths
-------
The AudioSet checkpoint has position embeddings for exactly `max_length`=1024 frames.
Three ways to feed a shorter grid (config `time_mode`, NOTES.md §14):
  crop_posemb truncate the time position embeddings to the grid length, as the AST paper
              does for ESC-50 fine-tuning. Nothing is tiled, so generator and reference
              crops are treated identically. ~4x cheaper.                       [default]
  tile        repeat the grid to 1024 frames. The NCA's circular grid tiles seamlessly but
              an ordinary reference crop does NOT: tiling it inserts splice transients the
              generator structurally cannot produce, i.e. a biased target. So under `tile`
              references MUST be crossfaded loops (`wants_loop_reference`; the experiment
              builder does this automatically with data.reference_mode=auto). Ablation only.
  pad         zero-pad the log-mel to 1024 before normalising, as ASTFeatureExtractor does
              for short clips. Most tokens see padding.

Two paths (NOTES.md §25)
------------------------
  ASTJudge      mel-direct: the kaldi16k grid IS AST's input convention (stage 1).
  ASTWaveJudge  waveform: vocos24k grid -> Vocos -> 16 kHz -> Kaldi fbank (torch) -> AST,
                so AST is reached through the same vocoder as CLAP and PANNs (stage 2).

Texture statistics
------------------
For each selected layer l: patch tokens H_l [B, N, 768] (CLS/distillation tokens dropped),
optionally parameter-free LayerNorm'd (ViT residual streams have a few huge-magnitude
dimensions that would otherwise dominate every Gram matrix), then G_l = H^T H / N.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..audio import MelSpec, MelTransform
from .base import Domain, Judge, MelConventionError, MelTensor, WaveTensor, gram

AST_MEL_SPEC = MelSpec(
    sample_rate=16000,
    n_fft=512,
    win_length=400,
    hop_length=160,
    n_mels=128,
    f_min=20.0,
    f_max=None,
    mel_scale="kaldi",
    window="hann_symmetric",
    preemphasis=0.97,
    remove_dc=True,
    center=False,
    log="ln",
    floor=1.1920928955078125e-07,
)
AST_MEAN = -4.2677393
AST_STD = 4.5689974
DEFAULT_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"


def _layers(model) -> torch.nn.ModuleList:
    """Transformer blocks across transformers versions (5.x: model.layers, 4.x: encoder.layer)."""
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        return model.encoder.layer
    raise AttributeError("cannot locate AST transformer blocks; transformers version unsupported")


class ASTJudge(Judge):
    name = "ast"
    domain = Domain.MEL

    def __init__(
        self,
        checkpoint: str | None = DEFAULT_CHECKPOINT,
        layers: tuple[int, ...] = (1, 3, 5, 7, 9, 11),
        layer_weights: tuple[float, ...] | None = None,
        time_mode: str = "crop_posemb",
        n_frames: int | None = None,
        gram_norm: str = "layernorm",
        attn_implementation: str = "sdpa",
        config_overrides: dict | None = None,
        cache_dir: str | None = None,
    ):
        """`checkpoint=None` builds a randomly initialised model from `config_overrides`
        (tests only: lets the adapter/shape logic be exercised without a 350 MB download)."""
        super().__init__()
        from transformers import ASTConfig, ASTModel

        if checkpoint is not None:
            self.model = ASTModel.from_pretrained(
                checkpoint, attn_implementation=attn_implementation, cache_dir=cache_dir
            )
        else:
            cfg = ASTConfig(**(config_overrides or {}))
            cfg._attn_implementation = attn_implementation
            self.model = ASTModel(cfg)
        c = self.model.config
        self.max_length = int(c.max_length)
        self.f_patches = (c.num_mel_bins - c.patch_size) // c.frequency_stride + 1
        self._spec = MelSpec(**{**AST_MEL_SPEC.__dict__, "n_mels": int(c.num_mel_bins)})
        if time_mode not in ("tile", "pad", "crop_posemb"):
            raise ValueError(f"unknown AST time_mode {time_mode!r}")
        self.time_mode = time_mode
        if gram_norm not in ("layernorm", "none"):
            raise ValueError(f"unknown gram_norm {gram_norm!r}")
        self.gram_norm = gram_norm
        n_blocks = len(_layers(self.model))
        if not layers or min(layers) < 0 or max(layers) >= n_blocks:
            raise ValueError(f"AST layers {layers} out of range for {n_blocks} blocks")
        self.layers = tuple(sorted(int(l) for l in layers))
        self.layer_weights = tuple(layer_weights) if layer_weights is not None else (1.0,) * len(self.layers)
        if len(self.layer_weights) != len(self.layers):
            raise ValueError("layer_weights must match layers")

        self.n_frames = n_frames
        if time_mode == "crop_posemb":
            if n_frames is None:
                raise ValueError("time_mode=crop_posemb needs n_frames (the grid length) at construction")
            self._crop_position_embeddings(n_frames)
        self.freeze()

    # ---- conventions -------------------------------------------------------------------

    @property
    def mel_spec(self) -> MelSpec:
        return self._spec

    @property
    def wants_loop_reference(self) -> bool:
        return self.time_mode == "tile"

    def _t_patches(self, frames: int) -> int:
        c = self.model.config
        return (frames - c.patch_size) // c.time_stride + 1

    def _crop_position_embeddings(self, n_frames: int) -> None:
        c = self.model.config
        if n_frames > self.max_length:
            raise ValueError(f"crop_posemb: grid of {n_frames} frames is longer than max_length {self.max_length}")
        if (n_frames - c.patch_size) % c.time_stride != 0:
            # not fatal (the conv just drops a few frames), but then the right edge of the grid
            # is invisible to the judge, which breaks circular symmetry. Refuse.
            raise ValueError(
                f"crop_posemb: n_frames={n_frames} must satisfy (n - {c.patch_size}) % {c.time_stride} == 0 "
                f"so every frame is covered (e.g. 256 = 16 + 24*10 works, 250 does not)"
            )
        emb = self.model.embeddings
        pos = emb.position_embeddings.data
        t_full = self._t_patches(self.max_length)
        t_new = self._t_patches(n_frames)
        grid = pos[:, 2:].reshape(1, self.f_patches, t_full, -1)  # patches are frequency-major
        new = torch.cat([pos[:, :2], grid[:, :, :t_new].reshape(1, self.f_patches * t_new, -1)], dim=1)
        emb.position_embeddings = torch.nn.Parameter(new.contiguous(), requires_grad=False)

    def check_frames(self, n_frames: int) -> None:
        if self.time_mode == "crop_posemb":
            if n_frames != self.n_frames:
                raise MelConventionError(
                    f"ast(crop_posemb) was built for {self.n_frames} frames, got {n_frames}"
                )
        elif n_frames > self.max_length:
            raise MelConventionError(
                f"ast: {n_frames} frames exceeds max_length {self.max_length}; crop the grid explicitly"
            )

    def model_input_shape(self, batch: int, n_frames: int) -> tuple[int, ...]:
        t = n_frames if self.time_mode == "crop_posemb" else self.max_length
        return (batch, t, self._spec.n_mels)

    def model_input(self, x: MelTensor) -> torch.Tensor:
        """MelTensor [B, 128, T] (Kaldi ln-power) -> AST input_values [B, T', 128]."""
        self.check_input(x)
        z = x.data
        t = z.shape[-1]
        if self.time_mode == "tile" and t < self.max_length:
            reps = -(-self.max_length // t)
            z = z.repeat(1, 1, reps)[..., : self.max_length]
        elif self.time_mode == "pad" and t < self.max_length:
            z = F.pad(z, (0, self.max_length - t), value=0.0)  # HF pads log-mel with 0, then normalises
        z = (z - AST_MEAN) / (2.0 * AST_STD)
        return z.transpose(1, 2).contiguous()

    # ---- forward -----------------------------------------------------------------------

    def _hidden_states(self, inp: torch.Tensor, upto: int) -> list[torch.Tensor]:
        h = self.model.embeddings(inp)
        blocks = _layers(self.model)
        out = []
        for blk in blocks[: upto + 1]:
            r = blk(h)
            h = r[0] if isinstance(r, tuple) else r
            out.append(h)
        return out

    def texture_stats(self, x: MelTensor) -> list[torch.Tensor]:
        inp = self.model_input(x)
        hs = self._hidden_states(inp, max(self.layers))
        stats = []
        for l in self.layers:
            tok = hs[l][:, 2:]
            with torch.autocast(device_type=tok.device.type, enabled=False):
                tok = tok.float()
                if self.gram_norm == "layernorm":
                    tok = F.layer_norm(tok, (tok.shape[-1],))
                stats.append(gram(tok))
        return stats

    def stat_names(self) -> list[str]:
        return [f"ast_l{l}" for l in self.layers]

    def stat_weights(self) -> list[float]:
        return list(self.layer_weights)

    def embed(self, x: MelTensor) -> torch.Tensor:
        """Mean of the final-LayerNorm'd CLS and distillation tokens (= HF pooler_output)."""
        inp = self.model_input(x)
        hs = self._hidden_states(inp, len(_layers(self.model)) - 1)
        seq = self.model.layernorm(hs[-1])
        return (seq[:, 0] + seq[:, 1]) / 2


class ASTWaveJudge(Judge):
    """AST reached from a waveform: 16 kHz audio -> Kaldi fbank (audio.MelTransform with
    AST_MEL_SPEC, differentiable) -> ASTJudge. Periodic inputs are framed circularly, giving
    exactly N/160 frames that tile seamlessly; with the vocos24k grid at T=240 frames that is
    40960 samples -> 256 Kaldi frames, the same token geometry as the stage-1 grid."""

    name = "ast_wave"
    domain = Domain.WAVE

    def __init__(self, n_samples: int | None = None, **ast_kwargs):
        super().__init__()
        if n_samples is not None and n_samples % AST_MEL_SPEC.hop_length:
            raise ValueError(
                f"ast_wave: {n_samples} samples at 16 kHz is not a whole number of 10 ms frames; "
                "choose nca.grid_frames so that the grid's duration is a multiple of 10 ms"
            )
        n_frames = None if n_samples is None else n_samples // AST_MEL_SPEC.hop_length
        ast_kwargs.setdefault("n_frames", n_frames)
        self.ast = ASTJudge(**ast_kwargs)
        self.frontend = MelTransform(AST_MEL_SPEC)
        self.n_samples = n_samples
        self.freeze()

    @property
    def sample_rate(self) -> int:
        return AST_MEL_SPEC.sample_rate

    @property
    def frontend_spec(self) -> MelSpec:
        return AST_MEL_SPEC

    def check_input(self, x) -> None:
        super().check_input(x)
        if self.ast.time_mode != "pad" and not x.periodic:
            raise ValueError(
                f"ast_wave(time_mode={self.ast.time_mode}) needs periodic input (one loop period): the vocoder "
                "path and looped references provide it. Non-periodic Kaldi framing would drop edge frames."
            )

    def to_mel(self, x: WaveTensor) -> MelTensor:
        self.check_input(x)
        return MelTensor(self.frontend(x.data, circular=x.periodic), AST_MEL_SPEC)

    def model_input(self, x: WaveTensor) -> torch.Tensor:
        return self.ast.model_input(self.to_mel(x))

    def model_input_shape(self, batch: int, n_frames: int | None = None) -> tuple[int, ...]:
        return self.ast.model_input_shape(batch, n_frames or self.ast.n_frames)

    def texture_stats(self, x: WaveTensor) -> list[torch.Tensor]:
        return self.ast.texture_stats(self.to_mel(x))

    def stat_names(self) -> list[str]:
        return self.ast.stat_names()

    def stat_weights(self) -> list[float]:
        return self.ast.stat_weights()

    def embed(self, x: WaveTensor) -> torch.Tensor:
        return self.ast.embed(self.to_mel(x))
