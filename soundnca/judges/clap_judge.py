"""CLAP judge (LAION-CLAP, Wu et al. ICASSP 2023) via `transformers.ClapModel`.

Not `laion-clap`: that package pins old numpy/transformers and cannot share an environment
with the rest of the code, and a separate-process scorer cannot carry gradients. The HF port
loads the same LAION weights (NOTES.md §17).

Front end (re-implemented in torch, NOTES.md §23)
----------------------------------------------------
`ClapFeatureExtractor` computes its log-mel in NUMPY, so it is not differentiable. For the
unfused checkpoints (`truncation="rand_trunc"`) it is:
    48 kHz, n_fft = win = 1024 (periodic Hann), hop 480, centred with reflect padding,
    |X|^2, 64 SLANEY mels 50-14000 Hz (slaney area norm), 10*log10(max(x, 1e-10)),
    10 s = 480000 samples -> 1001 frames, laid out [B, 1, 1001, 64].
`CLAP_MEL_SPEC` + `audio.MelTransform` reproduce it (tests/test_clap.py pins the difference
against the HF extractor). The HTSAT encoder then batch-norms each mel bin, bicubically
stretches 1001 -> 1024 frames and folds time into a 256x256 "image" -- so CLAP only ever
sees exactly 10 s of audio, which is why input length is a real decision (below).

Input length (`time_mode`, NOTES.md §22)
-----------------------------------------
  loop  [default] the input must be ONE PERIOD of a loop (`WaveTensor.periodic`); it is
        tiled to 10 s. The NCA's circular grid through the circular vocoder is periodic by
        construction; references are crossfaded loops (audio.reference_loops). Both sides
        are therefore tiled seamlessly, and no splice exists in either.
  pad   one copy, zero-padded to 10 s (HF's `padding="pad"`). Also symmetric (no tiling at
        all) but ~75 % of CLAP's input is digital silence, which is out of distribution.
HF's own default, `repeatpad` on raw crops, is deliberately NOT offered: it tiles the
reference with splice discontinuities the generator cannot produce (the §14 asymmetry).

Outputs
-------
  embed        the 512-d projected, L2-normalised audio embedding (= get_audio_features)
  text_embed   the 512-d projected, L2-normalised text embedding (prompt matching)
  texture_stats Gram matrices of the HTSAT stage outputs (before patch merging), over all
               time-frequency positions, parameter-free LayerNorm'd as for AST (§14)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..audio import MelSpec, MelTransform
from .base import Domain, Judge, WaveTensor, gram

CLAP_MEL_SPEC = MelSpec(
    sample_rate=48000,
    n_fft=1024,
    win_length=1024,
    hop_length=480,
    n_mels=64,
    f_min=50.0,
    f_max=14000.0,
    mel_scale="slaney",
    window="hann_periodic",
    preemphasis=0.0,
    remove_dc=False,
    center=True,
    log="db",
    floor=1e-10,
    power=2.0,
)
DEFAULT_CHECKPOINT = "laion/clap-htsat-unfused"
MAX_SECONDS = 10


class CLAPJudge(Judge):
    name = "clap"
    domain = Domain.WAVE
    supports_text = True

    def __init__(
        self,
        checkpoint: str | None = DEFAULT_CHECKPOINT,
        time_mode: str = "loop",
        stages: tuple[int, ...] = (0, 1, 2, 3),
        stage_weights: tuple[float, ...] | None = None,
        gram_norm: str = "layernorm",
        config_overrides: dict | None = None,
        cache_dir: str | None = None,
    ):
        """`checkpoint=None` builds a randomly initialised model from `config_overrides`
        (tests only: shapes and conventions without the 600 MB download)."""
        super().__init__()
        from transformers import ClapConfig, ClapModel

        if checkpoint is not None:
            self.model = ClapModel.from_pretrained(checkpoint, cache_dir=cache_dir)
        else:
            ov = dict(config_overrides or {})
            cfg = ClapConfig(audio_config=ov.get("audio_config", {}), text_config=ov.get("text_config", {}),
                             projection_dim=ov.get("projection_dim", 512))
            self.model = ClapModel(cfg)
        self.checkpoint = checkpoint
        self.cache_dir = cache_dir
        ac = self.model.config.audio_config
        if getattr(ac, "enable_fusion", False):
            raise ValueError("fused CLAP checkpoints are not supported (their front end crops/fuses randomly)")
        if ac.num_mel_bins != CLAP_MEL_SPEC.n_mels:
            raise ValueError(f"checkpoint expects {ac.num_mel_bins} mels, front end produces {CLAP_MEL_SPEC.n_mels}")
        if time_mode not in ("loop", "pad"):
            raise ValueError(f"unknown CLAP time_mode {time_mode!r} (loop | pad); see NOTES.md §22")
        self.time_mode = time_mode
        n_stages = len(ac.depths)
        if not stages or min(stages) < 0 or max(stages) >= n_stages:
            raise ValueError(f"CLAP stages {stages} out of range for {n_stages} HTSAT stages")
        self.stages = tuple(sorted(int(s) for s in stages))
        self.stage_weights = tuple(stage_weights) if stage_weights is not None else (1.0,) * len(self.stages)
        if len(self.stage_weights) != len(self.stages):
            raise ValueError("stage_weights must match stages")
        if gram_norm not in ("layernorm", "none"):
            raise ValueError(f"unknown gram_norm {gram_norm!r}")
        self.gram_norm = gram_norm
        self.frontend = MelTransform(CLAP_MEL_SPEC)
        self.max_samples = MAX_SECONDS * CLAP_MEL_SPEC.sample_rate
        self._tokenizer = None
        self.freeze()

    # ---- conventions -------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        return CLAP_MEL_SPEC.sample_rate

    @property
    def wants_loop_reference(self) -> bool:
        return True

    @property
    def frontend_spec(self) -> MelSpec:
        return CLAP_MEL_SPEC

    def check_input(self, x) -> None:
        super().check_input(x)
        if x.n_samples > self.max_samples:
            raise ValueError(f"clap: {x.n_samples} samples exceeds {MAX_SECONDS} s; crop explicitly")
        if self.time_mode == "loop" and not x.periodic:
            raise ValueError(
                "clap(time_mode=loop) tiles its input, so the input must be one period of a seamless loop "
                "(WaveTensor.periodic). Tiling an ordinary crop inserts splices the NCA cannot produce: "
                "build references with audio.reference_loops (NOTES.md §22)."
            )

    def model_input_shape(self, batch: int, n_frames: int | None = None) -> tuple[int, ...]:
        return (batch, 1, CLAP_MEL_SPEC.n_frames(self.max_samples), CLAP_MEL_SPEC.n_mels)

    def fill_to_length(self, x: WaveTensor) -> torch.Tensor:
        """[B, N] -> [B, 480000]: tiled (loop) or zero-padded (pad)."""
        self.check_input(x)
        w = x.data
        if self.time_mode == "loop":
            reps = -(-self.max_samples // w.shape[-1])
            return w.repeat(1, reps)[:, : self.max_samples]
        return F.pad(w, (0, self.max_samples - w.shape[-1]))

    def model_input(self, x: WaveTensor) -> torch.Tensor:
        """WaveTensor @ 48 kHz -> HTSAT input_features [B, 1, 1001, 64] (dB log-mel)."""
        mel = self.frontend(self.fill_to_length(x))  # [B, 64, 1001]
        return mel.transpose(1, 2).unsqueeze(1)

    # ---- forward -----------------------------------------------------------------------

    def _encode(self, feats: torch.Tensor, hidden: bool):
        return self.model.audio_model.audio_encoder(
            feats, output_hidden_states=hidden, output_hidden_states_before_downsampling=hidden
        )

    def texture_stats(self, x: WaveTensor) -> list[torch.Tensor]:
        out = self._encode(self.model_input(x), hidden=True)
        hs = out.hidden_states  # (patch embed, stage 0, ..., stage S-1), each [B, C, H, W]
        stats = []
        for s in self.stages:
            h = hs[s + 1]
            with torch.autocast(device_type=h.device.type, enabled=False):
                tok = h.float().flatten(2).transpose(1, 2)  # [B, H*W, C]
                if self.gram_norm == "layernorm":
                    tok = F.layer_norm(tok, (tok.shape[-1],))
                stats.append(gram(tok))
        return stats

    def stat_names(self) -> list[str]:
        return [f"clap_s{s}" for s in self.stages]

    def stat_weights(self) -> list[float]:
        return list(self.stage_weights)

    def embed(self, x: WaveTensor) -> torch.Tensor:
        pooled = self._encode(self.model_input(x), hidden=False).pooler_output
        return F.normalize(self.model.audio_projection(pooled).float(), dim=-1)

    def text_embed(self, prompts: list[str]) -> torch.Tensor:
        if self._tokenizer is None:
            if self.checkpoint is None:
                raise RuntimeError("text_embed needs a pretrained checkpoint (tokenizer)")
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, cache_dir=self.cache_dir)
        tok = self._tokenizer(list(prompts), padding=True, return_tensors="pt").to(self.model.device)
        out = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        return F.normalize(self.model.text_projection(out.pooler_output).float(), dim=-1)
