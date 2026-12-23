"""PANNs CNN14 judge (Kong et al., IEEE/ACM TASLP 2020), the second waveform-domain judge.

Why PANNs rather than BEATs (NOTES.md §24): the CNN14 weights are a versioned Zenodo record
(DOI 10.5281/zenodo.3987831, CC-BY 4.0) with a published md5, so the download is pinned and
verifiable; BEATs weights are distributed through expiring cloud-storage links and its code
is not in any maintained package. CNN14 is also a plain CNN (6 VGG-style blocks), so the
torch path is ~40 lines, has no tokenisation or patch geometry, accepts any input length,
and its conv feature maps are the classic Gatys-style texture representation. BEATs would
add a second transformer, which AST and CLAP already cover.

Front end (re-implemented in torch, pinned against the checkpoint)
-------------------------------------------------------------------
torchlibrosa's Spectrogram + LogmelFilterBank as configured for CNN14 at 32 kHz:
    n_fft = win = 1024 (periodic Hann), hop 320, centred, reflect padding, |X|^2,
    64 SLANEY mels 50-14000 Hz (librosa.filters.mel), 10*log10(max(x, 1e-10)), ref 1.0.
The checkpoint STORES its STFT kernel and mel matrix; `_load` checks that ours equal them.

Note on bandwidth: the grid (Vocos, 24 kHz) has no content above 12 kHz, so CNN14's top
mel bands (12-14 kHz) see only resampling-filter leakage, for the generator and (with the
default `judge.reference_path: grid`) for the reference alike. The transparency experiment
reports this bandwidth effect separately from the vocoder effect.

Periodic inputs: with `WaveTensor.periodic`, the STFT frames the loop circularly and every
3x3 conv pads TIME circularly (frequency keeps zero padding), so the network sees a torus in
time -- exactly the NCA's geometry. With non-periodic input it is the original network.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..audio import MelSpec, MelTransform, analysis_window, mel_filterbank
from .base import Domain, Judge, MelConventionError, WaveTensor, gram

PANNS_MEL_SPEC = MelSpec(
    sample_rate=32000,
    n_fft=1024,
    win_length=1024,
    hop_length=320,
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
CNN14_URL = "https://zenodo.org/api/records/3987831/files/Cnn14_mAP=0.431.pth/content"
CNN14_FILE = "Cnn14_mAP=0.431.pth"
CNN14_MD5 = "541141fa2ee191a88f24a3219fff024e"
DEFAULT_CACHE = "~/.cache/soundnca/panns"
_WIDTHS = (64, 128, 256, 512, 1024, 2048)


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=0, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    @staticmethod
    def _pad(x: torch.Tensor, circular_time: bool) -> torch.Tensor:
        # layout [B, C, T, F]: freq always zero-padded; time circular for periodic inputs
        x = F.pad(x, (1, 1, 0, 0))
        return F.pad(x, (0, 0, 1, 1), mode="circular" if circular_time else "constant")

    def forward(self, x: torch.Tensor, circular_time: bool) -> torch.Tensor:
        """Returns the post-ReLU feature map BEFORE pooling (the texture representation)."""
        x = F.relu(self.bn1(self.conv1(self._pad(x, circular_time))))
        return F.relu(self.bn2(self.conv2(self._pad(x, circular_time))))


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_cnn14(cache_dir: str | None = None) -> Path:
    d = Path(cache_dir or DEFAULT_CACHE).expanduser()
    path = d / CNN14_FILE
    if path.exists():
        return path
    d.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"[panns] downloading {CNN14_URL} -> {path} (327 MB)")
    with urllib.request.urlopen(CNN14_URL) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    got = _md5(tmp)
    if got != CNN14_MD5:
        tmp.unlink()
        raise RuntimeError(f"CNN14 checkpoint md5 {got} != published {CNN14_MD5}; download corrupt")
    tmp.rename(path)
    return path


class PANNsJudge(Judge):
    name = "panns"
    domain = Domain.WAVE

    def __init__(
        self,
        checkpoint: str | None = "cnn14",
        blocks: tuple[int, ...] = (1, 2, 3, 4, 5),
        block_weights: tuple[float, ...] | None = None,
        gram_norm: str = "none",
        cache_dir: str | None = None,
        widths: tuple[int, ...] = _WIDTHS,
        n_classes: int = 527,
    ):
        """`checkpoint=None` builds a randomly initialised CNN14 (tests only; `widths` may
        then be shrunk). blocks are 1-based, as in the paper's conv_block1..6."""
        super().__init__()
        if len(widths) != 6:
            raise ValueError("CNN14 has 6 conv blocks")
        self.bn0 = nn.BatchNorm2d(PANNS_MEL_SPEC.n_mels)
        chans = (1, *widths)
        self.blocks = nn.ModuleList([_ConvBlock(chans[i], chans[i + 1]) for i in range(6)])
        self.fc1 = nn.Linear(widths[-1], widths[-1])
        self.fc_audioset = nn.Linear(widths[-1], n_classes)
        self.frontend = MelTransform(PANNS_MEL_SPEC)
        if not blocks or min(blocks) < 1 or max(blocks) > 6:
            raise ValueError(f"PANNs blocks {blocks} must be within 1..6")
        self.stat_blocks = tuple(sorted(int(b) for b in blocks))
        self.block_weights = tuple(block_weights) if block_weights is not None else (1.0,) * len(self.stat_blocks)
        if len(self.block_weights) != len(self.stat_blocks):
            raise ValueError("block_weights must match blocks")
        if gram_norm not in ("layernorm", "none"):
            raise ValueError(f"unknown gram_norm {gram_norm!r}")
        self.gram_norm = gram_norm
        if checkpoint is not None:
            if checkpoint != "cnn14":
                raise ValueError("only the published CNN14 (32 kHz, mAP 0.431) checkpoint is supported")
            self._load(fetch_cnn14(cache_dir))
        self.freeze()

    def _load(self, path: Path) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        # the checkpoint's own front end must be ours
        win = sd.pop("spectrogram_extractor.stft.conv_real.weight")[0, 0]  # DFT row k=0 = window
        sd.pop("spectrogram_extractor.stft.conv_imag.weight")
        melw = sd.pop("logmel_extractor.melW").T
        if (win - analysis_window(PANNS_MEL_SPEC)).abs().max() > 1e-6:
            raise MelConventionError("CNN14 checkpoint window differs from PANNS_MEL_SPEC")
        if (melw - mel_filterbank(PANNS_MEL_SPEC)).abs().max() > 1e-6:
            raise MelConventionError("CNN14 checkpoint mel matrix differs from PANNS_MEL_SPEC")
        remapped = {}  # conv_block{1..6}.* -> blocks.{0..5}.*
        for k, v in sd.items():
            if k.startswith("conv_block"):
                i = int(k[len("conv_block")]) - 1
                k = f"blocks.{i}." + k.split(".", 1)[1]
            remapped[k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        missing = [k for k in missing if not k.startswith("frontend.")]
        if missing or unexpected:
            raise RuntimeError(f"CNN14 weights do not match: missing {missing}, unexpected {unexpected}")

    # ---- conventions -------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        return PANNS_MEL_SPEC.sample_rate

    @property
    def wants_loop_reference(self) -> bool:
        return True

    @property
    def frontend_spec(self) -> MelSpec:
        return PANNS_MEL_SPEC

    def model_input(self, x: WaveTensor) -> torch.Tensor:
        """WaveTensor @ 32 kHz -> [B, 1, T, 64] dB log-mel (circularly framed if periodic)."""
        self.check_input(x)
        mel = self.frontend(x.data, circular=x.periodic)
        return mel.transpose(1, 2).unsqueeze(1)

    def model_input_shape(self, batch: int, n_samples: int, periodic: bool = True) -> tuple[int, ...]:
        t = n_samples // PANNS_MEL_SPEC.hop_length if periodic else PANNS_MEL_SPEC.n_frames(n_samples)
        return (batch, 1, t, PANNS_MEL_SPEC.n_mels)

    # ---- forward -----------------------------------------------------------------------

    def _features(self, x: WaveTensor, upto: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        h = self.model_input(x)
        h = self.bn0(h.transpose(1, 3)).transpose(1, 3)
        feats = []
        for i, blk in enumerate(self.blocks[:upto]):
            f = blk(h, circular_time=x.periodic)
            feats.append(f)
            h = F.avg_pool2d(f, 2) if i < 5 else f
        return feats, h

    def texture_stats(self, x: WaveTensor) -> list[torch.Tensor]:
        feats, _ = self._features(x, max(self.stat_blocks))
        out = []
        for b in self.stat_blocks:
            f = feats[b - 1]
            with torch.autocast(device_type=f.device.type, enabled=False):
                tok = f.float().flatten(2).transpose(1, 2)  # [B, T'*F', C]
                if self.gram_norm == "layernorm":
                    tok = F.layer_norm(tok, (tok.shape[-1],))
                out.append(gram(tok))
        return out

    def stat_names(self) -> list[str]:
        return [f"panns_b{b}" for b in self.stat_blocks]

    def stat_weights(self) -> list[float]:
        return list(self.block_weights)

    def _pooled(self, x: WaveTensor) -> torch.Tensor:
        _, h = self._features(x, 6)
        h = h.mean(dim=3)  # over frequency
        return h.amax(dim=2) + h.mean(dim=2)  # max + mean over time

    def embed(self, x: WaveTensor) -> torch.Tensor:
        """The 2048-d `embedding` of the PANNs paper (fc1 + ReLU)."""
        return F.relu(self.fc1(self._pooled(x)))

    def clipwise(self, x: WaveTensor) -> torch.Tensor:
        """AudioSet tag probabilities [B, 527] (sanity checks)."""
        return torch.sigmoid(self.fc_audioset(self.embed(x)))
