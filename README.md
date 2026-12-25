# soundnca — Sound-texture Neural Cellular Automata with foundation-model judges

Neural Cellular Automata that grow and regenerate **audio textures on a log-mel grid**,
trained against frozen audio models ("judges"):

* **reference matching:** match the texture statistics (Gram matrices) of a reference clip
  under a judge (Niklasson et al. 2021, moved from images to spectrograms);
* **prompt matching** (stage 3): maximise CLAP audio–text similarity to a prompt (ASAL).

The research question is whether different judges agree on what a good texture is: train
under judge A, score under B and C.

**Status: stage 2.**
- **Stage 1:** mel front end, NCA + sample pool + damage, the mel-Gram, McDermott-style and
  AST judges, training, checkpoint/resume, dry run, stability check, regeneration and
  length evaluation.
- **Stage 2:**
  - a second grid convention (Vocos, 24 kHz) with a differentiable, circular **Vocos**
    vocoder;
  - a differentiable resampler;
  - waveform judges **CLAP** (HF `ClapModel`, torch front end), **PANNs CNN14** and
    **AST-wave**;
  - the vocoder transparency control;
  - `freq_mode` none/seed/fixed;
  - damage fills seed/floor/zeros;
  - loop references;
  - split checkpoint/pool cadence;
  - the temporal diagnostic and the freq × perception sweep.
- **Still a stub:** the cross-judge matrix (stage 5).

**New to the project? Read [GUIDE.md](GUIDE.md)**: how it works and how to read every result.
Design decisions are in [NOTES.md](NOTES.md). Stage-1 users: read
[MIGRATION.md](MIGRATION.md). **Nothing has run on a GPU yet.** Run the dry-run cells first.

## Two grid conventions

The NCA's visible channel is a log-mel in exactly one named convention
(`configs/grid/*.yaml`; details in NOTES §1):

| grid | what | T | judges | configs |
|---|---|---|---|---|
| `kaldi16k` | AST's Kaldi fbank: 16 kHz, hop 160, 128 mels, ln power | 256 (2.56 s) | `melgram`, `mcdermott`, `ast` (mel-direct) | `configs/*.yaml`, `configs/stage1/` (exact stage-1 semantics) |
| `vocos24k` | Vocos' mel: 24 kHz, hop 256, 100 HTK mels, ln magnitude | 240 (2.56 s) | `melgram`, `mcdermott`, and through one shared Vocos: `ast_wave`, `clap`, `panns` | `configs/vocos/`, `configs/diagnose/`, `configs/smoke_vocos.yaml` |

Everything that goes into the cross-judge table runs on `vocos24k`. Every waveform judge
hears the NCA through the **same** vocoder, so vocoder artefacts are common to all judges
(NOTES §9). `kaldi16k` stays for stage-1 reproduction and for the mel-direct AST.

---

## Colab setup (exact cells)

Get the code onto Colab first, either by pushing this folder to a (private) GitHub repo or
by copying it to Drive as `MyDrive/soundnca/code`. Then run these cells in order.
`notebooks/colab.ipynb` contains the same cells.

**1. GPU and Drive**
```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
```

**2. Paths.** Runs and checkpoints go to Drive (they survive the session). The dataset goes
to local disk, because extracting 2000 files onto the Drive FUSE mount is very slow and the
~650 MB download takes under a minute.
```python
import os
DRIVE = '/content/drive/MyDrive/soundnca'
RUNS  = f'{DRIVE}/runs'
DATA  = '/content/data'
os.makedirs(RUNS, exist_ok=True)
os.environ['RUNS'], os.environ['DATA'] = RUNS, DATA
```

**3. Code** (use one of the two options)
```python
# (a) from GitHub
!git clone https://github.com/<you>/soundnca.git /content/soundnca
# (b) from Drive
# !cp -r /content/drive/MyDrive/soundnca/code /content/soundnca
%cd /content/soundnca
```

**4. Install.** Uses Colab's preinstalled CUDA torch, does **not** reinstall torch, and pins
only `transformers` (the one dependency whose internals we call, see NOTES §17).
```python
!pip install -q -e . "transformers==5.27.1"
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

**5. Self-test** (about 4 min; no downloads). If this fails, stop and fix the environment first.
```python
!python -m pytest -q
```

**6. Dry run.** Measures the full training step: checkpointed NCA rollout at the worst-case
length, then vocoder, resampler and judge, forward and backward. It reports peak GPU memory
and s/step **per judge**, plus the projected hours for `train.steps`. It writes nothing and
returns a non-zero exit code on OOM.
```python
# stage 1 grid
!python -m soundnca.train --config configs/ast_rain.yaml --dry-run data.root=$DATA
# stage 2 grid: every judge through the shared Vocos (downloads Vocos, CLAP, CNN14, AST once)
!python -m soundnca.train --config configs/vocos/clap_rain.yaml --dry-run data.root=$DATA \
    --dry-run-judges melgram mcdermott panns ast_wave clap
```
If it OOMs or is too slow, try these in order: `pool.batch_size=4`,
`train.grad_ckpt_every=4`, `judge.params.time_mode=pad` (CLAP), and fewer layers or blocks
(`judge.params.stages=[1,2,3]`, `judge.params.blocks=[1,2,3,4]`).

**7. Train.** Auto-resumes from the latest checkpoint in `RUNS/<run_name>` if one exists.
If the session dies, re-run cells 1–4 and this cell.
- **Checkpoints** (small) are written every `log.ckpt_every` = 250 steps.
- **The pool** (~1 GiB) is written every `log.pool_every` = 2000 steps, and at the end of
  each invocation.
- **Resume behaviour.** Resuming from a checkpoint without a pool works, but it prints a
  loud banner and re-seeds the pool (NOTES §27). To end a session on an exact resume point,
  use `--max-steps`.
```python
# stage 1 grid (kaldi16k)
!python -m soundnca.train --config configs/melgram_rain.yaml log.out_dir=$RUNS data.root=$DATA
!python -m soundnca.train --config configs/ast_rain.yaml     log.out_dir=$RUNS data.root=$DATA
# stage 2 grid (vocos24k): the cross-judge set
!python -m soundnca.train --config configs/vocos/melgram_rain.yaml  log.out_dir=$RUNS data.root=$DATA
!python -m soundnca.train --config configs/vocos/ast_wave_rain.yaml log.out_dir=$RUNS data.root=$DATA
!python -m soundnca.train --config configs/vocos/panns_rain.yaml    log.out_dir=$RUNS data.root=$DATA
!python -m soundnca.train --config configs/vocos/clap_rain.yaml     log.out_dir=$RUNS data.root=$DATA
```

**8. Monitor**
```python
%load_ext tensorboard
%tensorboard --logdir $RUNS
```

**9. Look and listen**
```python
from IPython.display import Image, Audio, display
run = f'{RUNS}/ast_rain/export'
display(Image(f'{run}/filmstrip.png'), Image(f'{run}/loss_curve.png'))
display(Audio(f'{run}/texture.wav'), Audio(f'{run}/reference_griffinlim.wav'))
# vocos24k runs: what the waveform judges hear
run = f'{RUNS}/clap_rain/export'
display(Audio(f'{run}/texture_vocos.wav'), Audio(f'{run}/reference_vocos.wav'))
```

**10. Stability past the training horizon, and regeneration**
```python
import glob
ck = sorted(glob.glob(f'{RUNS}/ast_rain/checkpoints/ckpt_*.pt'))[-1]
!python scripts/           stability_check.py, diagnose_temporal.py, sweep.py --ckpt "$ck" --steps 2000
!python -m soundnca.evaluate regenerate --ckpt "$ck" --fills seed floor floor_keep_ramp zeros
!python -m soundnca.evaluate length --ckpt "$ck" --factors 1 2 4 8
```

**11. Vocoder transparency** (stage 2, no NCA, about 5 min on GPU). How far Vocos alone moves
each judge, compared with the distance between texture classes. Run this before reading
anything into cross-judge differences (NOTES §26).
```python
!python -m soundnca.evaluate vocoder_transparency --config configs/vocos/clap_rain.yaml \
    --n-clips 40 --out $RUNS/vocoder_transparency data.root=$DATA
```

**12. Temporal diagnostic** (rain vs wind; 2 × 4000 steps). It trains the same config on
an impulsive and a smooth texture. For every judge it prints 2×2 loss matrices: NCA samples
× targets, and real held-out clips × targets.
```python
!python scripts/diagnose_temporal.py --config configs/diagnose/temporal_growing.yaml     log.out_dir=$RUNS data.root=$DATA
!python scripts/diagnose_temporal.py --config configs/diagnose/temporal_anisotropic.yaml log.out_dir=$RUNS data.root=$DATA
```

**13. Sweep: `freq_mode` × perception** (6 short runs on the synthetic texture, ~1 session;
resumable, and finished runs are skipped)
```python
!python scripts/sweep.py configs/sweeps/freq_x_perception.yaml log.out_dir=$RUNS
!cat $RUNS/freq_x_perception/summary.md
```

**Kaggle:** use `notebooks/kaggle.ipynb`. From the self-test on, its cells are the same as
the Colab ones; only setup and persistence differ:
- **Session options:** accelerator **GPU T4 x2** (not P100, which recent torch builds no
  longer support; cell 1 checks), and **Internet on**.
- **Where runs live.** Runs go to `/kaggle/working/runs`, which persists only as the
  output of a **Save Version**.
- **Resuming.** To resume in a later session, add the previous version as an input. Cell 2
  copies its `runs/` back, and training auto-resumes.
- **Session ends.** Use `--max-steps` so the session ends on a pool checkpoint, which keeps
  the resume exact.

---

## About the audio quality (read this before debugging it)

On the `kaldi16k` grid, all audio is reconstructed from log-mels with **Griffin-Lim** (non-negative
least-squares un-mel, then fast Griffin-Lim, then de-emphasis). Griffin-Lim invents phase, so
expect **phasiness, metallic ringing and smeared transients on every output**, including
the reference. This is expected and not an NCA bug; do not chase it.

* Always compare the NCA's `texture.wav` with `reference_griffinlim.wav`, which is the
  reference put through the *same* mel → Griffin-Lim path. Do not compare it with the
  original recording.
* Judge results by the **spectrogram filmstrips and the judge losses**. Audio is for
  qualitative checks only at this stage.
* Griffin-Lim is never on the loss path (it runs under `no_grad`).
* On the `vocos24k` grid, exports also contain `texture_vocos.wav` and
  `reference_vocos.wav`: the grid through the shared Vocos. That is what the waveform
  judges hear, and it sounds much better (1.1 dB mean mel error on real clips). Compare
  those two with each other.
* `texture.wav` is the circular grid tiled 3×, so you can also hear whether the loop seam
  is inaudible.

---

## Local install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-torch.txt      # or a CUDA build from download.pytorch.org
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest -q                         # 128 tests, 1–4 min on CPU, no downloads
SOUNDNCA_SLOW=1 python -m pytest -q         # + pretrained AST, Vocos, CLAP, CNN14 (~1.5 GB once)
python -m soundnca.train --config configs/smoke.yaml        # ~20 s CPU smoke run, kaldi16k
python -m soundnca.train --config configs/smoke_vocos.yaml  # ~1 min, vocos24k + Vocos export
```

## Commands

| what | command |
|---|---|
| train (auto-resume) | `python -m soundnca.train --config CFG [key.sub=value ...]` |
| memory/speed check | `python -m soundnca.train --config CFG --dry-run [--dry-run-judges J ...]` |
| fresh run, refuse to resume | `... --resume never` |
| resume from a specific checkpoint | `... --resume path/to/ckpt_00004000.pt` |
| stop early (e.g. to fit a session) | `... --max-steps 3000` |
| re-export demo | `python -m soundnca.evaluate export --ckpt CKPT` |
| regeneration curve | `python -m soundnca.evaluate regenerate --ckpt CKPT [--fills seed floor floor_keep_ramp zeros]` |
| length generalisation (`length.png`) | `python -m soundnca.evaluate length --ckpt CKPT` |
| long-horizon stability | `python scripts/           stability_check.py, diagnose_temporal.py, sweep.py --ckpt CKPT --steps 2000` |
| vocoder transparency | `python -m soundnca.evaluate vocoder_transparency --config CFG [--n-clips N] [--judges ...]` |
| temporal diagnostic | `python scripts/diagnose_temporal.py --config configs/diagnose/temporal_growing.yaml [--n-heldout 5]` |
| judge ceiling only (no training) | `python scripts/diagnose_temporal.py --config CFG --real-only [--impulsive rain:6 --smooth wind:6]` |
| sweep | `python scripts/sweep.py configs/sweeps/freq_x_perception.yaml [--dry-list]` |

Overrides use YAML syntax: `pool.damage_kinds=[time]`, `nca.state_clip=null`,
`judge.params.layers=[1,5,9]`. Unknown keys are an error.

## Reproducibility

* One command plus one config file per experiment. The fully resolved config is written to
  `RUN/config.yaml` and stored in every checkpoint. The seed is logged, and library and GPU
  versions go to `RUN/env.json`.
* Checkpoints (every `log.ckpt_every` steps, written atomically) contain the model,
  optimizer, scheduler, grad-scaler, target statistics (not judge weights), and the
  python/numpy/torch/CUDA RNG states plus the host-side generator. The **sample pool** goes
  to `pool_<step>.pt` every `log.pool_every` steps and at the end of every invocation. Resuming is bit-exact on CPU (tested in
  `tests/test_train.py::test_exact_resume`). On GPU it is exact up to cuDNN
  non-determinism; set `deterministic: true` to remove that, at some speed cost.
* On resume, the code refuses a changed config (`--force-config` overrides this) and
  re-derives the reference's target statistics. If they differ from the checkpoint's, the
  data, front end or judge changed, and it refuses to continue.
* Exact resume needs a pool file at the resume step. Without one, resume re-seeds the pool
  and **says so loudly**. `log.resume_prefer_exact: true` makes auto-resume pick the
  newest checkpoint that has a pool (NOTES §27).
* The same seed gives the same initial NCA and pool whatever the judge: the RNG is
  re-seeded right before the NCA is built (NOTES §15).
* Model weights are pinned: AST, CLAP and Vocos by hub id (Vocos by revision hash); CNN14
  by Zenodo record and md5.

## Layout

```
configs/            base.yaml; grid/{kaldi16k,vocos24k}; judges/<name> (defaults); data/;
                    *.yaml (kaldi16k experiments); vocos/ (vocos24k); stage1/ (frozen stage-1
                    semantics); diagnose/; sweeps/; smoke.yaml, smoke_vocos.yaml
soundnca/
  config.py         dataclass config, YAML _base_ inheritance, strict CLI overrides
  audio.py          MelSpec + KALDI16K/VOCOS24K, log-mel (circular framing), loops, Griffin-Lim, datasets
  resample.py       differentiable polyphase resampler (= scipy resample_poly), circular mode
  nca.py            perception banks, SoundNCA, SamplePool, damage, train_step
  judges/           base (Judge ABC, MelTensor, WaveTensor), adapter (mel / vocoder path),
                    melgram, mcdermott, ast_judge (ast + ast_wave), clap_judge, panns_judge
  losses.py         relative Gram/statistics loss, target stats, prompt (cosine) objective
  vocoder.py        Vocoder interface, Griffin-Lim (listening), Vocos (circular, differentiable)
  train.py          CLI: train / dry-run / resume / export
  evaluate.py       export, regeneration (3 fills), length, vocoder transparency; cross-judge stub
  viz.py            filmstrips, loss curves, state statistics, WAV export
  checkpoint.py     atomic checkpoints + RNG state;  logger.py  jsonl/TensorBoard/W&B
scripts/           stability_check.py, diagnose_temporal.py, sweep.py
notebooks/          colab.ipynb, kaggle.ipynb
tests/
```

## Datasets

* **ESC-50** (Piczak 2015; CC BY-NC 3.0, so not for commercial use) is downloaded
  automatically to `data.root`. The texture classes are listed in
  `configs/data/esc50_textures.yaml`. ESC-50 has no dedicated "rain on a roof" class: pick
  a `rain` clip by ear and pin it with `data.ref_file=1-17367-A-10.wav`. The default
  reference is the first `rain` clip.
* **FSD50K** has a hook (`audio.FSD50K`) that is documented but not implemented.
* **synthetic** is a procedural texture used by the tests and `configs/smoke.yaml`.

## Stage-2 model weights

| model | source | size | cache |
|---|---|---|---|
| Vocos | `charactr/vocos-mel-24khz` @ pinned revision | 54 MB | HF hub cache |
| CLAP | `laion/clap-htsat-unfused` (via `transformers.ClapModel`, no `laion-clap`) | 600 MB | HF hub cache |
| PANNs CNN14 | Zenodo 3987831 (CC BY 4.0), md5 verified | 327 MB | `~/.cache/soundnca/panns` |
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | 350 MB | HF hub cache |

On Colab the caches are on local disk and are re-downloaded each session (a few minutes).
To keep them, set `HF_HOME=$DRIVE/hf` and `judge.params.cache_dir=$DRIVE/panns`.
