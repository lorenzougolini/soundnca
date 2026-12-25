# GUIDE: how this project works and how to read what it produces

This document **explains and interprets**. It does not repeat the other documents:

- **NOTES.md** records every decision and its alternatives (cited here as N§x).
- **README.md** lists the commands and the Colab/Kaggle cells (cited as README).
- **MIGRATION.md** covers stage-1 compatibility.

If you read only §1, §2 and §7 you should still be able to interpret a result correctly.

> **Status, stated once and true everywhere below: nothing in this repository has run on a
> GPU.** Every number in this guide is tagged:
> - *(measured, CPU)* — measured on the CPU development machine at full size (e.g. a
>   front-end equivalence, the vocoder-transparency table);
> - *(CPU, toy scale)* — measured on CPU but at a size far below a real run (e.g. the
>   800-step sweep);
> - *(prediction)* — my expectation, not measured anywhere;
> - *(arithmetic)* — follows from the configuration, not from a run.

---

## 1. What this project is asking

**The question.** A neural cellular automaton (NCA) is a tiny neural network applied
identically at every cell of a grid, over and over. Here the grid is a log-mel spectrogram.
We train the NCA so that the sound texture it grows "matches" a reference recording, such as
rain. But "matches" has to be measured by something. That something is a **judge**: a frozen
model that turns audio into statistics. The training loss is the distance between the
statistics of the NCA's texture and those of the reference.

There are many reasonable judges:
- a hand-built spectral-covariance model (mel-Gram);
- a model from auditory neuroscience (McDermott–Simoncelli texture statistics);
- three foundation models trained on millions of clips (AST, CLAP, PANNs).

Each was built on a different idea of what matters about a sound. The contribution of the
project is to ask **whether they agree about what a good texture is**: train under judge A,
then score under B and C.
- **If they agree**, a texture that fools one fools the others. That is evidence that
  there is a judge-independent notion of "sounds like rain" which an NCA can reach.
- **If they disagree**, each judge has blind spots that a generator optimising against it
  will find and exploit. The disagreement matrix then maps *what each judge cannot hear*,
  which is useful to anyone who uses these models as perceptual losses or as evaluation
  metrics (FAD-style scores, CLAP scores).

Either outcome is a result. That is why the project is designed around the comparison rather
than around one good-sounding texture.

**Why the artificial-life framing is not decoration.** The NCA is not merely a small
generator. Three properties make it a *self-organising system*, and each one makes a
specific, testable claim:
- **Local rules.** Each cell sees only its 3×3 (or 3×7) neighbourhood. Any structure longer
  than that, such as a 170 ms rain-drop rhythm, has to emerge from repeated local
  interactions. This is exactly where judges that only check short-range statistics could
  be fooled. The temporal diagnostic (§6 step 5) exists because of this.
- **Growth from noise and persistence.** The texture grows from a noise seed and must then
  *stay* a texture when rolled out far past anything it was trained on. A generator that
  merely produces a good snapshot does not have that property. The stability check tests it.
- **Regeneration.** Erase part of the grid and the rest regrows it. Under the default
  `freq_mode: seed` (N§5), even the information about *which frequency band a cell is in*
  lives in the state and must be rebuilt after damage. "What can a self-organising system
  rebuild?" is an ALife question with a measurable answer here (the regeneration curves, §7.7).

A diffusion model or GAN would not make any of these claims. They are what turns "judges
disagree" from a metrics paper into a question about what self-organising systems can and
cannot be pushed to by a given notion of similarity.

---

## 2. The pipeline end to end

### 2.1 The diagram

```
                       ┌────────────── reference side (once, no gradient) ──────────────┐
 reference .wav ─► loop or crop (§5) ─► grid log-mel ─► [same path as below] ─► target stats t
                       └────────────────────────────────────────────────────────────────┘
                                                                                     │ buffer
 GENERATOR SIDE (every training step)                                                ▼
 pool sample x [B,16,F,T]  (fp16 storage, detached)
   │  (damage: torch.where, no gradient to the fill)
   ▼
 ┌──────────────── NCA rollout, 32–64 steps ─────────────────┐   gradient flows into the
 │ perceive (fixed filters) → MLP (trainable) → ×fire mask → +x │   NCA weights only
 │ ║ gradient-checkpoint boundary every 8 steps ║              │   (activations recomputed in
 └───────────────────────────────────────────────────────────┘    backward; RNG restored)
   │  y.float();  diverged samples (NaN, |y|>20) → reseeded, step skipped (no gradient)
   ▼
 visible channel → log-mel  (×scale + offset)
   │
   ▼  floor_ste: forward = clamp to the log floor, backward = identity   ◄── straight-through
   │
   ├─ kaldi16k grid ─────────────────────────► mel judge front end (none: judge reads the grid)
   │                                              melgram / mcdermott / ast
   │
   └─ vocos24k grid ─► Vocos (FROZEN) ─► resampler (FROZEN, fp32) ─► judge front end (fp32)
                       backbone: autocast      24k → 16/32/48 kHz       Kaldi / Slaney mels
                       head+iSTFT: fp32        circular                 circular framing
                                                                        ▼
                                                            ast_wave / panns / clap (FROZEN)
   ▼
 judge statistics s (Grams, covariances, moments; computed in fp32)
   ▼
 relative loss  Σ_i w_i ‖s_i − t_i‖² / ‖t_i‖²  /  Σ w_i      + overflow penalty on |y| > 2
   ▼
 backward ─► per-parameter gradient normalisation ─► Adam ─► NCA weights
   │
 pool ◄── y.detach() and its per-sample loss written back
```

### 2.2 Gradient bookkeeping: where it flows, where it is cut

**Gradient flows:**
- through the NCA rollout;
- through the floor (straight-through);
- through Vocos, the resampler and every judge front end and body, to their *inputs*.

Gradients reach those components' inputs, but none of their weights are trainable.

**Gradient is cut or absent:**

| place | why |
|---|---|
| pool storage (`commit` stores `y.detach()`) | the pool is a replay buffer, not part of the graph. Each training step back-propagates through *this step's* rollout only (§3.5). |
| damage fill | it is a constant written with `torch.where`. Gradients reach the undamaged cells only. |
| fire mask | a random boolean, so it has no gradient. It is regenerated identically on recompute (`preserve_rng_state`), so checkpointed and plain BPTT give identical gradients (tested). |
| perception filters | fixed buffers (Sobel/Laplacian), not parameters |
| all judge, Vocos and resampler weights | `requires_grad=False`, always in eval mode (`Judge.train()` is a no-op that keeps eval mode) |
| target statistics | computed under `no_grad` once, stored as buffers. The reference never moves. |
| diverged samples | replaced by seeds, update skipped, logged as `nonfinite` |
| Griffin-Lim, all `.wav` exports, all evaluation | `no_grad`, listening only |

**The straight-through floor.** Judges refuse inputs below the log-mel floor (N§2), but the
NCA can produce such values. `floor_ste` clamps in the forward pass and passes the gradient
through unchanged in the backward pass. A cell pushed below silence therefore still gets a
gradient telling it which way to move. With a plain clamp its gradient would be zero.

**Where fp16 autocast is disabled**, because fp16 would underflow or lose precision there:
- every mel front end (FFT, power, 1e-10 floors);
- the resampler;
- Vocos's head (`exp`, complex polar, iSTFT);
- every Gram/covariance/moment computation.

Network bodies (Vocos backbone, AST, HTSAT, CNN14) run in fp16 (N§13).

**Gradient checkpoint boundaries.** Every `train.grad_ckpt_every` = 8 NCA steps. Only the
state at each boundary is kept; each 8-step segment is recomputed during backward. Memory
for the rollout is therefore about (rollout / 8) states plus one segment, instead of
rollout states (N§12).

### 2.3 The two grids in one paragraph

On **kaldi16k** (stage 1) the grid *is* AST's input format, and no conversion happens
anywhere. Only mel-domain judges are possible.

On **vocos24k** (stage 2) the grid is the Vocos vocoder's input format, so there is exactly
one conversion: grid → waveform through the vocoder. Every waveform judge hears that same
waveform (resampled to its own rate), so vocoder artefacts are common to all of them
(N§9). The mel-domain judges (melgram, mcdermott) also work on vocos24k and read the grid
directly.

---

## 3. The NCA

### 3.1 State layout

The state is `[B, C, F, T]`:
- B: batch;
- C: 16 channels by default;
- F: mel bins (128 on kaldi16k, 100 on vocos24k);
- T: frames (256 / 240).

| channel | what | under `freq_mode` |
|---|---|---|
| 0 | **visible**: the normalised log-mel, `(logmel − offset) / scale`; this is the texture | same in all modes |
| 1 | hidden | `seed`: holds the **frequency ramp** −1…1 at seed time, ordinary mutable state afterwards. `none`/`fixed`: ordinary hidden |
| 2–15 | hidden: the NCA's private memory; no meaning is imposed on them | same |

Under `fixed`, the ramp is **not in the state**. It is appended to the perception vector at
every step (N§5).

Normalised units matter. 0 is a mid-loud level, ±2 is the overflow bound, and digital
silence is −1.28 (kaldi16k) or −4.05 (vocos24k) *(arithmetic)*.

**Why this layout (Growing NCA).** As in Mordvintsev et al. 2020, a few channels are "what
you see" and the rest are free memory through which cells coordinate. Our only visible
channel is the log-mel itself, where theirs was RGBA.

### 3.2 Perception

Each channel is filtered with a fixed bank of small kernels (depthwise conv, no learned
weights). Time padding is circular, so the grid is a loop; frequency padding is replicate
(N§4).
- **`growing`** (default): identity, Sobel-in-time, Sobel-in-frequency and a Laplacian, all
  3×3. Each cell sees ±1 frame and ±1 mel bin.
- **`anisotropic`**: kernels 3 bins tall and 7 frames wide: identity, a smoothed time
  derivative, a frequency derivative, a 3×7 Laplacian and a 7-frame average. Each cell sees
  ±3 frames per step (N§6).

**Why.** Growing NCA hard-codes Sobel/Laplacian perception, so the learned part has to be
about *dynamics*, not about learning to see gradients. The anisotropic bank is ours. Audio
textures have structure along time over tens of frames, and with 3-wide kernels such
structure has to be relayed cell to cell, step by step.

### 3.3 Update rule and the stochastic fire mask

```
dx   = fc2(ReLU(fc1(perception(x))))     1×1 convs: per-cell MLP (16·4=64 → 128 → 16)
mask = Bernoulli(fire_rate = 0.5) per cell
x    = x + dx · mask
```

`fc2` is zero-initialised, so at step 0 the update is a no-op and training starts from
"nothing happens".

**The fire mask.** Each cell updates only with probability 0.5 per step. This removes any
global clock, so cells cannot rely on all updating in lock-step, and it forces the rule to
be robust to asynchrony.

**Why both come from Growing NCA.** There, both were essential for stable, self-repairing
patterns. Without the fire mask, NCAs learn brittle synchronous oscillations.

### 3.4 Seeds

A fresh state is Gaussian noise with std 0.1 in every channel, plus the ramp in channel 1
under `freq_mode: seed`. Growing NCA starts from a single live cell. A texture has no
privileged origin, so noise is the natural "nothing yet".

### 3.5 The sample pool: why short BPTT buys long-horizon stability

**The problem.** We want a texture that forms within about 64 steps and then *stays* formed
for thousands of steps. Back-propagating through thousands of steps is infeasible, in
memory and in gradient quality.

**The trick** (Growing NCA, experiment 2). A pool of 1024 states. Each training step:
1. Sample a batch of 8 from the pool.
2. Replace the worst one (highest stored loss) with a fresh seed.
3. Damage the 2 best (after step 1000, §3.6).
4. Roll out 32–64 steps and back-propagate through those steps only.
5. Write the results back into the pool.

**Why this works.** A pool entry that is sampled again *continues from where it was*. An
entry that has been sampled k times has been rolled out about 48·k NCA steps in total, but
each gradient only ever spans the last 32–64. The loss is applied at the end of every
segment, so the rule is trained to map
- "a fresh seed" to "a texture" (via the replaced samples), and
- "an already formed texture" to "the same texture, still"

over every segment of an arbitrarily long trajectory. Persistence is learned *as a
fixed-point property*, without ever back-propagating through the long trajectory.

**What the pool contains** *(arithmetic, from the defaults: pool 1024, batch 8,
`replace_worst` 1, damage from step 1000)*. Each entry is sampled on average 8/1024 times
per training step.

| | at training step 500 | at training step 20 000 |
|---|---|---|
| times each entry was sampled (mean) | ≈ 3.9 | ≈ 156 |
| typical NCA age of an entry | a few hundred steps | the well-formed ones: thousands (up to ≈ 156 × 48 ≈ 7500 NCA steps) |
| the youngest entries | about 60 % of entries sampled < 4 times; many still exactly fresh seeds never yet rolled out | only the recently reseeded |
| damage | none yet (starts at 1000) | ≈ 2/8 of every batch is damaged before its rollout |
| what it teaches | mostly "grow from noise" | mostly "persist" and "repair", plus "grow" via the reseeded |

The replaced sample is the *worst* of the batch, so well-formed textures are rarely
replaced and keep ageing. Over training, the pool shifts from "young" to "old and
occasionally damaged". That shift is what makes long-horizon stability possible.

`pool_loss_mean` in the metrics tracks it (§7.3). The pool is also why exact resume needs
the pool file (N§27): it is part of the training state, not a cache.

### 3.6 Damage

After `damage_start_step` = 1000, the two lowest-loss samples of each batch get one mask
each before their rollout:
- a **time** mask: up to 30 % of frames, circular;
- or a **frequency-band** mask: up to 30 % of bins.

The masked cells are overwritten with a **fill** (N§11):

| fill | visible channel | ramp channel (`freq_mode: seed`) | other hidden | tests |
|---|---|---|---|---|
| `seed` (default) | noise ≈ mid-loud | **ramp written back** | noise | regrow given position |
| `floor_keep_ramp` | digital silence | **kept as it was** | 0 | regrow from silence given position |
| `floor` | digital silence | **erased** (0) | 0 | regrow **and** rebuild position |
| `zeros` | 0 = mid-loud block | erased | 0 | corruption, not erasure (stage-1 ablation) |

**Why (Growing NCA, experiment 3).** Training on damaged samples is what makes the rule
self-repairing rather than merely self-maintaining. The fills exist because "erase" has
several meanings on a normalised log-mel grid. §7.7 explains how to read their differences.

---

## 4. The judges

Each judge maps a waveform or grid to a list of statistics. The loss compares them with the
reference's. A judge can only push the NCA toward properties its statistics can *see*; what
it is blind to, the NCA is free to get wrong. **The blind spots are the point of the cross-judge study.**

### 4.1 `melgram` — spectral covariances at four lags (baseline, no network)

**What it measures** (N§8), on the normalised grid:
- the per-band mean (the long-term spectrum);
- centred cross-band covariances C_k = E[x_t x_{t+k}ᵀ] at lags k ∈ {0, 1, 4, 16} frames,
  taken circularly.

The lags are 0 / 10 / 40 / 160 ms on kaldi16k and 0 / 10.7 / 42.7 / 171 ms on vocos24k.

**Input domain.** Either grid, read directly. No vocoder.

**What it can see:**
- the spectrum;
- which bands co-vary;
- second-order temporal correlation at exactly those four lags.

**What it is blind to:**
- **Time order at lag 0.** The lag-0 term (and the mean) is invariant to *any permutation of
  frames*: rain played backwards or shuffled frame by frame scores identically. Only the
  lagged terms carry time order.
- **Lags it does not include.** Structure at lags 2–3, 5–15 and above 16 frames is seen only
  insofar as it changes C_1, C_4 or C_16. A rhythm with a 300 ms period is invisible.
- **Anything beyond second order.** Impulsiveness, sparsity, skew. A Gaussian process with the
  same covariances scores identically to the real texture. Rain (sparse, high-kurtosis
  clicks) and smoothly modulated noise with matched covariances are the *same* to this judge.
- **Phase, and fine structure below a frame or below a mel band.**

### 4.2 `mcdermott` — McDermott–Simoncelli statistics, mel approximation

**What it measures** (N§7). Per-band compressed envelopes e = (mel amplitude)^0.3, and from
them:

| term | statistic |
|---|---|
| `m1`–`m4` | mean, CV², skewness, kurtosis of each band's envelope |
| `corr` | envelope correlations across bands |
| `modpow` | power in 7 octave modulation bands centred 0.5…32 Hz, per band |
| `c1` | cross-band envelope correlation within each modulation band |

**Input domain.** Either grid. Needs T ≥ 200 frames for the 0.5 Hz band.

**What it can see:**
- **Sparsity and impulsiveness, via skew and kurtosis.** This is exactly what melgram misses.
- **Rhythm and fluctuation rates** from 0.25 to about 47 Hz.
- **Co-modulation across bands**, e.g. broadband rain-drop onsets.

**What it is blind to:**
- **Modulations above the frame-rate Nyquist.** That is 50 Hz on kaldi16k and **46.9 Hz** on
  vocos24k. The original model goes to 200 Hz. "Roughness", crackle rates above ~47 Hz and
  buzz are invisible.
- **Phase relations between modulation bands** (no C2). It knows how much 4 Hz and 8 Hz
  modulation there is, not whether their peaks align. Sharp attacks and smooth swells can
  have similar modulation power.
- **Within-frame structure** (< 10 ms), and mel-band rather than ERB spacing.
- **Fine time order** beyond what the modulation spectrum encodes. It is a set of marginal
  and pairwise statistics, so many different sounds share them.

### 4.3 `ast` — Audio Spectrogram Transformer, mel-direct (kaldi16k)

**What it measures** (N§14). AST (fine-tuned on AudioSet) on the grid exactly as AST would
see it:
- 16×16 patches with stride 10, so each token covers about 160 ms × 16 mel bins;
- Gram matrices of the **LayerNorm'd** patch tokens at layers 1, 3, 5, 7, 9 and 11;
- the grid's 256 frames use AST's own position embeddings, cropped (`crop_posemb`).

Terms: `ast_l1` … `ast_l11`.

**Input domain.** kaldi16k only (zero conversion).

**What it can see:**
- **Spectro-temporal patterns at the patch scale and above.** Through self-attention, each
  token's content depends on the whole 2.56 s.
- **Semantic category.** Deep layers are trained to separate AudioSet classes.

**What it is blind to:**
- **Absolute level and per-token loudness, largely.** The LayerNorm before the Gram removes
  each token's mean and scale.
- **Anything above 8 kHz.** The kaldi16k grid stops there.
- **Exact token positions.** A Gram over tokens is permutation-invariant. Position
  information survives only through what the position embeddings put *into* the token
  contents.
- **Sub-patch detail**, except through how it changes token content.

### 4.4 `ast_wave` — the same AST, through the shared vocoder (vocos24k)

**What it measures.** The grid → Vocos → 16 kHz → Kaldi fbank → the same AST and the same
statistics as §4.3. At T = 240 this is exactly 256 Kaldi frames (N§25).

**What it can see.** The same as `ast`, but of the *vocoded* sound.

**What it is blind to.** The same as `ast`. Above 8 kHz is also invisible here: 16 kHz
sampling drops it, as the zero bandwidth term in §7.11 confirms.

**What the pair is for.** `ast` vs `ast_wave` is the same network fed true features vs
vocoded ones. That isolates the vocoder's effect on one judge.

### 4.5 `clap` — CLAP audio encoder (HTSAT), through the vocoder

**What it measures** (N§22, §23). `laion/clap-htsat-unfused`:
- input: 10 s at 48 kHz, so the 2.56 s loop is **tiled 3.9×** (the loop has no seam);
- Gram matrices of the LayerNorm'd outputs of the 4 HTSAT stages (`clap_s0` … `clap_s3`);
- a 512-d embedding shared with a text encoder.

**Input domain.** vocos24k → Vocos → 48 kHz. CLAP's own mel front end covers 50–14 000 Hz.

**What it can see:**
- **Hierarchical spectro-temporal structure.** Swin windows grow from local to the whole
  clip.
- **Semantics aligned with language.** This is the only judge with a text tower, which
  stage 3 uses.

**What it is blind to:**
- **12–14 kHz.** CLAP's top mel bands cover it, but the grid stops at 12 kHz, so those bands
  contain only resampler leakage. This is the biggest piece of CLAP's vocoder-transparency
  shift (§7.11).
- **Structure longer than 2.56 s.** It cannot exist: it sees the same loop repeated.
- **Level, largely** (LayerNorm).
- **Most of its input is repetition.** It sees about four copies, so anything that only
  appears in a single non-repeating 10 s window is not testable.

### 4.6 `panns` — CNN14 conv-feature Grams, through the vocoder

**What it measures** (N§24). PANNs CNN14 (AudioSet) at 32 kHz:
- input: 64 Slaney mels, 50–14 000 Hz;
- **raw** (not normalised) Gram matrices of the post-ReLU feature maps of conv blocks 1–5
  (`panns_b1` … `panns_b5`, 64 → 1024 channels). These are classic Gatys-style
  texture statistics.

**Input domain.** vocos24k → Vocos → 32 kHz.

**What it can see:**
- **Local spectro-temporal patterns**, at receptive fields growing block by block.
- **Level.** Raw Grams of dB-domain features scale with loudness.
- **Semantic category**, at the deeper blocks.

**What it is blind to:**
- **Where things happen.** A Gram sums over all positions of a block, so it is invariant to
  where a pattern occurs. Time order is seen only *within* each block's receptive field.
- **The top bands, above 12 kHz**, which see only resampler leakage (the 12–14 kHz mels).
- **Block 6**, which is excluded (rank-deficient).
- **Large-magnitude channels dominate.** Raw Grams are weighted toward the strongest
  channels, so weak but distinctive channels matter little.

### 4.7 Summary table

The columns:
- *spectrum* = the long-term average spectrum;
- *short-time* = structure within about 50 ms (onsets, sparsity, fine texture);
- *long-lag* = structure from about 200 ms up to the loop length (rhythm, slow
  fluctuation);
- *semantic* = learned class identity.

✔ = resolves it, ◐ = partially or indirectly, ✘ = blind.

| judge | spectrum | short-time structure | long-lag structure | semantic identity | notable blind spot |
|---|---|---|---|---|---|
| melgram | ✔ | ◐ second-order only (lags 1, 4) | ◐ lag 16 (≈ 170 ms) only; ✘ beyond | ✘ | impulsiveness, all higher-order statistics |
| mcdermott | ✔ | ✔ sparsity via skew/kurtosis; ◐ ≤ 47 Hz modulations | ✔ modulation power 0.5–2 Hz (no order) | ✘ | > 47 Hz modulations; cross-band phase (no C2) |
| ast | ◐ level-normalised, ≤ 8 kHz | ◐ at ≥ 160 ms patch scale | ✔ attention over 2.56 s | ✔ | level, > 8 kHz |
| ast_wave | ◐ as ast, of the vocoded sound | ◐ as ast | ✔ | ✔ | as ast, plus vocoder artefacts (common mode) |
| clap | ◐ level-normalised; 12–14 kHz leakage | ◐ | ✔ (within one loop period) | ✔ text-aligned | 12–14 kHz; > 2.56 s by construction |
| panns | ✔ level-sensitive | ✔ early blocks | ◐ within receptive fields; position-invariant Grams | ✔ | where things happen; 12–14 kHz |

Whether a judge actually separates two real texture classes is a separate, measured question
(§7.9, §9). Seeing a property is necessary for that, not sufficient.

---

## 5. Geometry and conventions: why there is so much machinery

### 5.1 The objects

- **`MelSpec`.** A frozen description of a log-mel convention: sample rate, FFT, window,
  hop, filterbank, log base, floor, power or magnitude, and so on. Two specs are equal only
  if *every* field matches. `KALDI16K` and `VOCOS24K` are the two grids.
- **`MelTensor(data, spec)`.** A log-mel that carries its convention. Judges and the vocoder
  refuse a tensor whose spec differs from theirs, or whose *values* are implausible for its
  label (N§2). This is what makes "the NCA's output is in AST's exact format" a checked fact
  instead of a hope.
- **`WaveTensor(data, sample_rate, periodic)`.** The same idea for waveforms.
  - `periodic=True` asserts that each row is **one period of a seamless loop**.
  - Judges that tile or wrap their input refuse non-periodic input.
  - Periodic inputs are framed and padded circularly, so the judge sees a torus in time.

### 5.2 The one rule

**Whenever a judge tiles or wraps its input, the reference must have the same geometry as
the generator** (N§21).

The NCA's grid is circular, so it tiles without a seam. A reference *crop* tiled the same
way has a splice at every repeat: a broadband click. The target statistics then contain
transients the generator structurally cannot produce. The fix is to build references as
crossfaded **loops** (`reference_loops`), analysed circularly. `data.reference_mode: auto`
does this for every judge with `wants_loop_reference`.

### 5.3 What a silent violation would look like

There is no error message. Instead:
- **A loss floor the NCA cannot cross.** Typically one term (melgram `cov_lag16`, McDermott
  `modpow` or `m4`, or the wave judges' early layers) plateaus while the others keep falling.
- **The NCA tries to "explain" the seam.** It adds faint broadband clicks or ridges at
  regular intervals, visible in the filmstrip as vertical lines at a fixed spacing.
- **Cross-judge numbers become biased.** Judges that tile (CLAP, AST-tile, melgram lags)
  would look *worse* than judges that don't, for reasons unrelated to what they hear.

Section 8 lists this as a failure mode, and the transparency control (§7.11) would catch
it in the reference path.

### 5.4 Which grid for what

| purpose | grid | why |
|---|---|---|
| anything that goes into the cross-judge table | **vocos24k** | every judge, mel and waveform, is available on it, through one shared vocoder |
| reproducing stage-1 numbers | kaldi16k (`configs/stage1/`) | frozen stage-1 semantics |
| AST without any vocoder (`ast` vs `ast_wave`) | kaldi16k for `ast` | isolates the vocoder's effect on one judge |
| quick experiments on NCA dynamics | either | melgram and mcdermott work on both |

**Why a kaldi16k model can never enter the cross-judge table.** The waveform judges need a
waveform. Producing one from a kaldi16k grid needs a vocoder that speaks that convention.
None exists, and the alternative (remapping the grid to Vocos's convention) would require
resampling a log-mel in time and frequency, which N§2 forbids. More fundamentally, the
table's validity rests on the common-mode argument: every waveform judge hears *the same*
vocoded sound. A kaldi16k model scored by melgram/mcdermott/ast next to vocos24k models
scored by CLAP/PANNs would compare different grids, different frame rates and different
normalisations. Any difference could be the grid, not the judge.

---

## 6. Running things: the first-week runbook

Commands and cells are in README; this is the *order* and what each step decides. Expected
times and memory are **predictions** unless tagged otherwise. Replace them with your
dry-run numbers as soon as you have them.

**Step 1 — Self-test** (README cell 5).
- **Expected.** About 20 s on Colab *(measured on Colab: 105 tests in 17 s before the
  config-file fix)*; 1–4 min on CPU depending on threads *(measured, CPU)*.
- **It worked if:** 0 failed. The 5 skips are the download-gated slow tests.
- **Decides:** nothing. It is a gate: if anything fails, the environment differs from the
  tested one; stop.

**Step 2 — Dry run for every judge** (README cell 6, with `--dry-run-judges melgram
mcdermott panns ast_wave clap` on a vocos24k config).
- **Expected.** First run 5–10 min, mostly downloading about 1.5 GB of weights. Then
  seconds per judge.
- **Predictions on a T4, at batch 8 and rollout 64:**

  | judge | peak memory | s/step |
  |---|---|---|
  | melgram / mcdermott | 2–3 GiB, dominated by the 0.73 GiB pool and the rollout | 0.2–0.5 |
  | ast_wave | 4–7 GiB | 0.5–1.5 |
  | panns | 3–5 GiB | 0.4–1 |
  | clap | 6–12 GiB, the likeliest OOM: 10 s of 48 kHz audio per sample | 1–3 |

- **It worked if:** no OOM row, and a "projected h" column you can live with.
- **Decides:**
  - which judges are affordable at batch 8;
  - whether CLAP needs `pool.batch_size=4` or `time_mode: pad` (§9);
  - how many Colab sessions each run takes.

  The projected hours assume the cost scales linearly with rollout length. **Write the
  table down.** It is the first GPU measurement this project will have.

**Step 3 — Smoke runs** (`configs/smoke.yaml`, `configs/smoke_vocos.yaml`).
- **Expected.** Under a minute each.
- **It worked if:**
  - `export/` contains `filmstrip.png`, `loss_curve.png` and `texture.wav` (plus the
    `_vocos.wav` pair for smoke_vocos);
  - the loss curve goes down at all;
  - `nonfinite` is 0.
- **Decides:** that the training loop, checkpointing and export work on the GPU (fp16,
  GradScaler). Nothing scientific.

**Step 4 — The sweep** (README cell 13; 6 runs × 1500 steps, synthetic texture).
- **Expected.** 30–90 min total *(prediction)*.
- **It worked if:** `summary.md` has 6 rows and no `nonfinite`.
- **Decides:**
  - **Does `freq_mode: seed` stay the default?** The CPU toy run said yes, at 8 % worse
    total loss than `fixed` *(CPU, toy scale)*.
  - **Is `anisotropic` worth it?** It helped lag 16 in the toy run.

  Read it as in §7.12.

**Step 5 — The temporal diagnostic** (README cell 12; trains on rain and on wind, 4000
steps each).
- **Expected.** 2 × (4000 × your melgram s/step) *(prediction: 30–60 min)*. Scoring under
  all five judges takes minutes on GPU.
- **It worked if:** both matrices print for every judge.
- **Decides:**
  - whether the NCA can produce transient structure at all, comparing the NCA rows with
    the real rows;
  - whether the *training judge* can even tell rain from wind. If its real rows are ≈ 1×,
    training under it cannot teach the difference.

  Run `temporal_growing` and `temporal_anisotropic` back to back: the perception comparison
  is the point. Read it as in §7.9.

**Step 6 — Vocoder transparency** (README cell 11; no NCA).
- **Expected.** About 5 min on GPU *(prediction)*. The CPU run was not timed.
- **It worked if:** you get a table like §7.11's. Shifts within a factor of 2 of the CPU
  table are expected; with 40 clips the numbers change somewhat.
- **Decides:** the noise floor of the cross-judge table. Differences between judges
  smaller than about 2× the vocoder shift are not interpretable (§7, anchor 3).

**Step 7 — A first real training run.** Pick the cheapest judge that separated rain from
wind in step 5, probably `configs/vocos/mcdermott_rain.yaml` or `ast_wave_rain.yaml`.
Train the full 8000 steps, using `--max-steps` to fit sessions.
- **Expected.** 8000 × (dry-run s/step) × 0.75 (mean rollout 48 of 64) *(arithmetic on
  your measurement)*.
- **It worked if:** see §7.2–§7.5. Then run the stability check, regeneration and length
  generalisation on the final checkpoint.
- **Decides:** whether the method works at all at full scale, which nobody knows yet (§9).

---

## 7. Reading the results

### The three anchors

Everything below is read against these three numbers. Learn them first.

> **Anchor 1. Relative loss 1.0 = as far off as predicting zero.** Every judge's loss is
> Σ wᵢ‖sᵢ − tᵢ‖²/‖tᵢ‖² / Σ wᵢ. A sample whose statistics were all zero would score exactly
> 1.0. Below 1 the NCA has learned *something* about that statistic; above 1 it is further
> off than nothing. Losses are comparable *across terms and judges* only in this sense:
> "how much of the target's magnitude is still wrong". A 0.1 under melgram and a 0.1 under
> CLAP are not the same perceptual quality.
>
> **Anchor 2. Separation ratio ≈ 1× = that judge cannot tell the two textures apart.**
> Separation = distance(sample, wrong target) / distance(sample, own target). > 1 means the
> sample is closer to its own class; < 1 means it is closer to the wrong one. Read the
> **symmetric** version (`sym_separation`) for "can this judge tell the classes apart"; it
> is not fooled by targets of different norms (§7.9).
>
> **Anchor 3. The vocoder shift: 1.4–9.1 % of the typical between-class distance** (N§26,
> *(measured, CPU)*). Vocos alone moves each judge's verdict by this much (per judge: melgram
> 1.4 %, mcdermott 2.5 %, ast_wave 5.0 %, panns 6.6 %, clap 9.1 %). Two cross-judge cells must
> differ by clearly more than the relevant judges' shifts (rule of thumb: > 2× the larger
> one) before the difference can be attributed to the judges rather than to the vocoder.

### 7.1 The dry-run report

**What it shows.** A JSON block, then a table: one row per judge, giving peak GiB, s/step
(worst case) and projected hours.

**How it is computed** (`train.dry_run`):
- 3 real training steps with the rollout pinned at `rollout_max` = 64 and damage on (the
  worst case);
- the first step is excluded from the timing (CUDA warm-up);
- peak memory is `torch.cuda.max_memory_allocated` across the whole step: rollout, vocoder,
  judge, backward;
- projected hours = s/step × `train.steps` × (mean rollout / max rollout).

`static_gib` is memory before the first step (weights and the pool); `pool_gib` is the
pool alone.

**Healthy:**
- every judge row present, no OOM;
- peak below about 13 GiB on a 15 GiB T4, leaving headroom for fragmentation;
- s/step stable across the 2 timed steps.

**Pathological:**
- `OOM`, or peak within 1 GiB of `total_gib`. The latter will OOM later, at an unlucky
  rollout length or under fragmentation.
- "not applicable on this grid". That is expected for `ast` on vocos24k, and for the wave
  judges on kaldi16k.
- s/step wildly different between steps, which suggests another process is on the GPU.

**What it does NOT tell you.** Whether training will *work*. And step time at the mean
rollout, which is lower; the projection corrects for it linearly, which is approximate.
Loss values in the dry run are meaningless (3 steps).

### 7.2 `export/filmstrip.png`

**What it shows.** The NCA grown from one fixed seed (the same seed at every export, so
previews from different training steps are comparable), at NCA steps 0, 8, 16, 32, 64, 128,
256 and 512, plus the reference grid. Colour = log-mel, scaled to the reference's 0.5–99.5
percentile.

**Healthy:**
- by step 32–64 the panels look like the reference: the same spectral envelope (bright and
  dark bands at the same heights), similar texture "grain";
- steps 128, 256 and 512 look like *the same kind* of texture as step 64. They are not
  identical pixel for pixel: textures keep evolving, which is correct.

**Pathological:**
- **Still noise at step 64.** The NCA has not learned to grow.
- **Right at 64, wrong at 512** (blurred out, saturated, frozen into horizontal stripes).
  The NCA has not learned to *persist*. Check the stability trace (§7.8).
- **Horizontal stripes only, no vertical events.** It learned the spectrum and not the
  temporal structure; typical for rain (§8).
- **Vertical lines at a regular spacing.** A suspected seam artefact (§5.3) or a lag
  artefact: the period equals a judge lag (16 frames) or the loop length.

**What it does NOT tell you:**
- how it sounds. Log-mel hides phase, and the eye is bad at sparse events.
- whether the judge is satisfied: the eye and the judge can disagree, and *that disagreement
  is data*.

### 7.3 `export/loss_curve.png` and `metrics.jsonl`

`loss_curve.png` plots `loss`, `texture` and `overflow` on a log y-axis against the training
step. Every 10 steps (`log.log_every`), `metrics.jsonl` gets one line with:

| key | what | healthy | pathological |
|---|---|---|---|
| `loss` | `texture` + `overflow_weight` × `overflow` over this batch, i.e. what is optimised | falls fast for 500–2000 steps, then slowly; noisy, because each batch has a different rollout length and a mix of young and old samples | flat near 1.0 (§8); rising after the lr drop; NaN |
| `texture` | judge loss alone (Anchor 1) | the number to compare between runs **of the same judge** | > 1.0 after the first few hundred steps |
| `overflow` | mean excess of \|state\| over 2.0 (normalised units), summed over channels | ~0 to 1e-4 *(CPU, toy scale: ≤ 6e-5 in every sweep run)* | ≥ 1e-2 and rising: the state is inflating and will diverge |
| `grad_norm` | global gradient norm *before* per-parameter normalisation | varies over orders of magnitude; only its trend matters | sudden spikes of 100×, usually right before `nonfinite` |
| `rollout` | NCA steps in this batch (uniform 32–64) | — | — (explains batch-to-batch loss noise) |
| `lr` | learning rate | 2e-3, then 2e-4 after step 2000 | — |
| `pool_loss_mean` | mean stored loss over all ever-sampled pool entries | follows `texture` with a lag; below `loss` late in training, because old samples are good | stays far above `loss` (the pool is full of bad samples that never get replaced: `replace_worst` too low for the batch) |
| `amp_skipped` | 1 if GradScaler skipped this update (fp16 overflow in gradients) | occasional 1s in the first ~100 steps (scale calibration), then rare | frequent 1s throughout: fp16 trouble in a judge (§8) |
| `nonfinite` | pool samples in this batch that diverged (NaN, or \|state\| > 20) and were re-seeded; the update was skipped | 0, always *(CPU, toy scale: 0 in every run so far)* | any persistent non-zero (§8) |
| `sec_per_step` | wall time per step, averaged over the last 10 | close to the dry run × 0.75 | creeping up: Drive I/O or memory fragmentation |
| `peak_mem_gib` | CUDA peak so far | ≤ the dry-run peak | above it: something grows (shouldn't) |
| `term/<name>` | each statistic's own relative loss (Anchor 1), batch mean | most terms below 1 and falling | one term ≥ 1 while the total falls (§8) |
| `ckpt_seconds` | wall time of one checkpoint write (logged at checkpoint steps) | < 1 s without the pool; 5–100 s with it on Drive *(prediction; N§27)* | without-pool writes taking > 5 s: Drive is congested |
| `ckpt_with_pool` | 1 if that checkpoint also wrote the pool | 1 every `pool_every` steps and at the end | — |

**Per-term names, and what each tells you:**
- **melgram:**
  - `mean` (spectral envelope). Learned first and easiest. *(CPU, toy scale:* 0.22 under
    `seed`, 0.05 under `fixed`, 0.96 under `none` after 800 steps*)*.
  - `cov_lag0` (which bands co-vary).
  - `cov_lag1` and `cov_lag4` (short-range temporal correlation).
  - `cov_lag16` (≈ 170 ms structure). The hardest term: it stayed ≈ 0.9–1.0 in every CPU
    run *(CPU, toy scale)*. If it is still ≥ 0.8 at the end of a GPU run, the NCA has not
    learned long-lag structure.
- **mcdermott:**
  - `m1` (mean envelope: spectrum), `m2` (fluctuation depth).
  - `m3` and `m4` (skew and kurtosis: **impulsiveness**; this is where rain lives).
  - `corr` (cross-band envelope correlation).
  - `modpow` (modulation spectrum 0.5–47 Hz: rhythm and fluctuation rates).
  - `c1` (co-modulation within each modulation band).
  - A run where `m1` falls but `m4` and `modpow` don't has made a spectrum, not a texture.
- **ast, ast_wave:** `ast_l1` … `ast_l11`. Early layers are lower-level structure, late
  layers more semantic. Late layers usually fall *last*, and usually *less*: they are the
  least specific to one clip.
- **clap:** `clap_s0` … `clap_s3`, stage 0 (local) to stage 3 (global and semantic).
- **panns:** `panns_b1` … `panns_b5`. Raw Grams: early blocks are local texture, block 5
  is semantic.

**What the metrics do NOT tell you.** A loss value is a distance to *one reference clip's*
statistics. A low loss means "close to this clip under this judge", not "sounds like rain".
Losses are not comparable between judges except through Anchor 1's weak sense. Between
grids they are not comparable at all: the normalisation constants differ.

### 7.4 Listening: which pair to compare with which

| file | what it is | compare with |
|---|---|---|
| `texture.wav` | the NCA's final grid (step 512) → Griffin-Lim, tiled 3× | `reference_griffinlim.wav` |
| `reference_griffinlim.wav` | the reference *clip*'s grid → the **same** Griffin-Lim path (not tiled) | `texture.wav` |
| `texture_vocos.wav` (vocos24k only) | the NCA's final grid → the shared Vocos (circular), tiled 3× | `reference_vocos.wav` |
| `reference_vocos.wav` (vocos24k only) | the first reference **loop's** grid → the same Vocos, tiled 3× | `texture_vocos.wav` |

**The rule.** Always compare two files that went through the **same** grid-to-audio path.
Griffin-Lim invents phase: everything through it, the reference included, sounds phasey,
metallic and smeared. Never compare `texture.wav` with the original recording.

**On vocos24k, use the Vocos pair.** It is much closer to real audio *(measured, CPU: 1.1
dB mean mel error on 20 real clips)*, and it is exactly what the waveform judges hear.

**Healthy:**
- the same "kind" of sound as the reference;
- the 3× tiling shows no audible seam every 2.56 s.

**Pathological:**
- a seam you can hear every 2.56 s. The NCA's grid is circular by construction, so a seam
  in `texture*` means the export or the vocoder's circular padding is broken; a seam in
  `reference_vocos.wav` is the loop crossfade (N§21, [verify]);
- a steady hiss where the reference has events (spectrum learned, structure not);
- clicks at a fixed rhythm (a lag artefact).

**What listening does NOT tell you.** Whether the *judge* is satisfied (that is §7.3). And
on kaldi16k it cannot tell you about fine transients at all: Griffin-Lim smears them in the
reference too.

### 7.5 `previews/`

The filmstrip and audio every 500 steps, in the same format, with the same fixed seed. Flip
through them to see *when* each feature appears. The spectrum usually comes first; events
and rhythm come later or never. If the late previews are worse than the middle ones, see
§8 (overfitting to the pool, or lr too high after the drop).

### 7.6 Checkpoints and the resume banner

You don't read these, but you do read one message. If resume prints a banner of `!` saying
**NOT EXACT**, the checkpoint had no pool file. The pool was re-seeded, and the loss will
jump up for about pool_size/batch ≈ 128 steps while the pool re-grows. The run is still
valid; it is just not bit-identical to an uninterrupted one. To avoid it, end sessions with
`--max-steps` (N§27).

### 7.7 The regeneration curves (`eval/regenerate/`)

**How they are computed** (`evaluate regenerate`):
1. Grow 4 samples from fresh seeds for 512 NCA steps.
2. Apply a fixed **time** mask (frames T/3 … T/3 + 30 %) and, separately, a fixed
   **frequency** mask (bins F/3 … F/3 + 30 %).
3. For each of the **four fills**, roll out 512 more steps and record the training judge's
   loss every 8 steps.

The RNG is reset before each curve, so all fills see the same fire masks: the curves are
paired, and the gap between two of them is caused by the fill alone.

**Outputs:**
- `regenerate_curves.png`: 8 curves (2 masks × 4 fills), log y-axis, with the undamaged
  loss as a dashed line;
- `regenerate_<mask>_<fill>.png`: filmstrips (undamaged, damaged, +64, +128, +256, +512);
- `regenerate.json`: all numbers.

**What each comparison means** (N§11):

| comparison | isolates |
|---|---|
| any fill's curve returning to the dashed line | regeneration happened |
| `floor_keep_ramp` vs `seed` | regrowing from **silence** vs from noise, positional information intact in both |
| `floor` vs `floor_keep_ramp` | the cost of **rebuilding the positional ramp** inside the erased region. Only differs under `freq_mode: seed`; identical under `fixed` and `none` (tested) |
| `zeros` | recovery from a loud block (stage-1 ablation; do not report as regeneration) |
| time mask vs freq mask | erasing a time span (every band loses a few frames; neighbours in time carry everything) vs erasing a band (that band must be re-derived from bands above and below) |

**Healthy:**
- every curve starts high at step 0 (damaged) and returns to within about 1.2× of the
  dashed line within a few hundred steps;
- the filmstrip shows the hole filling in from its edges;
- under `seed`, `floor` ≥ `floor_keep_ramp` ≥ `seed` in recovery time is the expected
  order *(prediction)*;
- the `floor` vs `floor_keep_ramp` gap should be **larger for the freq mask** than for the
  time mask *(prediction, N§11)*. Under a time mask, time-neighbours carry exactly the lost
  ramp values.

**Pathological:**
- **A curve that never returns.** Regeneration fails for that fill.
- **`seed` recovers but `floor` does not.** See §8.
- **A curve that returns, then rises again.** The repair destabilises the texture; check
  the stability trace.
- **`floor` ≠ `floor_keep_ramp` under `freq_mode: fixed`.** That is a bug: they must
  coincide exactly.

**What it does NOT tell you:**
- recovery from damage shapes other than these two;
- perceptual quality of the repaired region beyond what the training judge sees. Look at
  and listen to the filmstrips.

The masks are fixed, so they are comparable across runs but not representative of all
damage.

### 7.8 The stability trace (`eval/stability/`, `scripts/stability_check.py`)

**How it is computed.** It rolls 4 fresh seeds for `--steps` (default 2000) NCA steps:
about 30× the training horizon of 64. It records the state statistics every step and the
training-judge loss every 50 steps.

**Outputs:**
- `stats.png`, with three panels:
  - the visible channel's mean, std, min and max (normalised units);
  - hidden |max| and std (log scale);
  - judge loss (log scale);
- `filmstrip.png` at steps 0, the horizon, ¼, ½ and the end;
- `summary.json`, with a verdict:
  - **STABLE**: finite, bounded, and final loss ≤ 2× the loss at the horizon;
  - **DRIFTING**: bounded, but the loss grew more than 2×;
  - **DIVERGED**: non-finite, |state| > 20, or final |state| > 8.
- `final.wav`, if STABLE.

**Healthy:**
- flat lines after about step 100;
- visible min and max inside the overflow bound (±2) and near the reference's range: on
  kaldi16k, silence is −1.28 and loud is about +1.5;
- hidden |max| flat;
- judge loss flat at the horizon level;
- verdict STABLE.

**Pathological:**
- **A slow linear or exponential climb in hidden |max|.** It will diverge eventually, even
  if 2000 steps say STABLE: run longer.
- **Visible std collapsing toward 0.** The texture freezes into a static spectrum (§8).
- **Loss rising after the horizon.** Persistence was not learned; check the pool settings.
- **Periodic oscillation of the statistics.** Not necessarily bad: textures can breathe.
  It is bad if the loss oscillates with it.

**What it does NOT tell you.** Stability beyond `--steps`. And whether the stable state is a
good texture: STABLE with a high loss is "stably wrong".

### 7.9 The temporal diagnostic (`<run>_diagnose/`, `scripts/diagnose_temporal.py`)

**How it is computed:**
1. Train the same config on rain #0 (impulsive) and wind #0 (smooth).
2. For **every judge** available on the grid, build both references' targets exactly as
   training would.
3. Score two sets of samples against both targets:
   - **NCA samples:** `--n` 4 from each trained NCA;
   - **real held-out clips:** the next `--n-heldout` 5 clips of each class, never the
     reference itself. Each clip is prepared in the reference's geometry, and its loss is
     the mean over its loops.

**Outputs.** `diagnose.md`, one table per judge:
- rows: NCA rain, NCA wind, real rain, real wind;
- columns: the mean loss to each target, then two separation columns (mean ± std, min–max,
  and how many samples are on the right side).

`diagnose.json` keeps every per-sample number.

**The two separation ratios:**
- **`separation`** uses the judge's training loss. That loss is *relative*: the two columns
  are divided by different target norms. A target with a large norm, e.g. a quiet texture
  whose mean log-mel is far from 0, looks "close" to everything. This ratio tells you what
  the training signal sees. It is **not** a clean "which is nearer".
- **`sym_separation`** divides both columns by the same per-statistic scale, the mean of the
  two targets' norms. It answers "in this judge's statistic space, is this sample nearer its
  own class's target?" **Use this one to decide whether a judge separates the classes.**

  *(CPU, toy scale, synthetic classes:* the training-loss ratio misplaced 3/3 smooth clips
  under melgram, at 0.91×; the symmetric ratio placed 3/3 correctly*)*.

**How to read the two matrices together:**

| real rows (sym) | NCA rows (sym) | meaning |
|---|---|---|
| clearly > 1, most clips right | ≈ real | the NCA learned what distinguishes the textures, as far as this judge can tell |
| clearly > 1 | ≈ 1 | the judge can tell them apart, the NCA did not learn the difference: an NCA ceiling (perception too local, too few steps) |
| ≈ 1 or mixed (e.g. 3/5) | anything | **the judge itself does not separate the classes.** Training under it cannot teach the difference, and its cross-judge scores on this pair mean little |
| < 1 | — | the judge systematically places held-out clips of this class nearer the *other* class: the reference clip is atypical, or the judge measures something other than class (level, recording conditions) |

Compare `temporal_growing` with `temporal_anisotropic`. The NCA rows should improve with
anisotropic if the bottleneck was locality.

**What has been measured.** Real rows only, on CPU, at full size: rain vs wind, ESC-50,
vocos24k, two disjoint reference pairs, 5 held-out clips each. The table is in §9 and N§28;
these are measurements, not toy-scale. No NCA rows have been measured.

**What it does NOT tell you:**
- anything about other class pairs;
- anything beyond the reference clips chosen. With 5 clips, a std comparable to |mean − 1|
  means the sign is not settled.

### 7.10 The length-generalisation plot (`eval/length/length.png`)

**How it is computed.** The NCA is run from seed on grids 1×, 2×, 4× and 8× the training
length, for 512 steps. The rule is local and time is circular, so any length is valid.
Eight random training-length crops of each are scored by the training judge.

**Outputs:**
- `length.png`: the mean and worst crop loss against length, both axes log;
- `length.json`;
- `length_x8.wav`: the 8× grid, through Griffin-Lim.

**Healthy:**
- a flat line: the ×8 mean within about 1.2× of ×1 *(prediction)*;
- the worst crop near the mean;
- `length_x8.wav` sounds like a longer version of the same texture, with no repetition.
  The 8× grid is not a tiling, so it must not repeat every 2.56 s.

**Pathological:**
- **The loss rising with length.** The NCA used the loop length as a crutch, e.g. a global
  pattern that only fits T frames.
- **Worst ≫ mean at large factors.** Parts of the long grid failed to form; often a
  "domain" boundary where two independently grown regions meet.

**What it does NOT tell you.** Whether the texture is *varied* over the long grid. A
perfectly periodic texture with period T scores perfectly here. Listen.

### 7.11 The vocoder-transparency table (`vocoder_transparency/`)

**How it is computed** (N§26). No NCA is involved. N real texture clips are each turned into
one 2.56 s crossfaded loop at the loudest position. Every judge then scores three versions
of it:
- **(i) the original;**
- **(ii) band-limited** to 24 kHz;
- **(iii) Vocos-resynthesised** (ii → grid → Vocos).

**Columns:**
- **total shift** = loss between (i) and (iii);
- **vocoder only** = (ii) vs (iii);
- **bandwidth only** = (i) vs (ii);
- **between-class** = the median loss between clips of *different* classes;
- **shift / between** = total ÷ between-class. **This is the column that matters.**
- **cos** = cosine between the embeddings of (i) and (iii), mean and min over clips.

**The measured table** *(measured, CPU, 20 clips)*:

| judge | total | vocoder only | bandwidth only | between-class | shift / between | cos mean / min |
|---|---|---|---|---|---|---|
| melgram | 0.034 | – | – | 2.45 | 1.4 % | 0.9994 / 0.998 |
| mcdermott | 0.027 | – | – | 1.08 | 2.5 % | 0.970 / 0.900 |
| ast_wave | 0.052 | 0.052 | 0.000 | 1.03 | 5.0 % | 0.958 / 0.911 |
| panns | 0.082 | 0.056 | 0.030 | 1.24 | 6.6 % | 0.984 / 0.951 |
| clap | 0.043 | 0.014 | 0.033 | 0.47 | 9.1 % | 0.939 / 0.856 |

**Healthy:**
- shift / between well below 10 % for every judge. Your GPU run with 40 clips should land
  within about 2× of these.
- `ast_wave` bandwidth-only ≈ 0. This is a built-in consistency check: 16 kHz is below 24
  kHz, so band-limiting cannot matter to it.

**Pathological:**
- any shift / between above about 20 %: the vocoder is not transparent enough for that judge;
- `ast_wave` bandwidth-only ≫ 0: a resampler or rate bug;
- a cos min far below the mean for one judge: one clip class is badly vocoded. Listen to
  the `clip*_vocos.wav` files.

**What it does NOT tell you.** How Vocos treats *NCA* grids, which may be less
natural-looking than real ones. Vocos was trained on real mels. An NCA grid with unnatural
fine structure could be vocoded worse than any real clip, and nothing here would show it.
**[verify]** by comparing `texture_vocos.wav` re-analysed against the NCA grid, the same way
N§9 measured 1.1 dB on real clips.

### 7.12 The sweep's `summary.md`

**What it shows.** One row per {`freq_mode`} × {`perception`} run: the final `loss` and
every term, averaged over the last 10 % of logged steps, plus `overflow` and `nonfinite`.

**The CPU toy result** *(CPU, toy scale: 64-frame grid, 800 steps, one seed; N§5)*:
- **`none`:** total 0.93–0.99. It cannot learn the spectrum: mean term 0.96.
- **`seed`:** 0.76–0.77, mean term 0.22.
- **`fixed`:** 0.70–0.72, mean term 0.05.
- **Anisotropic** lowered `cov_lag16` under `seed` and `fixed` (0.98 → 0.89 and 1.02 → 0.86).

**Healthy (the expected GPU pattern):**
- the same ordering, `none` ≫ `seed` > `fixed`;
- the `seed`–`fixed` gap mostly in the `mean` term;
- `nonfinite` = 0 everywhere.

**What would change a decision:**
- **The `seed`–`fixed` gap grows well beyond 10 % in total, or `seed` misses visibly in
  the filmstrip.** Then report `fixed` as the primary model and `seed` as the
  "position-blind rule" ablation (N§5).
- **Anisotropic helps lag 16 again at full scale.** Use it for impulsive textures.

**What it does NOT tell you.** Anything about real textures: it runs on the synthetic one.
It is a quick check on dynamics, not a result. Single seed: differences under about 5 % are
noise *(prediction)*.

---

## 8. Failure modes

| symptom | likely cause | what to check |
|---|---|---|
| **loss plateaus near 1.0** | update rule still ≈ no-op (fc2 zero-init never escaped); lr far too low; the judge's input path is broken, e.g. the NCA output is clamped away, so the gradient doesn't reach it | `grad_norm` ≈ 0? The filmstrip unchanged from the seed? Run `smoke.yaml`: if that learns and your config doesn't, diff the configs. Check the `term/*`: if *all* are ≈ 1.0, the gradient is not arriving. |
| **loss falls but the audio sounds wrong** | the judge is satisfied by something the ear isn't: its blind spot (§4.7). Or you are comparing the wrong pair (§7.4) | Compare `texture_vocos.wav` with `reference_vocos.wav`, not with the original. Score the run under the *other* judges (a cross-judge disagreement is the result, §1). Check `cov_lag16` / `m4` / `modpow`. |
| **one term stays above 1.0 while the total falls** | that statistic is out of reach: long-lag structure the local rule can't build in 64 steps; a seam in the target (§5.3); or a structurally impossible target (the reference has energy the grid can't represent) | Which term? `cov_lag16` / `modpow` → try `anisotropic` and a longer rollout. Is `data.reference_mode` resolving to loops for this judge (startup log line `[data] ... loops`)? Is the reference clip genuinely stationary? |
| **the texture diverges past the training horizon** | persistence not learned: pool too small or too young, run too short, or overflow too lax | stability trace (§7.8): when does hidden \|max\| start climbing? `pool_loss_mean` vs `loss`. Train longer; raise `loss.overflow_weight`; set `nca.state_clip`. |
| **the texture freezes** (static spectrum, no events) | a stable fixed point that satisfies the spectral terms: the judge doesn't penalise stillness enough (melgram's lag-0 / mean dominate) | Visible std in the stability trace collapsing; `cov_lag1` / `cov_lag4` high while `mean` is low. Raise the lag weights, or use `mcdermott`. |
| **regeneration fails under `floor` but works under `seed`** | Compare `floor_keep_ramp` first. If it **also fails**, the NCA can't regrow from silence; silence is at −4.05 on vocos24k, far outside what it has seen. If `floor_keep_ramp` **recovers**, the failure is rebuilding the positional ramp (N§11); expected to be worse for freq masks | Train with `pool.damage_fill=floor_keep_ramp` or `floor` (N§11 [verify]). Under `freq_mode: fixed` the ramp can't be lost; compare to separate the two. |
| **the loop seam is audible** | in `texture*.wav`: export or vocoder circular padding broken (should be impossible, tested). In `reference_vocos.wav`: the 0.25 s crossfade of a strongly tonal or rhythmic clip | Run the vocoder test suite on the GPU. Try `data.loop_crossfade_s=0.5`, or pick a more stationary reference. |
| **judges disagree wildly** | **this may be the result** (§1). Before believing it: (a) is the difference larger than 2× the vocoder shift (Anchor 3)? (b) does each judge separate the classes at all (§7.9)? (c) are you comparing losses *across* judges (meaningless, Anchor 1) rather than *rankings* of models within each judge? | Transparency table; diagnostic real rows; compare per-judge rankings, not raw numbers. |
| **`nonfinite` appears** | a pool sample diverged (\|state\| > 20 or NaN) | Occasional single events early on: fine. Persistent: lower `train.lr`, raise `loss.overflow_weight`, set `nca.state_clip: 10`. With `amp_skipped` spikes alongside: fp16 trouble, try `train.amp_dtype=bfloat16` on an A100 or `train.amp=false` on a T4 to confirm. |
| **a convention assertion fires** (`MelConventionError`) | exactly what it says: a tensor in the wrong convention reached a judge or the vocoder. Most often: a wave judge on kaldi16k; a mel-direct `ast` on vocos24k; a grid length whose period doesn't exist at a judge's rate (N§1, T must be a multiple of 15); values below the floor from your own script | **Never** silence it with `allow_mel_remap`. Read the message; it names the field that differs. Use the configs in `configs/vocos/` for wave judges. |
| **OOM** | CLAP or AST at batch 8; or a long rollout without checkpointing | `--dry-run` first (§7.1). In order: `pool.batch_size=4`, `train.grad_ckpt_every=4`, fewer judge layers or stages, CLAP `time_mode=pad`. |
| **`ckpt_seconds` dominates step time** | pool writes to Drive (0.7–1 GiB each) | `ckpt_with_pool` = 1 on the slow ones? Raise `log.pool_every`. If even pool-less checkpoints are slow, Drive is congested: write runs to local disk and copy at the end of the session (you then lose crash protection; N§27). |
| **the loss jumps up after resume** | resumed from a checkpoint without a pool (the banner said NOT EXACT) | Expected for about 128 steps (§7.6). |

---

## 9. What is not yet known

Blunt answers to "should I trust this number?".

**Nothing has run on a GPU.** In particular:
- **Memory and speed of every judge.** Every figure in §6 is a prediction. Trust: **no**,
  until your dry run.
- **fp16 behaviour** of Vocos, HTSAT (CLAP), CNN14 and AST under autocast with GradScaler.
  Their BatchNorm and LayerNorm are in eval mode, so this is about numerics, not
  statistics. Trust: **probably fine, unverified**.
- **Whether training works at full scale under any judge.** The only training runs ever
  made were CPU toys: 600–800 steps on a 64-frame synthetic grid. They learned the
  spectrum and not the long-lag structure (`cov_lag16` ≥ 0.86 everywhere). Trust in "the
  method works": **unknown. This is the first thing the GPU must answer.**

**[verify] items** (details in NOTES):
- **N§3:** the vocos24k normalisation (48 clips). Probably fine to ~5 %.
- **N§5:**
  - the sweep result is toy-scale;
  - whether `seed`'s mean-term gap to `fixed` persists at full scale;
  - whether the rule degrades the ramp over long rollouts (plot hidden channel 1).
- **N§11:**
  - the predicted `floor` vs `floor_keep_ramp` pattern (larger for freq masks);
  - whether training with a `floor*` fill is needed for `floor` recovery.
- **N§12:** peak memory, which only the dry run can tell you.
- **N§13:** fp16 BatchNorm in CNN14 and HTSAT on a T4.
- **N§21:** the 0.25 s loop crossfade, by ear, on your chosen references.
- **N§26:** the transparency table with 40 clips on GPU; and whether Vocos treats NCA grids
  as well as real ones (§7.11). Trust the CPU table: **yes, as an order of magnitude**.

**Hyperparameters that are guesses carried over from image NCA papers** (or ours, untested):
- lr 2e-3 → 2e-4 at step 2000, 8000 steps;
- rollout 32–64;
- pool 1024 with `replace_worst` 1;
- `damage_start_step` 1000;
- damage size 30 %;
- `fire_rate` 0.5;
- 16 channels, MLP width 128;
- overflow bound 2 and weight 1.0;
- the AST, CLAP and PANNs layer, stage and block sets and their equal weights;
- the 0.25 s crossfade.

None was tuned for audio. The most suspect are the rollout length (64 steps of 3×3
perception reach only ±64 frames, so long-lag structure needs propagation) and the equal
layer weights of the network judges.

**Open question 1: does mel-Gram separate texture classes at all?** Stage 2's single-pair
observation (0.53×) was *partly an artefact* of the relative loss (§7.9). Measured with the
symmetric ratio over 5 held-out clips and two independent reference pairs *(measured, CPU)*:

Symmetric separation, mean ± std over 5 held-out clips, and how many were placed on the right side (> 1×):

| judge | pair A (rain #0 / wind #0): held-out rain | held-out wind | pair B (rain #6 / wind #6): held-out rain | held-out wind | **placed right, sym.** | placed right, training-loss ratio |
|---|---|---|---|---|---|---|
| melgram | 1.21× ± 0.26, 4/5 | 1.02× ± 0.12, 3/5 | **0.52× ± 0.20, 0/5** | 1.35× ± 0.35, 3/5 | **10/20** | 13/20 |
| mcdermott | **0.59× ± 0.10, 0/5** | 1.98× ± 0.36, 5/5 | 0.96× ± 0.17, 2/5 | 1.13× ± 0.18, 4/5 | **11/20** | 11/20 |
| panns | 1.51× ± 0.34, 5/5 | 1.10× ± 0.11, 4/5 | 1.50× ± 0.35, 4/5 | 1.16× ± 0.07, 5/5 | **18/20** | 18/20 |
| clap | 1.32× ± 0.46, 4/5 | 1.81× ± 0.41, 5/5 | 1.50× ± 0.41, 5/5 | 1.33× ± 0.09, 5/5 | **19/20** | 19/20 |
| ast_wave | 2.10× ± 0.70, 5/5 | 1.35× ± 0.18, 5/5 | 2.12× ± 0.44, 5/5 | 1.15× ± 0.10, 5/5 | **20/20** | 20/20 |

**Verdict: no, not at the level of a single reference clip, and neither does McDermott.**
- **The hand-crafted judges are at chance.** Both place held-out clips on the right side
  about half the time (10/20 and 11/20). Which class they get wrong *flips with the reference
  pair*: melgram misplaces rain in pair B but not in pair A, and McDermott misplaces rain in
  pair A. That is the signature of statistics that describe the **reference recording**
  rather than the **class**.
- **The three network judges separate the classes.** They place 18–20/20 correctly, with
  ratios of 1.1–2.1×.
- **Partly an artefact, partly real.** The original 0.53× for melgram was the low end of
  the clip spread under the training-loss ratio (this clip pair now gives 0.94× ± 0.46). But
  the concern behind it was right, and it is broader than one judge.

**What it means:**
- Training under melgram or McDermott with one reference teaches the NCA to imitate *that
  recording*. Their scores in the cross-judge table must be read as "closeness to the
  reference clip", not "sounds like the class".
- Possible fixes are class-level targets (statistics averaged over several clips of the
  class) or several references per class. **This is a decision for you; it is not
  implemented.**

**Limits of this measurement:**
- one class pair;
- 5 clips per class and two reference choices;
- pair B's wind held-out set contains two A/B takes of the same recordings, so it is less
  independent than it looks;
- the vocos24k grid only;
- ESC-50's rain class is heterogeneous (indoor, outdoor, roof, drizzle).

It is strong enough to change how the baseline judges are described, and not strong enough
to generalise beyond rain vs wind.

**Open question 2: is CLAP affordable to train through?** Each training sample is 10 s of
48 kHz audio through HTSAT, forward and backward, about 4× the content of the other judges'
inputs. Predicted: the slowest and most memory-hungry judge, possibly 2–5× AST *(prediction)*.
- **If the dry run shows OOM at batch 8 or > 3 s/step:** CLAP can still be used as a
  **scoring** judge in the cross-judge table (cheap: forward only, no gradient), even if
  training *under* CLAP is limited to batch 4 or `time_mode: pad`.
- **`pad` cost:** it feeds 2.56 s plus 7.4 s of digital silence, which is out of
  distribution for CLAP.
- **Trust in "CLAP is a trainable judge":** **unknown until the dry run.**

**Other things nobody knows yet:**
- **Whether judges disagree at all.** That is the project.
- **Whether Vocos's artefacts stay common-mode for NCA outputs**, not just real clips
  (§7.11).
- **Whether the cross-judge table's differences will exceed the vocoder floor** (Anchor 3).

---

## 10. Glossary

- **Adapter (`JudgeAdapter`).** The piece between the grid and a judge. Mode `identity`
  (mel judge on its own grid), `vocoder` (grid → Vocos → resampler → wave judge), or
  `remap` (off by default, never on the wave path). It enforces the conventions (§5).
- **Cell.** One (mel bin, frame) position of the grid. It holds C = 16 channel values.
- **Channel.** One of the C values per cell. Channel 0 is visible, the rest hidden.
- **Common-mode.** An error that affects all judges identically and therefore cancels in
  comparisons between them. Vocoder artefacts are designed to be common-mode on vocos24k
  (N§9). What does not cancel, e.g. a judge that is more sensitive to them, is measured by
  the transparency table (§7.11).
- **Convention.** The exact recipe from audio to log-mel values (`MelSpec`). Two
  conventions are different if *any* field differs. The project has two grid conventions,
  kaldi16k and vocos24k.
- **Damage.** Overwriting a region of a pool sample with a fill before its rollout, so the
  NCA learns to repair (§3.6).
- **Fill.** What damage writes: `seed`, `floor`, `floor_keep_ramp` or `zeros` (§3.6, N§11).
- **Grid.** The `[F, T]` log-mel array the NCA lives on: its visible channel. Also used for
  the grid convention (kaldi16k, vocos24k).
- **Hidden channels.** The 15 channels with no imposed meaning: the NCA's private memory.
  Under `freq_mode: seed`, channel 1 starts as the frequency ramp.
- **Judge.** A frozen model that maps audio (wave or grid) to texture statistics, and
  optionally an embedding (§4).
- **Loop reference.** A reference crop folded into a seamless loop with an equal-power
  crossfade and analysed circularly, so it has the same geometry as the NCA's circular
  grid (§5.2).
- **Periodic.** A flag on a waveform asserting that each row is one period of a seamless
  loop. Judges that tile require it.
- **Pool.** The replay buffer of 1024 NCA states that training samples from and writes
  back to (§3.5).
- **Relative loss.** Σ wᵢ‖sᵢ − tᵢ‖²/‖tᵢ‖² / Σ wᵢ. 1.0 = as far off as predicting zero
  (Anchor 1).
- **Rollout.** Running the NCA for some number of steps from a state. In training, 32–64
  steps from a pool sample.
- **Seed.** (1) A fresh NCA state: noise, plus the ramp under `freq_mode: seed`. (2) The RNG
  seed (`cfg.seed`). (3) The `seed` damage fill and `freq_mode: seed`. Context decides.
- **Separation ratio.** distance(sample, wrong target) / distance(sample, own target). ≈ 1×
  means the judge can't tell the classes apart (Anchor 2). `sym_separation` uses one shared
  scale for both distances (§7.9).
- **Statistic.** One element of a judge's output list: a mean vector, a covariance or Gram
  matrix, a set of moments. Each has its own `term/` loss.
- **Step.** Ambiguous; always say which. An **NCA step** is one application of the update
  rule. A **training step** is one optimiser update: sample a batch, roll out 32–64 NCA
  steps, back-propagate.
- **Visible channel.** Channel 0: the normalised log-mel, (log-mel − offset) / scale. It is
  what judges see and what you hear.
