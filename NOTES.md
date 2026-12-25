# Design notes: every place where I had to choose

Each entry gives **the choice**, *the alternatives*, the reasoning, and how to change it.
Entries marked **[verify]** are ones I could not check without a GPU, or that I am least
sure about. Look at those first. **Nothing in this repository has run on a GPU yet.**

Stage 2 changed several stage-1 decisions after your review. Those entries say
**[stage 2: decided by you]** and keep your reasoning. Sections §20–§28 are new.
MIGRATION.md lists what changes for stage-1 checkpoints and results.

---

## 1. Two grid conventions: `kaldi16k` (stage 1) and `vocos24k` (stage 2)

The NCA's visible channel is a log-mel in exactly one named convention. There are two, each
spelled out field by field in `configs/grid/` and pinned as constants in `audio.py`:

| | `kaldi16k` (stage 1) | `vocos24k` (stage 2) |
|---|---|---|
| defined by | AST's Kaldi fbank (`ASTFeatureExtractor`) | `charactr/vocos-mel-24khz` training front end |
| rate, hop, frame rate | 16 kHz, 160, 100 Hz | 24 kHz, 256, 93.75 Hz |
| window / n_fft | 400-sample symmetric Hann, n_fft 512, not centred | 1024 periodic Hann, n_fft 1024, centred (reflect) |
| filterbank | 128 Kaldi mels, 20 Hz–8 kHz | 100 HTK mels (no area norm), 0–12 kHz |
| value | ln of mel **power**, floor = float32 eps | ln of mel **magnitude**, floor 1e-7 |
| pre-emphasis / DC removal | 0.97 / yes | none / no |
| grid length T | 256 frames = 2.56 s | **240 frames = 2.56 s** |
| zero-conversion judges | `ast` (mel-direct) | `ast_wave`, `clap`, `panns` (through Vocos) |
| grid-native judges | `melgram`, `mcdermott` | `melgram`, `mcdermott` |
| configs | `configs/*.yaml`, `configs/stage1/` | `configs/vocos/`, `configs/diagnose/` |

The `kaldi16k` front end is unchanged from stage 1 and still pinned to
`ASTFeatureExtractor` (max 1e-3, mean 4e-6). Your stage-1 configs and checkpoints still
work (MIGRATION.md).

**How `vocos24k` is pinned.** The Vocos checkpoint *stores its own feature extractor*: the
mel filterbank and the STFT window are buffers in `pytorch_model.bin`. `Vocos._load`
compares them with `audio.VOCOS24K` on every load and refuses a mismatch. Measured: filterbank
max diff 7e-6, window 2e-7. `tests/test_vocoder.py` also pins the filterbank against
`transformers.audio_utils.mel_filter_bank(htk, norm=None)`, which is torchaudio's default.
`MelSpec` gained a `power` field (2 = power, 1 = magnitude) for this convention. The default
of 2.0 keeps every stage-1 spec equal to what it was.

**Why T = 240 and not 256 on the Vocos grid.** You suggested 256 frames (2.73 s). That
fails a constraint you could not have seen: 256 × 256 = 65 536 samples at 24 kHz is
**43 690.67** samples at 16 kHz. The loop period would not exist at AST's rate, so circular
resampling and seamless tiling are impossible. A non-integer period means a fractional-sample
seam: exactly the kind of splice §14 is about. T must be a multiple of 15 for the period to
exist at 16, 32 and 48 kHz. **T = 240** (2.56 s, ≥ 2.5 s, ≥ 200 frames) gives:
- 61 440 samples at 24 kHz;
- 40 960 samples at 16 kHz, which is **exactly 256 circular Kaldi frames**, so the AST
  waveform path sees the same token geometry as the stage-1 grid;
- 81 920 samples at 32 kHz and 122 880 samples at 48 kHz.

`judges.grid_samples` refuses grid lengths whose period does not exist at a judge's rate,
and its error message names the fix.

## 2. Conventions are carried by the data and asserted, not assumed

Unchanged in spirit; extended to waveforms.
- **Log-mels.** They travel as `MelTensor(data, spec)`. Judges and vocoders refuse any spec
  that differs **in any field**, now including `power`. The adapter's optional remap
  (`judge.allow_mel_remap`) additionally refuses a power↔magnitude remap, which is not
  linear.
- **Waveforms.** They travel as `WaveTensor(data, sample_rate, periodic)`:
  - a wrong rate is a `MelConventionError`;
  - non-finite audio is refused;
  - `periodic=True` asserts that each row is one period of a seamless loop (§21). Judges
    that tile their input refuse non-periodic input.
- **Waveform path.** The grid must equal the vocoder's convention exactly. There is **no
  remap option** on this path: zero conversion is the point of §9.
- **Value checks.** The plausibility checks (values far below the floor ⇒ wrong
  convention) and the straight-through floor are unchanged. The floor is applied to the
  grid before the vocoder too.

## 3. Visible channel = normalised log-mel

**Choice.** visible = (log-mel − offset) / scale, with offset = the mean and scale =
**2×std** of real log-mels, per grid:
- `kaldi16k`: AST's AudioSet constants (−4.2677, 9.138). Silence is −1.28, loud is about +1.5.
- `vocos24k`: (−0.0132, 3.981), measured on 48 ESC-50 texture clips: 2 per texture
  class, 6 for rain and wind, with digital-silence frames excluded. As a check, the same
  recipe on the `kaldi16k` grid gives (−4.47, 8.62), within 5 % of AST's AudioSet constants.
  **[verify]** on the full texture set if you care about the third digit.

**A consequence on `vocos24k`.** Digital silence (ln 1e-7 = −16.1) sits at **−4.05** in
normalised units, while the quietest 1 % of real texture frames sit at −1.19. Ln-magnitude
has half the dynamic range of ln-power, but the floor is in absolute units, so silence is
much "further away". It matters for the overflow bound (±2) and for `damage_fill: floor`
(§11). Real textures never come near it, so the overflow penalty does not fight them.

*Alternative.* Per-reference statistics. Rejected because the mapping would then differ
between experiments, which hurts the cross-judge audit.

## 4. Boundaries: circular in time, replicate in frequency

**Choice.** Circular padding along time, replicate padding along frequency.

**Time.** A texture is statistically stationary, so circular time:
- (a) removes any privileged start or end;
- (b) makes the rollout exactly time-shift-equivariant (tested);
- (c) makes the grid a seamless loop that can be tiled to any length.

Stage 2 makes (c) load-bearing. Every waveform judge receives one period of a seamless loop
(§21), and CLAP tiles it to 10 s (§22).

**Frequency.** Circular frequency would make the lowest band a neighbour of the highest.
Zero padding would inject a fake neighbour that is a fairly *loud* value in normalised
units. Replicate is the least-assumption choice. Both are configurable (`nca.pad_time`,
`nca.pad_freq`).

## 5. Frequency information: `none` | `seed` | `fixed` **[stage 2: decided by you]**

Three modes (`nca.freq_mode`; `nca.freq_pos_channels` sets the number of ramp features,
with sin/cos added beyond 1):
- **`none`**: no frequency information. The rule is frequency-equivariant apart from the
  boundaries. This is the purist NCA.
- **`seed`** (new): the −1…1 ramp over mel bins is written into the first hidden channel(s)
  **at seed time only**. After that it is ordinary mutable state: the rule may keep it,
  transform it or destroy it, and nothing is injected later. What damage does to it depends
  on the fill (§11):
  - `damage_fill: seed` writes the ramp back inside the damaged region, because that region
    becomes a fresh seed;
  - `floor` erases it together with the texture;
  - `floor_keep_ramp` erases the texture but leaves the ramp channel(s) as they were.
- **`fixed`** (stage 1): the ramp is concatenated to the perception vector at every step.

**Your reasoning, recorded.** `seed` keeps the **rule** position-blind while still giving
the **system** the information, which preserves the self-organisation claim. Any frequency
dependence of the final texture is then carried and maintained by the state itself.

**Test.** `test_freq_mode_and_frequency_equivariance_of_the_rule` checks one update with a
circular frequency boundary. `update(roll_f x) = roll_f update(x)` holds to < 1e-5 for
`none` and `seed` and fails for `fixed`. A second test checks that `seed` writes the ramp
into hidden channel 1 and concatenates nothing to the perception vector.

**Consequence for the regeneration claim (your A.1).** Under `seed`, the positional
information lives in the state, so damage can destroy it. Recovery after damage then
involves two different abilities:
- **(a) regrowing the texture** given intact positional information;
- **(b) re-establishing positional information** inside a region where it was erased, from
  the ramp that survives at the region's edges. This is an artificial-life property in its
  own right, in the spirit of morphogen-gradient repair.

`floor_keep_ramp` vs `floor` separates them (§11). Under `fixed` and `none` there is no ramp
in the state, so the two fills are identical, and a test checks this exactly.

**Default: `seed`.** Your instruction was "if it works", and in the CPU sweep below it
does. The decisive run is the GPU sweep (`configs/sweeps/freq_x_perception.yaml`, §28).

**CPU sweep result.** 

Six runs on the synthetic texture, mel-Gram judge, CPU-sized: grid 64 frames,
batch 4, rollout 16–32, pool 128, 800 steps with lr drop at 500 and damage from 400. The
numbers are means over the last 10 % of steps, as relative losses (1.0 = as bad as predicting zero).

| freq_mode | perception | **total** | mean (spectrum) | cov lag 0 | lag 1 | lag 4 | lag 16 |
|---|---|---|---|---|---|---|---|
| none | growing | 0.926 | 0.958 | 0.917 | 0.838 | 0.948 | 0.968 |
| none | anisotropic | 0.988 | 0.963 | 0.937 | 0.883 | 1.004 | 1.151 |
| **seed** | growing | **0.769** | 0.235 | 0.889 | 0.802 | 0.941 | 0.977 |
| **seed** | anisotropic | **0.759** | 0.215 | 0.938 | 0.894 | 0.861 | 0.885 |
| fixed | growing | 0.717 | 0.050 | 0.844 | 0.810 | 0.863 | 1.016 |
| fixed | anisotropic | 0.697 | 0.064 | 0.921 | 0.867 | 0.775 | 0.860 |

Reading:
- **`none` fails.** It cannot learn the long-term spectrum at all (mean term 0.96). A
  position-blind rule with no positional state can only make frequency-uniform textures,
  as expected.
- **`seed` works.** It learns most of the spectrum (mean term 0.96 → 0.22) and is within
  7–9 % of `fixed` in total loss.
- **The gap to `fixed` is almost entirely the mean term** (0.22 vs 0.05–0.06). The
  covariance terms are comparable. Plausibly the rule gradually degrades the ramp it was
  given, so it pins the spectral envelope less precisely. **[verify]** by plotting
  hidden channel 1 at the end of a long rollout; `evaluate export` saves the state
  statistics.
- **Anisotropic helps the long lag** with either informed mode (lag 16: 0.98 → 0.89
  under `seed`, 1.02 → 0.86 under `fixed`), as intended (§6). It hurts under `none`.
- **No run diverged** (nonfinite = 0) and overflow is negligible.

**Verdict: `seed` stays the default.** It works, and it keeps the rule frequency-equivariant
at an 8 % loss cost in this tiny setting. If the GPU sweep shows the mean-term gap persisting
at full scale, the honest comparison for the report is `seed` vs `fixed` as an ablation
("cost of a position-blind rule"). Caveats: 800 steps, one seed, one texture, 64-frame
grid, so lag 16 is a quarter of the loop. Run `configs/sweeps/freq_x_perception.yaml` on
the GPU (cell 13) before quoting these numbers.

## 6. Perception filter banks (anisotropic promoted to first class)

- **`growing`** (default): identity, Sobel-t, Sobel-f, Laplacian, all 3×3, as in Growing
  NCA (/8 Sobel, /16 Laplacian).
- **`anisotropic`**: 3×W kernels (W = `perception_time_width` = 7, i.e. 70 ms at 100 Hz or
  75 ms at 93.75 Hz):
  - identity;
  - smoothed d/dt over W frames;
  - d/df;
  - a 3×W Laplacian;
  - a W-frame temporal average.

**Promoted** from ablation to first-class configs (`configs/melgram_rain_aniso.yaml`,
`configs/vocos/melgram_rain_aniso.yaml`, `configs/diagnose/temporal_anisotropic.yaml`).
It exists for exactly the failure the CPU run showed: transient and long-lag structure. One
step sees 3 frames of time with `growing` and W with `anisotropic`, so a 16-frame lag needs
≥ 8 steps of propagation with `growing` but ≥ 3 with W = 7. It has 5 filters rather than 4,
so the MLP input grows by 25 %. Compare at equal parameters if that matters.

## 7. McDermott & Simoncelli statistics: a mel-domain approximation

The original model is defined on the waveform: ERB cochlear filters, Hilbert envelopes, 0.3
compression, a modulation filterbank up to 200 Hz, and statistics M1–M4, C, MP, C1, C2.
Here it works on the grid:
- **Channels and envelopes.** Cochlear channel → mel band. Envelope → sqrt(mel power) at
  the frame rate. Compression 0.3 on amplitude.
- **Power on any grid.** The judge converts any grid's values to ln *power* first
  (`MelSpec.to_log_power`), so the same statistics mean the same thing on the ln-magnitude
  `vocos24k` grid.
- **Modulation bands.** Octave-spaced raised-cosine filters (each spanning c/2 … 2c) centred
  at 0.5 … 32 Hz, applied on the circular FFT of each envelope. They are capped by the
  frame-rate Nyquist: **50 Hz** on `kaldi16k`, **46.9 Hz** on `vocos24k`.
- **Statistics.** M1–M4, C, MP, C1. **No C2.**
- **Empty bands.** Empty Kaldi bands are excluded from the correlation statistics. The HTK
  bands of `vocos24k` have no empty filters.

**Band edges at 93.75 Hz, checked.** Modulation resolution with T = 240 is 93.75 / 240 =
0.39 Hz. That is the same as stage 1 (100 / 256 = 0.39 Hz), so the lowest band (0.25–1 Hz)
still contains 2 FFT bins, and the `T ≥ 200` floor (which ensures resolution ≤ 0.5 Hz) is met
with margin. The 32 Hz band's upper half (32–64 Hz) is cut at 46.9 Hz instead of 50 Hz: a
3 Hz difference in a band that was already truncated. No band is lost. Fast "roughness"
modulations above ~47 Hz remain invisible, as before.

**Name it in the report as "McDermott-style statistics (mel approximation)".**

## 8. Mel-Gram baseline: centred, lagged

Per-band mean plus centred cross-band covariances at lags {0, 1, 4, 16} frames (circular).
The uncentred lag-0 Gram is a spectrum model, not a texture model. On `vocos24k` the
normalisation defaults to the grid's own `visible_offset/scale` (§3). Lags are circular,
so this judge asks for **loop references** (§21).

## 9. Stage 2 vocoder: one shared Vocos, grid moved to its convention **[stage 2: decided by you]**

**Decision.** Option (c), with the grid moved to the vocoder's convention:
- the NCA lives on `vocos24k` (§1);
- every waveform-domain judge (CLAP, PANNs, AST-wave) is reached through **one shared,
  differentiable Vocos**;
- the grid → vocoder step needs zero conversion.

**Why: your reasoning, recorded.** Every waveform judge hears the NCA through the *same*
vocoder, so vocoder artefacts are a **common mode across judges** and cannot bias the
cross-judge audit for or against any one judge. Rejected alternatives:
- (b), a vocoder trained on Kaldi-16k, would add a training project and an unvalidated
  model;
- (a), remapping for AST, would need time resampling of a log-mel. That is still forbidden.

**Implementation** (`vocoder.py`):
- **Architecture.** Vocos (ConvNeXt backbone + iSTFT head) is re-implemented in about 60
  lines, so the `vocos` package, which imports torchaudio, is not needed.
- **Weights.** The published checkpoint at a **pinned hub revision**.
- **Precision.** Backbone under autocast; head (`exp`, `polar`, `istft`) in fp32.
- **Circular synthesis.** The grid is padded periodically by 32 frames (> the receptive
  field of 29), then one period of T·hop samples is cut. Measured: the circular output
  equals the middle period of a vocoded 3× tiling **exactly** (max diff 0.0); tested with
  random weights too.
- **Resynthesis quality.** On 20 real ESC-50 texture loops, re-analysing the output gives
  1.1 dB mean |Δ| on the grid (median 1.1, worst clip 1.6), on bins within 60 dB of the
  peak.

**Where the reference's statistics come from** (`judge.reference_path`):
- `grid` (default): reference loop → grid log-mel → **the same Vocos** → judge. The
  generator and the reference take the identical path, so vocoder artefacts cancel.
- `audio`: the original loop → judge. The loss then also asks the NCA to undo the vocoder,
  which it cannot do through a frozen vocoder; expect a loss floor. Kept as an option for
  the audit.

**How much the vocoder moves each judge.** This is measured by the transparency control
(§26). Vocos alone moves every judge by 1.4–9 % of the typical between-class distance.

## 10. Losses

**Relative distance.** ‖s − t‖² / ‖t‖² per statistic; the total is the weight-normalised
mean. A value of 1.0 means "as far as predicting zero", whatever the judge. Raw MSE is
available via `gram_normalisation: none`.

**Target.** Averaged over `n_ref_crops` reference grids. These are crops *or* loops (§21),
and for waveform judges they go through the same adapter/vocoder path as the generator.
Crops more than 30 dB quieter than the loudest are dropped. Silence is detected on mel
power on every grid.

**Overflow penalty and divergence guard.**
- The overflow penalty is unchanged: excess beyond ±2, weight 1.0, which is a guess.
- The divergence guard is unchanged: |state| > `reseed_bound` (20) ⇒ re-seed, skip, log
  as `nonfinite`. On `vocos24k`, 20 × 3.98 − 0.01 = 79.6 (ln magnitude), still inside the
  plausibility range.

## 11. Sample pool and damage

- **Stored losses, re-seeding, damage geometry and damage start:** unchanged from stage 1.
  - Each entry stores its own loss.
  - The worst sample is re-seeded.
  - The `damage_n` lowest-loss samples get one circular time mask or one frequency-band
    mask each.
  - Damage starts at step 1000 (a guess).
- **Damage fill [stage 2: decided by you].** The default changed from `zeros` to **`seed`**,
  and **`floor`** and **`floor_keep_ramp`** were added:
  - `seed`: a fresh seed state (the NCA's initial condition). Under `freq_mode: seed` this
    includes the ramp.
  - `floor`: visible = the log-mel floor (**true digital silence**), all hidden channels 0,
    the ramp included.
  - `floor_keep_ramp`: as `floor`, but the `freq_mode: seed` ramp channel(s) keep the
    values the state had *at the moment of damage*. That is the system's current positional
    scaffold, not a fresh ramp: if the rule has transformed the ramp, the transformed
    version is kept.
  - `zeros`: all channels 0 (the stage-1 default; ablation only).

  **Your reasoning, recorded.** In normalised visible units 0 is a *mid-loud* level, so
  `zeros` tests recovery from *corruption by a loud block*, not from erasure. Regeneration is
  a headline result and must test the right thing.

  **Two things to be aware of.**
  1. `seed` means "reset to the initial condition", and the seed's visible channel is noise
     around normalised 0, which is also mid-loud. So `seed` is erasure in the *NCA* sense
     (as in Growing NCA). Only `floor` is erasure in the *acoustic* sense.
  2. On `vocos24k`, floor is at −4.05 normalised (§3). That is further from any real
     texture than the overflow bound, so `floor` is the harshest test.

  **Why a fourth fill (your A.1).** Under the default `freq_mode: seed` (§5), the fills test
  different things:

  | fill | texture in region | positional ramp in region | what recovery tests |
  |---|---|---|---|
  | `seed` | reset (mid-loud noise) | **handed back** | (a) regrowth only |
  | `floor_keep_ramp` | erased (silence) | **kept** | (a) regrowth only, from true silence |
  | `floor` | erased (silence) | **erased** | (a) + (b) rebuilding position information |
  | `zeros` | mid-loud block | erased | corruption, not erasure (stage-1 ablation) |

  - **What the comparison means.** `floor_keep_ramp` vs `floor` differ only in the ramp, so
    the gap between their curves is the cost of (b), and is itself a result about what a
    self-organising system can rebuild. `seed` vs `floor_keep_ramp` differ only in the
    visible and non-ramp hidden channels: "regrow from noise" vs "regrow from silence".
  - **Under `fixed` and `none`** there is no ramp in the state, so `floor_keep_ramp` ≡
    `floor` bit for bit (tested on the fill and on a whole recovery rollout). A gap there
    would be a bug.
  - **Paired curves.** `regenerate` resets the RNG before each recovery rollout, so every
    fill sees the same fire masks. The gap between two curves is caused by the fill alone.
  - **Mask geometry matters.** A **frequency-band** mask removes the ramp over a band of
    bins. Ramp information survives only at the band's two edges, and the region is up to
    `damage_freq_max_frac` = 30 % of the bins tall, so (b) is a hard spatial inpainting
    problem. A **time** mask removes the ramp in every bin over some frames, but the ramp
    is the same in every frame, so time-neighbours carry exactly the lost value. Expect
    the `floor` vs `floor_keep_ramp` gap to be much larger for freq masks than for time
    masks. A large gap under time masks would mean the rule does not use the ramp as a
    plain positional code. **[verify]**, a prediction.

  `python -m soundnca.evaluate regenerate` reports **all four fills** by default (one curve
  and filmstrip per mask × fill). For the paper, train with `seed`. Report `floor` as the
  regeneration result and `floor_keep_ramp` alongside it as the decomposition. Training
  accepts `floor_keep_ramp` too (`pool.damage_fill`). **[verify]** whether training with a
  `floor*` fill is needed for good `floor` recovery.
- **Pool memory.** 1024 × 16 × 128 × 256 × 2 B = 1.0 GiB (`kaldi16k`), and
  1024 × 16 × 100 × 240 × 2 B = 0.73 GiB (`vocos24k`).

## 12. Optimisation

Unchanged:
- Adam, lr 2e-3 → 2e-4 at step 2000;
- per-parameter gradient normalisation after `GradScaler.unscale_`;
- one rollout length per batch in [32, 64];
- non-reentrant gradient checkpointing every 8 NCA steps with `preserve_rng_state` (tested
  equal to plain BPTT).

The vocoder and judge are frozen and not checkpointed. Their activations for one batch are
stored once per step. **[verify]** peak memory with `--dry-run --dry-run-judges`.

## 13. Mixed precision

fp16 autocast + GradScaler; the NCA state stays fp32 through the rollout. Stage 2 adds
these places where autocast is **disabled**, because fp16 is unsafe there:
- **All mel front ends** (`MelTransform`). The FFT, and a 1e-10 floor (CLAP, PANNs) that
  underflows in fp16.
- **The resampler.** A long FIR; it is cheap.
- **The Vocos head.** `exp` of an fp16 log-magnitude, and a half-precision iSTFT.
- **All Gram matrices and statistics**, as before.

Network bodies (Vocos backbone, HTSAT, CNN14, AST) run under autocast. **[verify]** that
CLAP's HTSAT and CNN14 BatchNorms behave under fp16 on a T4. They are in eval mode, so this
is a numerics question, not a statistics one.

## 14. AST judge: `crop_posemb` is the default **[stage 2: decided by you]**

**Decision.** `time_mode: crop_posemb`: truncate the time position embeddings to the grid
length, as the AST paper does for ESC-50. `tile` is kept as an ablation
(`configs/ast_rain_tile.yaml`).

**Why: your reasoning, recorded, and better than the confidence numbers I gave.** Under
`tile`, the NCA's circular grid tiles seamlessly, but reference crops are ordinary slices.
Tiling them inserts **splice discontinuities** at every repeat, so the target statistics
contain broadband transients that the generator *structurally cannot produce*. That is a
**loss bug**, not an efficiency question. The stage-1 observation that AST was more
confident on rain under `crop_posemb` (0.73 vs 0.32) is consistent with this but secondary.

**If `tile` is run.** References must be **crossfaded loops**, and that is implemented and
automatic:
- `ASTJudge.wants_loop_reference` is True under `tile`;
- `data.reference_mode: auto` then builds `audio.reference_loops`: equal-power crossfade of
  `loop_crossfade_s` = 0.25 s, then a **circular** log-mel;
- tiling a loop's grid is then as seamless as tiling the NCA's.
- Forcing `reference_mode: crops` with a tiling judge prints a warning.

**Unchanged:**
- layers {1, 3, 5, 7, 9, 11};
- patch tokens only;
- parameter-free LayerNorm before the Gram;
- the manual block loop, tested against HF's forward;
- `embed` = HF `pooler_output`.

`crop_posemb` needs (T − 16) % 10 = 0; T = 256 Kaldi frames satisfies it on both paths
(§25).

## 15. Seeds and the RNG

**Seed state.** Unchanged: Gaussian noise with std 0.1, plus the frequency ramp under
`freq_mode: seed`.

**RNG streams.** Two, as in stage 1: the global torch RNG and a CPU generator for host-side
choices. Both are saved with the python, numpy and CUDA states.

**New: re-seeding before the NCA is built.** Building judges and vocoders can consume the
global RNG: HF and our Vocos initialise weights before loading them. Without a re-seed, the
NCA's initial weights and pool would depend on *which judge* the run uses. `build_experiment`
now re-seeds right before creating the model. A test checks that the initial weights and
the whole pool are bit-identical under melgram and under a randomly initialised AST. The
cross-judge audit compares like with like.

## 16. Checkpointing and resume

- **Atomic writes** (temp file + `os.replace`).
- **Refused resumes.** A changed config is refused unless `--force-config`. Target
  statistics are recomputed and compared with the checkpoint's. `metrics.jsonl` is
  truncated to the resume step.
- **Targets only, never judge weights.** Stage 1 accidentally saved the *entire frozen
  judge* in every checkpoint: the objective holds the judge as a submodule, so
  `objective.state_dict()` included AST's 87 M parameters, +350 MB per checkpoint. CLAP or
  the vocoder would have added more. Checkpoints now store only the target statistics, and
  this is tested. Judge weights come from the hub at their pinned versions.
- **Exactness.** Bit-exact resume is tested on CPU; on GPU it holds with
  `deterministic: true` (cuDNN). Cadence and pool handling are §27.
- **Stage-1 checkpoints.** They still load: the config is upgraded with stage-1 semantics
  (MIGRATION.md), and the old in-checkpoint pool is still read.

## 17. Dependencies **[stage 2: decided by you]**

- **CLAP: `transformers.ClapModel`, not `laion-clap`.** This is now the plan, not an
  option. The separate-venv/subprocess fallback is **deleted**: it cannot carry gradients,
  so it is useless for training, and it solves nothing for evaluation, which needs the same
  front end anyway. The `clap` extra and `requirements-clap.txt` are gone. The HF port
  loads the LAION weights (`laion/clap-htsat-unfused`); a slow test checks that our path's
  embedding equals HF's own pipeline (cosine > 0.9999; measured 1.0000).
- **No torchaudio, still.** That is why there is:
  - a torch resampler (§20);
  - a re-implemented Vocos, since the `vocos` package imports torchaudio;
  - torch front ends for CLAP (§23) and PANNs (§24).
- **No `vocos`, `panns_inference` or `torchlibrosa` packages.** Each would pull in
  torchaudio or librosa or pin old versions. The architectures are small. The checkpoints
  carry their own front-end kernels, which we verify against our implementation at load
  time (Vocos, CNN14).
- **Weights**, all pinned:
  - Vocos: HF hub at a fixed revision hash;
  - CLAP: HF hub;
  - AST: HF hub;
  - CNN14: Zenodo record 3987831, md5 verified after download, cached in
    `~/.cache/soundnca/panns`.
- **Unchanged:** torch is not a hard dependency (Colab keeps its CUDA build), and
  transformers is pinned on Colab.

## 18. Reference and data choices

- **Texture classes.** Listed in `configs/data/esc50_textures.yaml` and validated against
  the dataset at load time.
- **References.** The default is ESC-50 `rain` #0; the temporal diagnostic adds `wind`
  #0, with #1 of each as the held-out clip (§28). Pin choices by filename.
- **Storage.** Dataset on local disk, runs on Drive.
- **Transparency clip set.** The first clip of each texture class (round-robin) by
  default.

## 19. Griffin-Lim listening path

Unchanged for `kaldi16k`; it generalises to magnitude grids (un-mel in the |X|^p domain,
then magnitude). On `vocos24k`, exports **also** write `texture_vocos.wav` and
`reference_vocos.wav`: the grid through the shared Vocos, i.e. what the waveform judges
hear. Use those for listening. Griffin-Lim stays for the Kaldi grid only.

---

## 20. Differentiable resampler (new)

**Problem.** Vocos speaks 24 kHz; AST wants 16 kHz, PANNs 32 kHz, CLAP 48 kHz.
`scipy.signal.resample_poly` is numpy and cannot carry gradients; torchaudio is excluded
(§17).

**Choice.** `resample.Resampler` re-derives `resample_poly` *exactly*:
- the same Kaiser(5.0) windowed-sinc filter (`firwin(20·max(up, down) + 1, 1/max(up, down))
  · up`, designed once with scipy at construction);
- the same zero-delay alignment bookkeeping;
- evaluated as **one strided `conv1d`** over the zero-stuffed signal, computing only the
  kept output samples.

Two padding modes:
- `constant`: zeros, as scipy does;
- `circular`: the input is one period of a loop, and the output is one period of the
  resampled loop, with no edge effect. It requires N·up/down to be an integer, hence T = 240
  (§1).

**Tolerance, tested against scipy.**
- **Constant mode:** 1e-5 absolute on unit-variance noise for 24k → {16k, 32k, 48k} at
  lengths 61 440, 1001 and 37. Measured ≤ 8.7e-7, i.e. float32 rounding.
- **Circular mode:** equal to the middle period of scipy on a 5× tiling, to the same
  tolerance.
- **Gradients:** checked as the adjoint: ⟨∇, d⟩ = f(x + d) − f(x) for a linear map.
- Ratios with numerator or denominator > 64 (e.g. 24k → 22.05k) are refused rather than
  built badly.

*Alternatives.* FFT resampling: exact for periodic signals but not equal to any reference
implementation, and awkward for non-periodic ones. Linear interpolation: aliasing.

## 21. Reference geometry: loops, circular analysis, periodic waveforms (new)

This generalises your §14 argument. **Whenever a judge tiles its input or treats it as
circular, the reference must have the same geometry as the generator.** Otherwise the target
contains a seam the generator cannot produce. Implementation:

- **The flag.** `Judge.wants_loop_reference` is True for:
  - `melgram` (circular lags);
  - `mcdermott` (circular modulation FFT);
  - AST under `tile`;
  - every waveform judge.

  It is False for AST under `crop_posemb` and `pad`.
- **The default.** `data.reference_mode: auto` follows the flag.
- **Loops** (`audio.reference_loops`): evenly spaced crops of T·hop + crossfade samples,
  folded into a loop with an equal-power crossfade (0.25 s), then analysed **circularly**
  (`wave_to_logmel(..., circular=True)`). Circular framing of a loop gives exactly the
  frames of the middle period of a long tiling (tested, both conventions).
- **Periodic waveforms.** The generator's grid goes through circular Vocos and circular
  resampling (`WaveTensor.periodic = True`). References on the default `grid` path take the
  same route. Inside the judges, periodic inputs are framed circularly. PANNs additionally
  pads time **circularly in every conv** (a torus in time). A test checks that rotating a
  loop by 32 frames leaves every CNN14 Gram unchanged, while non-periodic analysis does not.
- **One extension beyond your brief, for your review.** Stage 1's melgram and McDermott
  judges used *plain* reference crops with *circular* statistics, so 16 of 256 lag-16 pairs
  straddled a splice. That is the same class of asymmetry, smaller in size. `auto` now gives
  them loops too. Stage-1 exact reproductions pin `reference_mode: crops`
  (`configs/stage1/`).
- **What crossfading costs.** The seam is not removed; it is spread over 0.25 s with equal
  power. For uncorrelated textures the level is preserved (tested within 15 %); for tonal
  components the 0.25 s region is a blend of two phases. The NCA has no seam at all, so the
  reference is slightly "less perfect" than the generator could be, which is the safe
  direction. **[verify]** by ear on your chosen references: `export/reference_vocos.wav` is
  a tiled loop.

## 22. CLAP input length (new) **[stage 2: decided by you, options documented]**

HTSAT only ever sees exactly 10 s. The feature extractor produces 1001 frames, which the
encoder stretches to 1024 and folds into a 256×256 image. A 2.56 s texture has to become
10 s somehow. This is the same class of problem as AST's tile-vs-crop (§14). Options:

| option | what both sides get | splice asymmetry | in-distribution |
|---|---|---|---|
| HF `repeatpad` on raw crops | 3 repeats + 1.8 s of zeros | **yes**: tiled reference crops contain splices, the generator's tiling doesn't | yes (training used it) |
| `repeat` on raw crops | tiled to 10 s | **yes**, same | mostly |
| stretch 2.56 s → 1024 frames (let the encoder interpolate) | 3.9× time-stretched | no | **no**: every temporal scale is wrong |
| run the NCA 4× longer | 10 s generator vs 5 s ESC-50 reference (must be tiled) | **yes** on the reference side | yes |
| **`loop`** (chosen) | one period of a seamless loop, tiled to 10 s | **no**: generator = circular grid → circular Vocos; reference = crossfaded loop → same path | yes (a long stationary texture) |
| `pad` (kept) | one copy + 7.4 s of zeros | no: no tiling anywhere | partly: ~75 % digital silence |

**Decision: `loop`.** It is the only option that is both symmetric and in-distribution. It
requires periodic input, so `CLAPJudge.check_input` refuses a non-periodic `WaveTensor`
under `loop` with a message pointing at `reference_loops`. HF's `repeatpad` is deliberately
**not offered**. `pad` is kept as the ablation that avoids tiling altogether.

The remainder of 10 s / 2.56 s = 3.9 periods is filled by cutting the last tile at 10 s,
which is the clip's edge, not an internal seam. HF zero-pads there instead.

## 23. CLAP's mel front end in torch (new)

**Verified first:** `ClapFeatureExtractor` computes its log-mel in numpy, so its output has
no autograd graph (`tests/test_clap.py::test_hf_clap_extractor_is_not_differentiable`). The
front end is therefore re-implemented as `CLAP_MEL_SPEC` + `audio.MelTransform`.

For the unfused checkpoints (`truncation: rand_trunc`) the HF path uses the **Slaney**
filterbank, not the HTK one used for fusion. Its parameters:
- 48 kHz, n_fft = win = 1024 (periodic Hann), hop 480;
- centred with reflect padding;
- |X|²;
- 64 Slaney mels, 50–14 000 Hz, with Slaney area normalisation;
- 10·log10(max(x, 1e-10)).

**Pinned by an equivalence test against the HF extractor**, exactly as for Kaldi:
- **10 s of real ESC-50 rain:** max |Δ| = **3.6e-3 dB**, mean **5.9e-5 dB**, over a dB
  range of −95…+12.
- **Test thresholds:** max < 0.02 dB, mean < 1e-3 dB, on the synthetic texture.
- **End to end:** with the real checkpoint, our embedding has cosine **1.0000** to
  `get_audio_features` on HF's features.

**Judge outputs:**
- `embed` = projected, L2-normalised audio embedding (512-d);
- `text_embed` = the same for text (512-d), for stage 3's prompt matching
  (`configs/vocos/clap_prompt.yaml`);
- `texture_stats` = Grams of the four HTSAT stage outputs over all positions, LayerNorm'd
  as for AST.

Sanity check on 2.56 s loops of real ESC-50 clips, zero-shot against 8 prompts: rain →
"rain" (0.53–0.68), helicopter, engine and airplane clips → the right or neighbouring
vehicle class.

## 24. Second waveform judge: PANNs CNN14, not BEATs (new)

**Choice:** CNN14, 32 kHz, the mAP-0.431 AudioSet checkpoint.
- **Weights are clean.** A versioned Zenodo record (DOI 10.5281/zenodo.3987831), CC-BY 4.0,
  with a published md5 that we verify after download. BEATs weights are served from
  expiring cloud-storage links, and its code is in no maintained package.
- **The torch path is simple.** A plain 6-block VGG-style CNN, about 40 lines here. No
  tokeniser, no patch geometry, any input length. Its conv feature maps are the classic
  Gatys-style texture representation, which is a genuinely *different kind* of judge from
  the two transformers (AST, CLAP).
- **The front end is pinned against the checkpoint itself.** The checkpoint stores its
  torchlibrosa STFT kernel and mel matrix. `_load` checks that the window (DFT row 0) and
  the mel matrix equal ours (tolerance 1e-6), and refuses otherwise. A fast test also pins
  the front end to librosa conventions via `transformers.audio_utils`.
- **Statistics.** Gram matrices of post-ReLU, pre-pool maps of blocks 1–5 (64…1024
  channels), raw (`gram_norm: none`, Gatys-style). Block 6 (2048 channels over 8×2
  positions) is rank-deficient and excluded by default. `embed` = the paper's 2048-d `fc1`
  embedding.
- **Sanity check** on ESC-50: rain → Rain / Rain on surface; airplane → Aircraft engine 0.82;
  water drops → Drip. Same top tags for full clips and for 2.56 s circular loops.
- **Bandwidth caveat.** CNN14's mels go to 14 kHz and the grid stops at 12 kHz. Bands
  12–14 kHz see only resampler leakage. On the default `grid` reference path this is common
  to target and output. The transparency control quantifies it (§26).

## 25. AST in two paths (new)

- **`ast` (mel-direct, `kaldi16k`):** the stage-1 judge, unchanged except for the default
  `time_mode`.
- **`ast_wave` (waveform, `vocos24k`):** grid → Vocos → 16 kHz (circular resampler) →
  Kaldi fbank in torch (circular framing) → the same `ASTJudge`. At T = 240 that is exactly
  256 Kaldi frames, so `crop_posemb` uses the same 256-frame position embeddings as stage 1.
  Requires periodic input under `crop_posemb`/`tile`.

The pair is the cleanest measure of what the vocoder does to one judge. The same network
is fed the "true" Kaldi features (stage 1) and the vocoded ones (stage 2). Note that the
transparency control (§26) shows **zero** bandwidth effect for `ast_wave` (1e-6), because
16 kHz is below the grid's 24 kHz: a built-in consistency check.

## 26. Vocoder transparency experiment (new)

`python -m soundnca.evaluate vocoder_transparency --config configs/vocos/clap_rain.yaml`.
No NCA is involved. For N real texture clips, one 2.56 s crossfaded loop each (at the
loudest position), every judge scores three versions:
- **(i) original** at the judge's native rate;
- **(ii) band-limited** to 24 kHz;
- **(iii) Vocos-resynthesised** (ii → grid → Vocos).

It reports the judge's **own training loss** between versions (relative stat distance,
judge-weighted), the embedding cosine, and, for scale, the same loss between clips of
**different** texture classes. The decomposition is:
- (i, iii) = total shift;
- (ii, iii) = vocoder only;
- (i, ii) = bandwidth only.

For grid-native judges it compares the clip's grid with the re-analysed Vocos output.

**Measured here (CPU, 20 clips = first clip of each of the 20 texture classes):**

| judge | total shift (loss) | vocoder only | bandwidth only | between-class (median) | **shift / between** | cos(orig, vocoded) mean / min |
|---|---|---|---|---|---|---|
| melgram | 0.034 | – | – | 2.45 | **1.4 %** | 0.9994 / 0.998 |
| mcdermott | 0.027 | – | – | 1.08 | **2.5 %** | 0.970 / 0.900 |
| panns | 0.082 | 0.056 | 0.030 | 1.24 | **6.6 %** | 0.984 / 0.951 |
| clap | 0.043 | 0.014 | 0.033 | 0.47 | **9.1 %** | 0.939 / 0.856 |
| ast_wave | 0.052 | 0.052 | 0.000 | 1.03 | **5.0 %** | 0.958 / 0.911 |

**Reading it.**
- **Size of the shift.** The vocoder alone moves every judge by **1–9 % of the typical
  between-class distance**. That bounds how far apart two cells of the stage-5 cross-judge
  table must be before a difference can be attributed to judges rather than to the vocoder.
- **CLAP.** CLAP is the most sensitive, and most of its shift is **bandwidth**: losing
  12–14 kHz moves CLAP more than Vocos itself does. That shift is a property of the
  24 kHz grid, not of the vocoder.
- **Per-clip cosine.** CLAP's worst clip has cos 0.856 between the original and the
  vocoded version, so per-clip CLAP embeddings are noticeably vocoder-sensitive. Average
  over many samples before comparing.

**[verify]** on GPU with more clips (`--n-clips 40`, two per class); 20 clips give one
value per class.

## 27. Checkpoint cadence (new) **[stage 2: decided by you; I chose the split cadence]**

**Problem (yours).** Writing a ~1 GiB pool to a Drive FUSE mount every 250 steps would
dominate wall-clock time: budget 30–100 s per write.

**Choice: split cadence.** Not local disk with background sync. Layout:
- `ckpt_<step>.pt`: model, optimiser, scheduler, scaler, RNG, config, target stats. A few
  MB, written every `log.ckpt_every` (250).
- `pool_<step>.pt`: the pool (0.73–1 GiB), written every `log.pool_every` (2000, a
  multiple of `ckpt_every`) **and at the end of every invocation**. A planned stop
  (`--max-steps` at the end of a Colab session) is therefore always an exact resume point.
- **Write order:** the pool first, then the checkpoint, so a checkpoint claiming a pool
  never points at a missing file.
- **Pruning** keeps the newest `keep_ckpts` checkpoints, the newest `keep_pools` pools,
  *and* every checkpoint whose pool is kept. The exact resume point can never be deleted
  (tested).
- **Resume:**
  - from a step with a pool, exact (tested);
  - from a step without one, the run **says so loudly**: a banner naming the step, the
    consequence (pool re-seeded, about pool_size / batch_size steps of re-growth), and the
    two ways to get an exact resume. Then it re-seeds and continues (tested);
  - `log.resume_prefer_exact: true` makes auto-resume pick the newest checkpoint that has
    a pool.
- **Timing logged.** Each checkpoint's wall time is logged as `ckpt_seconds` in
  `metrics.jsonl`/TensorBoard, so you can see the actual Drive cost.

**Why not local disk plus background sync.**
1. **Partial copies.** A Colab VM dies without warning, and a background copy in flight
   then leaves a partial file on Drive. Making that safe needs the same tmp-file + rename
   dance, now in a thread racing the training loop.
2. **No durability signal.** Drive's FUSE mount buffers writes. "Copied" is not "uploaded",
   and a thread cannot know when the data is durable, so a sync loop gives a false sense of
   safety exactly when the session dies.
3. **Silent loss.** If sync falls behind (a 1 GiB pool every few minutes on a slow mount),
   the newest checkpoint is silently never on Drive.
4. **Two code paths.** That is twice the surface for the exact-resume test.

The split cadence keeps one synchronous, atomic code path, testable on CPU. The cost of a
crash is explicit and bounded: at most `pool_every` steps of pool history (the model still
resumes from the latest checkpoint), never a corrupted file.

## 28. Temporal diagnostics and the sweep (new)

**`scripts/diagnose_temporal.py`** (your 4.1, extended by your A.2). It trains one config on
an impulsive texture (rain #0) and a smooth one (wind #0). It then builds both references'
targets *exactly as training would*, under every judge available on the grid, and prints
two 2×2 loss matrices per judge:
- **NCA samples × targets** (`--n` 4 per texture);
- **real held-out clips × targets.** These are the next `--n-heldout` (default 5) clips of
  each class, never the reference itself. This is the ceiling: how well the judge separates
  the two *real* textures at all. `--real-only` skips training and computes only this.

**Separation ratio.** Separation = distance(wrong target) / distance(right target). It is
computed **per sample and per clip**, and reported as mean, std, min–max and the number of
samples placed on the right side (> 1×). The matrices hold mean losses, and `diagnose.json`
keeps every per-sample value.

**Two separation ratios, because the first one was misleading.** While extending the script
I found that the separation in the first version is biased by the loss normalisation:
- **`separation`** uses the judge's *relative* training loss ‖s − t‖²/‖t‖². Its two columns
  are divided by **different** target norms, so a target with a large norm looks close to
  everything. Example: a quiet texture, whose mean log-mel lies far from normalised 0.
  On synthetic classes (CPU, toy scale) this misplaced 3/3 smooth clips under melgram
  (0.91×).
- **`sym_separation`** divides both distances by one shared scale per statistic,
  (‖t_a‖² + ‖t_b‖²)/2. It is a pure "which target is nearer". On the same synthetic clips
  it placed 3/3 correctly, and a unit test pins the difference.

`separation` is still reported because it is what the training signal sees.
`sym_separation` is the one that answers "does the judge tell the classes apart".

**Measured on real data (CPU, full size, no NCA).** Setup:
- ESC-50 rain vs wind, vocos24k grid, references through the shared Vocos (`grid` path);
- two disjoint reference pairs:
  - A: rain #0 / wind #0, held-out #1–5;
  - B: rain #6 / wind #6, held-out #7–11.

Real held-out rows only, as symmetric separation, mean ± std over 5 clips, and the number
placed on the right side:

| judge | pair A (rain #0 / wind #0): held-out rain | held-out wind | pair B (rain #6 / wind #6): held-out rain | held-out wind | **placed right, sym.** | placed right, training-loss ratio |
|---|---|---|---|---|---|---|
| melgram | 1.21× ± 0.26, 4/5 | 1.02× ± 0.12, 3/5 | **0.52× ± 0.20, 0/5** | 1.35× ± 0.35, 3/5 | **10/20** | 13/20 |
| mcdermott | **0.59× ± 0.10, 0/5** | 1.98× ± 0.36, 5/5 | 0.96× ± 0.17, 2/5 | 1.13× ± 0.18, 4/5 | **11/20** | 11/20 |
| panns | 1.51× ± 0.34, 5/5 | 1.10× ± 0.11, 4/5 | 1.50× ± 0.35, 4/5 | 1.16× ± 0.07, 5/5 | **18/20** | 18/20 |
| clap | 1.32× ± 0.46, 4/5 | 1.81× ± 0.41, 5/5 | 1.50× ± 0.41, 5/5 | 1.33× ± 0.09, 5/5 | **19/20** | 19/20 |
| ast_wave | 2.10× ± 0.70, 5/5 | 1.35× ± 0.18, 5/5 | 2.12× ± 0.44, 5/5 | 1.15× ± 0.10, 5/5 | **20/20** | 20/20 |

**Verdict on your question (does mel-Gram measure texture class?): no, not at the level of a single reference clip, and neither does McDermott.**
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

**The single-pair numbers from the first version are withdrawn.** They mixed a 4-step toy
NCA, one held-out clip and the biased ratio. Configs:
`configs/diagnose/temporal_{growing,anisotropic,mcdermott}.yaml`, on the vocos24k grid so
the waveform judges can score. Raw outputs of these runs were written to the
session scratchpad and are not kept; the command to reproduce them is
`python scripts/diagnose_temporal.py --config configs/diagnose/temporal_growing.yaml
--real-only [--impulsive rain:6 --smooth wind:6]`.

**`scripts/sweep.py configs/sweeps/freq_x_perception.yaml`** (your 4.3).
{none, seed, fixed} × {growing, anisotropic} on the synthetic texture, at a small scale
sized for a T4 (1500 steps, grid 128, pool 256). It runs sequentially, each run resumable,
and writes `summary.md` with the final loss and every term per run.

---

## Not verified here (CPU-only development machine)

- **Nothing ran on a GPU.** None of these is measured yet:
  - `--dry-run` peak memory, including the new full stage-2 path
    (`--dry-run --dry-run-judges clap panns ast_wave melgram mcdermott`);
  - fp16 behaviour of Vocos, HTSAT and CNN14;
  - real step times.

  CLAP at 10 s per sample is the most expensive judge: each training sample costs a full
  1001-frame HTSAT forward and backward. **Run the dry-run cell first.**
- **No full-length training run, at either stage.** The stage-1 CPU run (600 steps,
  synthetic texture, mel-Gram) learned the spectral envelope, not the transients: the
  lag-16 term stayed > 1.0. That is what §28's diagnostic is for.
- **Verified here on CPU:**
  - every equivalence in §1, §20, §23, §24 against its reference implementation or the
    checkpoint's own buffers;
  - the circular-vocoder periodicity;
  - the vocoder transparency table (§26);
  - the diagnostic and sweep scripts end to end at toy scale;
  - the diagnostic's real held-out rows at full size (§28), which need no NCA;
  - the CPU sweep in §5;
  - all tests: 128 fast and 5 download-gated slow ones, the slow ones with the real Vocos, CLAP, CNN14 and
    AST weights.
- **Guesses carried over from the image NCA papers:** overflow weight, `damage_start_step`,
  the AST/CLAP/PANNs layer sets, the lr schedule, and the 0.25 s loop crossfade.
