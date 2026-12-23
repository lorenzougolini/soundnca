# Migrating from stage 1 (0.1.0) to stage 2 (0.2.0)

**Short version.** Stage-1 checkpoints still load, evaluate and resume, and they keep their
stage-1 meaning. Stage-1 *results* on the `kaldi16k` grid cannot sit in the same
cross-judge table as stage-2 results. Everything that should be compared with a waveform
judge must be re-run on the `vocos24k` grid.

## 1. What happens to a stage-1 checkpoint

| | behaviour |
|---|---|
| loading (`evaluate`, `stability_check.py`, resume) | works. The stored config has no `config_version`; `config.upgrade_config_dict` treats it as version 1 and **pins every default that changed** to its stage-1 value: `nca.freq_mode: fixed`, `pool.damage_fill: zeros`, `data.reference_mode: crops`, AST `time_mode: tile`, `mel.power: 2.0`, and `log.save_pool` → `log.pool_every` (= `ckpt_every` if the pool was saved, else 0). The model therefore evaluates exactly as it was trained. |
| pool | stage-1 checkpoints carry the pool *inside* the file. `load_checkpoint` reads that layout too, so resume stays exact. New checkpoints write the pool to a separate `pool_<step>.pt`. |
| objective state | stage-1 checkpoints contain the whole frozen judge in `objective` (up to +350 MB for AST). It is ignored: only `target_*` entries are read and compared. To shrink old files: `torch.save({**s, "objective": {k: v for k, v in s["objective"].items() if k.startswith("target_")}}, path)`. |
| resuming a stage-1 run with the **new** code | auto-resume compares the upgraded stored config with the config you pass. Pass the frozen stage-1 config (`configs/stage1/<name>.yaml`), not the new `configs/<name>.yaml`; the latter has new defaults and is refused as "config changed". |
| bit-exactness of a resumed stage-1 run | **not guaranteed across the code change.** `build_experiment` now re-seeds the RNG right before building the NCA (NOTES.md §15). A resumed run restores the model, optimiser, pool and RNG from the checkpoint, so it continues correctly. But a stage-1 run *restarted from step 0* with the new code will not reproduce stage-1 weights bit for bit, because the initial NCA weights differ. Statistically it is the same experiment. |

## 2. Config changes

| key | stage 1 | stage 2 default | notes |
|---|---|---|---|
| `config_version` | (absent) | 2 | stage-1 dicts are upgraded automatically |
| `mel.power` | (absent, = 2) | 2.0 | 1.0 on the vocos24k grid (magnitude) |
| `vocoder.name` / `.params` | (absent) | `none` | `vocos` on the vocos24k grid |
| `nca.freq_mode` | (implicit `fixed` if `freq_pos_channels > 0`) | **`seed`** | `freq_pos_channels` now means "number of ramp features" and must be ≥ 1; use `freq_mode: none` for none |
| `pool.damage_fill` | `zeros` | **`seed`** | new option `floor` |
| `judge.params.time_mode` (AST) | `tile` | **`crop_posemb`** | `tile` now forces loop references |
| `data.reference_mode` | (crops) | **`auto`** | loops for melgram, mcdermott, AST-tile and all waveform judges |
| `data.loop_crossfade_s` | – | 0.25 | |
| `judge.reference_path` | – | `grid` | waveform judges only |
| `log.save_pool` | `true` | **removed** | replaced by `log.pool_every` (2000), `log.keep_pools`, `log.resume_prefer_exact` |
| `configs/ablation_anisotropic.yaml` | ablation | **moved** | first-class `configs/melgram_rain_aniso.yaml`; the stage-1 file is kept as `configs/stage1/ablation_anisotropic.yaml` |
| `configs/base.yaml` mel block | inline | moved to `configs/grid/kaldi16k.yaml` | base includes it |

**Exact stage-1 semantics:** `configs/stage1/{melgram,mcdermott,ast}_rain.yaml` and
`ablation_anisotropic.yaml` pin all of the above to their stage-1 values.

## 3. Which stage-1 results must be re-run on the Vocos grid

The cross-judge table (stage 5) needs **one grid for all rows and columns**. Waveform judges
(CLAP, PANNs, AST-wave) exist only on `vocos24k`, so every NCA in the table must be trained
on `vocos24k`. A `kaldi16k` NCA cannot be vocoded: no vocoder speaks that convention, and the
adapter refuses rather than remapping (NOTES.md §2, §9).

| stage-1 result | re-run on vocos24k? | config |
|---|---|---|
| mel-Gram on rain | **yes**, if it is to appear in the table | `configs/vocos/melgram_rain.yaml` |
| McDermott on rain | **yes**, same | `configs/vocos/mcdermott_rain.yaml` |
| AST (mel-direct) on rain | **yes, as `ast_wave`** | `configs/vocos/ast_wave_rain.yaml` |
| anisotropic ablation | yes | `configs/vocos/melgram_rain_aniso.yaml` |
| AST mel-direct vs AST-wave | keep **both** | the pair measures what the vocoder does to one fixed network (NOTES.md §25) |
| anything trained with `tile`, `damage_fill: zeros` or `freq_mode: fixed` | re-run with the new defaults if it is a headline result | `tile` had a biased target (§14); `zeros` tested corruption, not erasure (§11) |
| regeneration curves | **re-evaluate** with `evaluate regenerate --fills seed floor zeros` | the `floor` curve is the erasure result |
| stability, length generalisation | re-run per new model | grid-specific |

Results that may stay on `kaldi16k`: anything that is purely a property of the mel-direct AST
judge (e.g. the AST time-mode comparison) or of the NCA's dynamics on that grid (stability,
equivariance). Label them as `kaldi16k` and keep them out of the cross-judge table.

## 4. Code API changes (for your own scripts)

- `JudgeAdapter(source, judge, allow_mel_remap, vocoder=None)`: waveform judges need
  `vocoder`. Calling the adapter returns a `WaveTensor` for them.
- `WaveTensor(data, sample_rate, periodic=False)`: new `periodic` field.
- `build_judge(name, params, grid_spec, n_frames, norm=None)`: new names `ast_wave`, `clap`,
  `panns`; `norm` passes the grid's visible normalisation to melgram.
- `SoundNCA.damage_fill(kind, ...)`, `SoundNCA.floor_state(...)`: new.
- `save_checkpoint(dir, step, state, keep, pool=None, keep_pools=1)` and
  `load_checkpoint(path, with_pool=True)`: the pool lives in a separate file.
- `Objective.target_state()`: what checkpoints store.
- `evaluate.regenerate(..., fills=[...])`, `evaluate.vocoder_transparency(...)`,
  `evaluate.build_scoring_judge(...)`: new.
- `audio.MelSpec.power`, `audio.KALDI16K`, `audio.VOCOS24K`, `audio.reference_loops`,
  `audio.make_loop`, `wave_to_logmel(..., circular=)`: new.
- `requirements-clap.txt` and the `clap` extra are gone (CLAP comes from transformers).
