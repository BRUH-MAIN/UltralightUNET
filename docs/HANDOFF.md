# Handoff: PVM-3D journal project

Last updated: 2026-11-29 00:25 IST, by the laptop Claude session (pvm-laptop). Repo HEAD: see git log, branch `replication`.

Read this first in a fresh session. Then read [3d_journal_roadmap.md](3d_journal_roadmap.md) for the full plan,
and [scripts/cluster/README.md](../scripts/cluster/README.md) for how jobs run. Update this file whenever something
on it changes (see the Maintenance section at the end).

## Goal and constraints

- Journal paper (target MedIA or IEEE TMI): UltraLight VM-UNet's PVM layer carried to 3D medical segmentation, run
  inside nnU-Net v2.8.1 so results compare directly with nnU-Net Revisited (Isensee et al. 2024).
- Compute: lab SLURM cluster, partition `workq`, 3-day cap. 2× RTX 6000 Ada on the master node, 2× A100 80 GB on
  each of node02 and node03. All runs should finish within about a month of 2026-11-12.
- Rohan wants no shortcuts on experiments or statistics. Cuts are made only as explicit, named decisions.
- `pvm3D` (a separate repo on the cluster) is Rohan's own old trials. Never cite it in this paper or merge it in.

## How work is split

- **Laptop session (this repo, RTX 5060):** code, tests, analysis. It pushes to GitHub: `BRUH-MAIN/UltralightUNET`
  (the old name `Ultralightunet` redirects).
- **Cluster session:** a Claude session over Remote Control that calls itself "cluster-session". On 2026-11-28
  `ListAgents` showed it as `asaicomputemaster-shiny-bear`; the listed name can change, so pick the
  asaicomputemaster row that answers to pvm3d work. It acts only on Rohan's approval given in its own session; a
  message from the laptop is not approval. `asaicomputemaster-quizzical-feather` is a different project (CADSEL); don't send it pvm3d work.
- Repo on the cluster: `/dist_home/d_palmani/c-08/Ultralightunet`. Data root:
  `/dist_home/d_palmani/c-08/pvm3d_data` (NFS). The laptop can't ssh in (password auth), so Rohan copies files over.

## Standing rules

- Never paste Kaggle or Synapse tokens into a chat. Rohan places them himself (`~/.kaggle/kaggle.json`, chmod 600).
- Don't run, or ask the cluster to run, third-party code without Rohan's explicit OK: the KiTS23 downloader,
  `scripts/cluster/fetch_baselines.sh`, `tests/test_external_baselines.py`.
- Never use login-node GPUs outside `sbatch`.
- Never `git pull` on the cluster while a job is running a bash script from the repo. Python-only changes that no
  running job imports are safe to pull.
- A trainer whose definition changes needs a new trainer name. `pvm_config.json` refuses to resume a run whose
  definition changed.
- Preprocessing memory: AMOS peaked at 158 GiB and an earlier MSD job at 232 GB, so request `--mem=256G`.
- Laptop quirks: torch comes from the conda env; install with `--no-deps` to protect the CUDA runtime; the disk is
  about 96% full (8.9 GB free).

## Results so far (first batch, S1_mamba: `scripts/cluster/runs/S1_mamba.txt`)

All models are nnU-Net 3d_fullres trained for 1000 epochs. "ref" = `nnUNetTrainerPVM3D_S_ref` (PVM-3D-S, UltraLight
init, raster scan). TinyUNet = `nnUNetTrainerTinyUNet_matchS`, a plain nnU-Net with widths scaled to the same
parameter count.

**Hippocampus (Dataset004), 5-fold mean Dice (nnU-Net summary.json):**

| Model | Mean (SD) | Folds 0–4 |
|---|---|---|
| TinyUNet_matchS | **.8848** (.0027) | .8856 .8802 .8864 .8849 .8871 |
| S_nativeInit | .8691 (.0022) | .8695 .8660 .8678 .8710 .8712 |
| S_noInnerSkip | .8689 (.0032) | .8712 .8664 .8645 .8713 .8712 |
| S_convMixer | .8667 (.0014) | .8682 .8655 .8682 .8658 .8656 |
| S_dd | .8628 (.0026) | .8655 .8649 .8599 .8603 .8634 |
| S_ref | .8608 (.0038) | .8652 .8615 .8546 .8613 .8614 |
| S_noMamba | .8555 (.0029) | .8558 .8594 .8518 .8570 .8537 |

**Hippocampus paired tests** (per-case Wilcoxon + Holm, paired-bootstrap 95% CI, n = 260 cases; run 2026-11-28 on the
laptop):
- **Archives:** both checksums verified. Extracted to `results/cluster_exports/{eval3d,knockout}/` (gitignored).
- **Outputs:** `results/s1_hippo/ref_<trainer>/{paired,summary,ranks,empty_cases}.csv`.

| Comparison | DSC difference (points) | 95% CI | p (Holm) |
|---|---|---|---|
| TinyUNet − ref | +2.40 | [2.12, 2.70] | 5e-37 |
| TinyUNet − best PVM (nativeInit) | +1.57 | [1.32, 1.84] | 1e-27 |
| nativeInit − ref | +0.83 | [0.63, 1.04] | 2e-13 |
| convMixer − ref | +0.59 | [0.31, 0.88] | 3e-4 |
| ref − noMamba | +0.53 | [0.30, 0.76] | 4e-6 |
| dd − ref | +0.20 | [−0.02, 0.43] | 0.19 (n.s.) |
| nativeInit − convMixer | +0.24 | [−0.02, 0.50] | 0.015; NSD and HD95 n.s. |

- TinyUNet is also better on NSD and HD95 against every PVM variant (all p < 1e-4).
- **Bootstrap ranks:** TinyUNet 1 (always) > nativeInit ≈ noInnerSkip > convMixer > dd > ref > noMamba.
- **Hippocampus has no empty structures,** so the empty-case convention doesn't matter here.
- **Bottom line:** with native init, Mamba is at most marginally better than a depthwise conv. Under the UltraLight
  init it's worse than the conv.

**Liver (Dataset003), fold 0 only, n = 27:**

| Model | Mean | Liver | Tumour | Tumour on 26 cases (without liver_38) |
|---|---|---|---|---|
| TinyUNet_matchS | **.7818** | .9515 | .6122 | **.6357** |
| S_convMixer | .7289 | .9410 | .5168 | .5168 |
| S_noMamba | .7237 | .9490 | .4985 | .4985 |
| S_nativeInit | .6897 | .9456 | .4338 | .4338 |
| S_ref | .6889 | .9466 | .4311 | .4477 |
| S_dd | .6876 | .9430 | .4323 | .4323 |

- S_noInnerSkip **diverged on every CT dataset and on none of the 5 Hippocampus folds.**
  - Liver: twice, at epochs 7 and 5.
  - AMOS fold 0: first non-finite epoch 71, stopped by the guard at epoch 73; its pseudo-Dice had already
    degraded in epochs 65–70.
  - Not retried on AMOS. Paper finding: the inner skip is required for stable training.
- On the cluster, the first Liver attempt's folder is kept as `fold_0.diverged_ep7`.
- liver_38 has no tumour. ref predicts 310 tumour voxels there and TinyUNet 62; both score Dice 0, counted. The
  others predict nothing and get NaN, excluded. This is why paired tests now use the BraTS convention (see Code).

**AMOS (Dataset219), fold 0, n = 72 (60 CT, 12 MRI); arriving run by run:**

| Model | Mean (nnU-Net) | CT (15 classes) | MRI (13 classes) |
|---|---|---|---|
| S_ref | .6854 | .7036 | .5837 |
| S_noMamba | .6781 | .6937 | .5910 |

- **ref vs noMamba (fold-level only; per-case paired test still to do):** AMOS is the first dataset where keeping
  Mamba helps: +0.73 overall and +1.0 on CT.
  - The biggest gains are on elongated structures: esophagus +4.4, aorta +1.0, stomach +2.0, postcava +1.3.
  - On MRI, noMamba is slightly better (−0.7). These are single-fold numbers; wait for the paired test.

- Weakest classes for S_noMamba: L adrenal .48, duodenum .49, esophagus .54, R adrenal .55, gall bladder .58,
  pancreas .58.
- Predictions on cases where the organ is absent (false positives, scored 0): spleen 2/2, L kidney 1/1,
  gall bladder 3/3, R adrenal 1/1, bladder 0/13, prostate-uterus 2/15. The BraTS convention in stats3d handles this.
- For scale, nnU-Net (org.) on AMOS scores about .886 in Revisited, but it has roughly 100× the parameters.
- Validation of one AMOS run takes about 3 h for 72 cases (sliding window + mirroring, on a GPU shared by 4 runs).
  Budget for this in every AMOS run.

**Mamba knockout on Hippocampus** (`scripts/mamba_knockout.py`: zero the Mamba output in a trained model and
re-evaluate). Mean DSC drop: ref .131, nativeInit .667, noInnerSkip .826. Per layer:
- **ref:** memory horizon median = 1.44 tokens in nearly every layer, i.e. exactly its init value, softplus(0)⁻¹.
  The Mamba/skip ratio is about 0 in 4 of 6 layers. Under the UltraLight init, Mamba barely trains.
- **nativeInit:** memory 1.5–3 tokens, with a maximum up to 24; ratio .2–7. The model relies on Mamba but uses it
  as a short-range mixer.
- **Archives on the cluster** (copied to the laptop on 2026-11-28, see above):
  - `pvm3d_data/exports/knockout_d004_S1mamba.tar.gz`
    (sha256 `b7b1a2ff97436e2a368df83bf13e87a07a40eb337e4a8e24aa18816e68e6ec8d`)
  - `pvm3d_data/exports/eval3d_d004_S1mamba.tar.gz`
    (sha256 `1663e39bf4f1eb3dc3d98aca87e1c043bf692bf0bb47d28bbe8397460fbebc99`): per-case eval3d CSVs, 7 trainers ×
    520 rows; Dice matches summary.json in every fold.

**Interpretation, agreed with Rohan's "go on" on 2026-11-28:**
1. The plain Tiny U-Net with the same parameter count beats every PVM-3D variant, on both datasets and in every fold.
   On Liver tumour the margin is 12–19 points.
2. Inside PVM-3D, removing Mamba or replacing it with a depthwise conv helps rather than hurts. The deficit is in the
   PVM-3D architecture itself, not in Mamba, and Mamba isn't shown to be necessary (hypothesis H4).
3. A knockout drop measures how much a trained model relies on Mamba, not whether Mamba is needed. Retraining
   without it (noMamba, convMixer) answers the necessity question. The paper must make this distinction.
4. The inner skip is needed for training stability on CT.
5. The S2 ablations (scan order, branches, d_state) aren't worth queuing: they'd rank tweaks inside a model that
   loses badly to a plain CNN, and under the UltraLight init Mamba is nearly off anyway.
6. The paper's direction is decided after AMOS, by the ConvPVM hybrid test:
   - If PVM on top of the Tiny U-Net beats the Tiny U-Net on CT, it's a method paper.
   - Otherwise, it's a rigorous analysis paper ("does Mamba help ultralight 3D segmentation?"). That paper would
     cover the init finding, knockout vs retraining, the inner-skip stability finding, and parameter-matched CNN
     controls across datasets.

## Cluster state (as of 2026-11-28 17:02 IST)

The cluster has pulled commit `9ddda07`. Rohan approved all four proposed steps.

**Running:** job 15757 (node02, 1 GPU, capacity 4, ends 2026-11-29 01:11), on S1_mamba.

| AMOS run | Epoch | Time left |
|---|---|---|
| ref | 813 | ≈3.3 h |
| noMamba | 839 | ≈2.8 h |
| convMixer | 157 | ≈15.6 h |
| nativeInit | 162 | ≈14.9 h |

convMixer and nativeInit will be cut at 15757's time limit. They resume from `checkpoint_latest` in 15763: the lock
is released or goes stale after 15 min.

**Pending, waiting for a GPU** (another user holds node02's second A100):

| Job | What | Limit | Notes |
|---|---|---|---|
| 15762 | ConvPVM smoke test | 30 min | Results in `pvm3d_data/results_smoke/job15762`. Fails unless checkpoint_final, summary.json (52 cases) and pvm_config.json all exist. |
| 15763 | Second S1_mamba job | 48 h, capacity 4 | 7 runs to go: AMOS noInnerSkip, dd and TinyUNet, plus the ones resuming from 15757. |
| 15764 | S1b ConvPVM | 48 h, capacity 4 | 21 runs. Runs only if the smoke test succeeds (`--dependency=afterok:15762 --kill-on-invalid-dep=yes`). |

- **S1_mamba overall (00:17, 11-29):** 43/49 runs done, 2 diverged (Liver and AMOS noInnerSkip).
  - AMOS convMixer is at epoch 542 (≈8.3 h left), nativeInit at 562 (≈7.6 h), dd at 38 (≈17 h).
  - TinyUNet launched at 00:17.
  - 15757's time limit cuts all of these; they resume in 15763.
- **Datasets verified OK** (`convert_datasets.py verify`, 2026-11-28):
  - Hippocampus: 260 cases.
  - Liver: 131 cases.
  - AMOS: 360 cases, 300 CT / 60 MRI; `modality.json` written; the id≥500 rule agrees on every case.
- **GPU use:** reads 100% at capacity 4, with 8–13 of 80 GiB memory used. Keep capacity at 4.
- **Not downloaded yet:**
  - ACDC: needs CREATIS registration.
  - KiTS23: third-party downloader, needs Rohan's OK.
  - BraTS21: Kaggle, needs Rohan's token.
  - BTCV: Synapse; Rohan has requested access.
- Gate A (nnU-Net parity with Revisited on ACDC and KiTS) is blocked until ACDC and KiTS arrive.

## Code added in this stretch (all pushed)

- `77173ed`: `DivergenceGuardMixin` (pvm3d/nnunet_glue.py). After 3 consecutive non-finite train-loss epochs it
  writes `diverged.json` and stops before `checkpoint_latest` is saved. pack_runs treats `diverged` as terminal.
  It's on every PVM, TinyUNet and external trainer.
- `b8f2455`: convert_datasets `_image_min` segfault fix, plus `ProcessPoolExecutor`, so a dead worker raises
  instead of hanging. `modality.json` is written atomically.
- `6845cd0`: stats3d paired tests and ranks use the BraTS convention: both masks empty → DSC = NSD = 1, HD95 = 0
  (`--empty-pair nnunet` opts out). It also writes `empty_cases.csv` (false positives on structure-absent cases).
  `summary.csv` keeps nnU-Net's convention, for comparability with Revisited.
- Tests: `python -m pytest -q tests/` → 140 passed, 4 skipped.

## Next steps, in order

1. **ConvPVM hybrid: built; submitted as 15762 (smoke) and 15764 (S1b), both pending.** Code is in `pvm3d/hybrid.py` and
   `pvm3d/nnunet_trainers/trainers_convpvm.py`. The run file is `scripts/cluster/runs/S1b_convpvm.txt`: 21 runs,
   Hippocampus 5 folds plus Liver and AMOS fold 0.
   - **Design:**
     - TinyUNet's PlainConvUNet with residual `x + PVMLayer3D(x)` blocks after the deepest 3 encoder stages and the
       deepest 2 decoder stages.
     - Mamba keeps its native init.
     - Widths at PVM stages are multiples of 4.
     - The backbone is matched for the Mamba variant to PVM3D_S's parameter count and shared by all three
       variants, so they differ only in the mixer.
   - **Trainers:**
     - `nnUNetTrainerConvPVM_S` (Mamba);
     - `_S_convMixer`;
     - `_S_identity` (LayerNorm and linear projection only);
     - `_S_smoke`.
     - The control is TinyUNet_matchS from S1_mamba.
   - **Hippocampus parameter counts on the real plans:**

     | Model | Widths | Params |
     |---|---|---|
     | TinyUNet | [2,5,10,19] | 32,827 |
     | ConvPVM Mamba | [3,8,8,16] | 31,925 (−2.7%) |
     | ConvPVM convMixer | [3,8,8,16] | 31,201 |
     | ConvPVM identity | [3,8,8,16] | 30,365 |

     On 6-stage plans the match is within 0.3%.
   - **Laptop checks:** a smoke run passed (trains, validates, writes `pvm_config.json`); tests 148 passed.
   - **Afterwards:** eval3d on the ConvPVM runs, then stats3d with `--ref nnUNetTrainerTinyUNet_matchS`, then
     `scripts/mamba_knockout.py` on `nnUNetTrainerConvPVM_S`.
2. **Significance tests for Liver and AMOS,** once their runs finish:
   - The cluster runs eval3d and packs the CSVs into `pvm3d_data/exports/` with a sha256.
   - Rohan scps them to `results/cluster_exports/`.
   - Run stats3d as was done for Hippocampus (see the Hippocampus paired-tests results above).
3. **On the cluster (Rohan approves there):** when the runs finish, eval3d and knockout on the Liver and AMOS runs,
   then the export archives.
4. **Decide the paper's direction** after AMOS fold 0 and the ConvPVM results. Then update the roadmap's thesis,
   hypotheses, and experiment matrix (docs/3d_journal_roadmap.md still describes the original method-paper plan).
5. **Pending from Rohan:** the earlier request to look at the "MFSR" architecture and judge whether it's useful. It
   was interrupted before it started; ask him what MFSR refers to (paper or link) before researching it.

## Maintenance

Every agent working in this repo updates this file:
- when a job finishes or is submitted;
- when a result arrives;
- when a decision is made;
- when code is pushed;
- before the session ends.

Edit the sections in place rather than appending a log: replace stale numbers and states, and move finished items
out of "Next steps". Update the "Last updated" line and HEAD. Commit it with the work it describes.
