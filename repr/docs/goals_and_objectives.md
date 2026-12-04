# Project Goals & Engineering Objectives (`repr/docs/`)

This document explains in detail **what we want to achieve** scientifically, algorithmically, and on the **JUPITER** supercomputer (NVIDIA GH200 120 GB nodes, ~95 GB usable CUDA VRAM per GPU, Slingshot-11 interconnect) with the **Horizon Disentangled** benchmark and scaling suite.

---

## 1. Scientific & Clinical Mission

**Horizon Disentangled** is a Causal AI framework for longitudinal oncology ("Digital Twin") modeling tumor progression and treatment response across brain (**GBM / LUMIERE**) and breast (**I-SPY 2 / MinCrop**) cohorts.

1. **Phase A — Multimodal Feature Extraction (`stage1_supervisors`)**: Extract 3D anatomical/oncological representations using foundation 3D vision backbones (`SwinUNETR` / `VoComni-H` 998.9M, `BrainSegFounder`, `SuPreM`, `VISTA3D`, `MedNeXt`) fused with clinical tabular data.
2. **Phase B — Hierarchical Causal Disentanglement (`stage2_causal_vae`)**: Disentangle high-resolution 3D volumes into anatomy (`Z_A`), coarse spatial disease (`U_D`), global disease (`z_D^glob`), patient state (`Z_P`), and scanner style (`Z_S`) using a ~756M-parameter Two-Scale Hierarchical Causal VAE.
3. **Phase C — Coupled Biophysical PDE-NJDE Dynamics (`stage4_dynamics`)**: Evolve spatial disease field `U_D(t)` and 160-D systemic state `v_sys(t)` continuously via RK4 integration of biophysical PDEs (`Fisher-KPP + Darcy + LQ radiotherapy` for GBM; `Extended Tofts PK` for breast) coupled with a Systemic Neural Jump ODE.

---

## 2. Core HPC & Benchmarking Objectives (All Verified on JUPITER)

### Goal 1: Apples-to-Apples Single-Node & Multi-Node Scaling (1 → 4 → 8 → 16 GPUs)
- **What we wanted**: Fair weak/strong scaling measurements with identical `compile=False, use_spectral=True, bf16` settings across 1-GPU, 4-GPU (1 node NVLink-C2C), 8-GPU (2 nodes Slingshot-11), and 16-GPU (4 nodes Slingshot-11).
- **Measured Results (`Jobs 3114093, 3146370, 3146371`)**:

| Phase | 1-GPU | 4-GPU (1 node) | 8-GPU (2 nodes) | 16-GPU (4 nodes) | 16-GPU Speedup / Eff. |
|---|---:|---:|---:|---:|---:|
| **A** (`SwinUNETR-48`, DDP) | 27.54 vol/s | 107.59 vol/s (97.7%) | 215.02 vol/s (97.6%) | **422.52 vol/s** | **15.34× (95.9%)** |
| **B** (`CausalVAE-756M`, FSDP)* | 21.65 vol/s | 84.70 vol/s (97.8%) | 93.18 vol/s (54.3 GB) | **185.50 vol/s** (54.2 GB) | **1.99× 2→4 nodes (99.5%)** |
| **C** (`Spectral-GBM` 4mm, DDP) | 17.29 traj/s | 68.63 traj/s (99.2%) | 137.57 traj/s (99.5%) | **275.28 traj/s** | **15.92× (99.5%)** |

*\*Note: 8-GPU and 16-GPU Phase B runs include decoder gradient checkpointing (`54.2 GB` vs. `72.5 GB`), so 2→4 node comparison measures exact Slingshot-11 FSDP scaling (`99.5%`).*

- **Zero-Cropping Native 3D Multi-Node Scaling (4 → 8 → 16 GPUs)**:
  - **Phase A `VoComni-H` (998.9M, `(4,256,256,192)`, `batch=2/gpu`, FSDP + compile, pretrained `VoComni_H.pt`)**: `10.79 vol/s` (4-GPU, `50.2 GB`) → `20.15 vol/s` (8-GPU, `49.4 GB`, **93.4%**) → **`38.30 vol/s`** (16-GPU, `49.1 GB`, **88.7%**).
  - **Phase B `CausalVAE` (`l2=256`, `batch=4/gpu`, `(16,64,64,48)→(4,256,256,192)`, FSDP + DW-sep + ckpt)**: `32.00 vol/s` (8-GPU, `39.9 GB`) → **`63.57 vol/s`** (16-GPU, `39.8 GB`, **99.3%** 2→4 node efficiency).

### Goal 2: Zero-Cropping Native Resolution & High GH200 VRAM Occupancy
- **Cross-Phase Fragmentation**: Solved via separate `torchrun` processes per phase + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Phase A (`VoComni-H` 998.9M at `(4,256,256,192)`)**: `50.16 GB` (**52.8%**) ceiling with `torch.compile` fusing Swin3D attention (eager mode hits OOM at `batch=2` due to `13.3 GiB` attention workspace).
- **Phase B (`CausalVAE` 746.7M–756M at `(4,256,256,192)`)**: Solved `40.50 GiB` `F.conv3d` `im2col` workspace via `--l2-channels 256` (`66.16 GB` / **69.6%** @ `14.22 vol/s`), and via depthwise-separable `final_conv` + decoder checkpointing (`75.08 GB` / **79.0%** at `l2=512`).
- **Phase C (`Spectral-GBM-Solver`)**: cuFFT spectral Laplacian/Gradient reaches `79.14 GB` (**83.3%** at `batch=56`), `90.39 GB` (**95.1%** at `batch=64`), and `69.85 GB` (**73.5%**) on a `2mm` ultra-fine `(96, 112, 80)` grid.

### Goal 3: Real HDF5 DataLoader Integration (`horizon_master.vds.h5`)
- Implemented [`VisitLevelHDF5Dataset`](../src/pipeline/data/visit_dataset.py) indexing `gbm_lumiere.h5` (638 visits) and `breast_ispy2_s00..s07.h5` (1,421 visits) with CUDA-event I/O vs. compute overlap telemetry (`Jobs 3146369, 3147269`):
  - **LUMIERE `(4,256,256,192)` + `VoComni-H` (`num_workers=0`, sync)**: `3.92 vol/s`, **`1,258.5 ms/step`** exposed I/O stall (`61.7%` I/O stall, `38.1%` GPU compute busy).
  - **LUMIERE `(4,256,256,192)` + `VoComni-H` (`num_workers=8, prefetch=2`, async)**: **`10.79 vol/s`** (**2.75× speedup**), **`0.27 ms/step`** exposed I/O (**100.0% I/O overlap**, `99.6%` GPU compute busy — matching synthetic GPU throughput!).
  - **I-SPY2 Breast `(4,256,256,128)` (`SwinUNETR-48`, `batch=4`, `num_workers=8`)**: **`14.44 vol/s`**, `82.51 GB` (**86.9%** VRAM), `0.21 ms/step` exposed I/O (**100.0% overlap**, `99.9%` compute busy).

### Goal 4: XNAT Checkpoint Integration (`HORIZON_CHECKPOINTS` Resource `40121`)
- Core weights downloaded via [`download_xnat_checkpoints.py`](../scripts/download_xnat_checkpoints.py) (`VoComni_H.pt` 4.33 GB reconstructed, `VoComni_L/B`, `BrainSegFounder`, `SuPreM`, `MedVAE` 4×/8× 3D, `VISTA3D-CTMR`, Stage 1–4 checkpoints, `configs/`).
- Validated on 4× GH200 via [`validate_checkpoints.py`](../scripts/validate_checkpoints.py) (`Job 3147268`, finite bf16 fine-tuning steps on real LUMIERE HDF5 data):
  - `BrainSegFounder-BRATS`: `182/182` tensors, `grad_norm=0.1426`, loss `1.0099→1.0096`
  - `SuPreM-SwinUNETR`: `126/126` (`1ch→4ch` adapted), `grad_norm=0.1465`, loss `1.0099→1.0096`
  - `VoComni-H-1B` (FSDP `FULL_SHARD`): `126/126` (`1ch→4ch` adapted), `grad_norm=0.1494`, loss `1.0099→1.0094`
  - `medvae_4_1_3d`: `204/204` offline LDM tensors, `grad_norm=0.0967`, loss `0.0336→0.0324`
  - `medvae_8_1_3d`: `248/248` offline LDM tensors, `grad_norm=0.1943`, loss `0.0564→0.0557`
  - `stage2_causal_vae`: `325/330` tensors, `grad_norm=0.1396`, loss `0.0123→0.0087`
  - `stage4_gbm_dynamics`: `60/64` tensors (spectral buffers excluded), `grad_norm=624.0`, loss `-64.0→-91.5`

### Goal 5: Zero-Mock, Zero-Leakage End-to-End Oncology Training & Held-Out Digital-Twin Validation
- **First-pass cleanup**: Eliminated every synthetic placeholder batch, `torch.randint` label, `phi=0`, `disp=0` warper, unbounded negative `vCLUB` divergence, `MedVAE` 43 GiB bottleneck OOM, `static_clinical` target-column leakage (`lumiere` indices 3–4, `ispy2` index 1), and multi-GPU RK4 DDP reducer mismatch.
- **Second-pass forensic leak/stub/label fixes (Dec 2, 2026)**:
  1. **Phase C / Stage 5 Future-Scan Leakage Removed**: `build_real_event_schedule()` (`phase_c_dynamics.py`) and `evaluate_end_to_end.py` now construct resection masks strictly from baseline `t=0` `seg_coarse[0]` rather than subtracting future `seg_coarse[k]` scans.
  2. **Phase B Stage 1 Head Restored**: `_load_stage1_head()` + `_compute_stage1_risk_probs()` (`phase_b_latents.py`) execute the trained Stage 1 `TabularEncoder -> CrossAttentionFusion -> dior_cat` weights instead of the earlier placeholder `pass` + `np.tanh` summary.
  3. **Breast I-SPY2 FTV Bitmask Fixed**: `dataset.py` now extracts real UCSF FTV lesion voxels (`raw_mask[0] == 0` when `raw_mask.max() > 0`) before `standardize_spatial_shape` (resolving the prior bug where nonzero exclusion/VOI bits labeled 3.6M–8.7M background voxels as tumor), and `phase_a_encode.py` computes single-compartment union `tumor_vol_vox`.
  4. **Stage 1 Ordinal Supervision & RANO Target Cleaned**: `stage1_supervisors/trainer.py` masks `dior_loss_fn` strictly to `rano_ordinal >= 0` (removing pseudo-ordinal fallbacks on Breast and ungraded LUMIERE visits), and `real_dataset.py` targets the first post-baseline evaluable RANO visit instead of lifetime `max()` (which collapsed 91.1% of LUMIERE patients to `PD`).
  5. **Real Stage 5 Uncertainty & Strict Checkpoints**: `evaluate_end_to_end.py` fails loudly without trained Stage 1 weights, draws Breast `pcr_prob` uncertainty via `M=8` MC Dropout forward passes, and computes lesion `ser_mean` inside the real tumor mask.
  6. **FP32 Stage 1 Losses & Unclamped Breast NACT Latents (Dec 3, 2026)**: Computed all Stage 1 losses in explicit FP32 (`DifferentialOrdinalLoss`, `LogisticHazardLoss`, `SurvRNCLoss`) to eliminate `bfloat16` `log(1 - 1)` `NaN`s and `cdist` 0-distance gradient spikes, and removed destructive `[0.05, 0.95]` / `[0.0, 0.3]` latent-channel clamping inside `BreastFastSlowBiophysicalPDE.apply_chemotherapy_jump()`.
- **Verified Post-Audit End-to-End Held-Out (`split=2`) Results**:
  - **Breast (I-SPY2, `Jobs 3157660` + `3160480`, `N=271 train / 58 val / 58 test`)**:
    - Stage 1 (`SuPreM`, zero pseudo-ordinal labels): held-out `test pcr_auroc=0.5904` (val peak `0.6355`), `pcr_acc=68.97%`, `pcr_brier=0.2147`.
    - Stage 2 Causal VAE on UCSF FTV lesion masks + Stage 3 OOD: `val_recon_l1=0.0319`, localized lesion `val_tumor_dice=0.1372` (`0.1495` on `N=20` test subset); `59/1,421` visits OOD-flagged.
    - Stage 4 Breast Fast-Slow PDE-NJDE: `val_u_mse=4.67070` vs persistence `6.16974` (`-24.3%`); held-out `split=2` (`N=20`) **`stage4_test_traj_u_mse=4.55705` vs `persist=5.84173` (`-22.0%`)**.
    - Stage 5 Digital Twin: `20/20` patients (`ISP2_120001`: FTV `25.83 → 4.63 cm³`, `-82.1%`, lesion `SER=3.0`, MC Dropout `sd=0.011`), `mean_concordance=0.989`, `darcy_warped_3d_decoded=true`, EU AI Act Art. 10–15 `Compliant` / `Active`.
  - **GBM (LUMIERE, `Jobs 3157659` Phase A + `3160666` Stages 1, B–5, `N=64 train / 14 val / 13 test`)**:
    - Stage 1 (`BrainSegFounder`, FP32 losses, zero `NaN`s, first post-baseline evaluable RANO): `val c_index=0.5974` (`train_loss=4.8519`); held-out `split=2` `c_index=0.5197`, `dior_acc=0.5385`, `dior_mae=0.4615`.
    - Stage 2 Causal VAE + Stage 3 OOD: `val_recon_l1=0.0538` (`0.0534` on `N=13` test subset), `val_tumor_dice=0.2183` (`0.2322` on `N=13` test subset); `30/638` visits OOD-flagged (`threshold_95=3.0805`).
    - Stage 4 GBM PDE-NJDE (baseline `t=0` `seg_coarse[0]` cavity only, zero future-scan leak): `val_u_mse=1.18729` vs persistence `1.42223` (`-16.5%`, `val_vol_mae=177.99`); held-out `split=2` (`N=13`) **`stage4_test_traj_u_mse=1.24480` vs `persist=1.52152` (`-18.2%`)**.
    - Stage 5 Digital Twin: `13/13` patients (`LUM_050`: `median_ttp_days=120.0`, CI95 `[99.2, 140.8]`, `ShortCourse_RT_25Gy` top utility `114.70`), `mean_concordance=1.0`, `darcy_warped_3d_decoded=true`, EU AI Act Art. 10–15 `Compliant` / `Active`.
