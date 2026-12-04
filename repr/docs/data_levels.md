# Data & Representation Levels

This document traces the exact data, tensor shapes, physical channels, cohort splits, and anti-leakage rules at every level of the pipeline.

---

## 1. Real Clinical Cohorts (`data/hdf5/horizon_master.vds.h5`)

`horizon_master.vds.h5` (22 GB HDF5 Virtual Dataset) unifies real multi-visit oncology imaging and clinical tables:

| Domain | Registry Cohort | Imaging Source | Patients / Visits | Standardized MRI Shape `(C, D, H, W)` | Segmentation Mask Semantics |
|---|---|---|---|---|---|
| **GBM** (`gbm`) | **LUMIERE** (`lumiere`) | `brain_mri` (`CT1, T1, T2, FLAIR`) | `91` imaging patients (`64` train / `14` val / `13` test), `638` visits | `(4, 192, 224, 160)` (`~1 mm` isotropic z-scored inside brain) | `2` channels: DeepBraTumIA (`ch0`, labels `1–3`) & HD-GLIO (`ch1`, labels `1–2`) |
| **Breast** (`breast`) | **I-SPY2** (`ispy2_ispy2`, `ispy2_acrin_6698`) | `ispy2_kinetic` (`SER, PE_early, PE_late`) | `387` patients (`271` train / `58` val / `58` test), `1,421` visits | `(4, 256, 256, 64)` (`[S0_norm, PE_early, PE_late, SER]`) | UCSF FTV DICOM SEG decoded strictly as `raw_mask[0] == 0` when `raw_mask.max() > 0` |

*(Additional tabular/crop shards exist in VDS: `breast_mincrop_s00..s02.h5` (1,081 DCE crop visits) and `gbm_tabular_cohorts.h5` (`burdenko_gbm`, `cfb_gbm`, `mu_glioma_post`).)*

### Strict Patient Splitting & Anti-Leakage Rules
- **No cross-visit leakage**: All splits (`0 = train`, `1 = val`, `2 = held-out test`) are strictly at the **patient** level across all 5 stages.
- **Outcome columns zeroed in inputs (`dataset.py`)**:
  - LUMIERE: `static_clinical[3:5]` (survival duration & death indicator) are zeroed out so Stage 1 / Stage 4 never read ground-truth outcomes as features.
  - I-SPY2: `static_clinical[1]` (`pCR` indicator) is zeroed out before entering any encoder.
- **I-SPY2 DICOM SEG bitmask fix (`dataset.py`)**: UCSF I-SPY2 Analysis Masks use nonzero bitflags (`32` = outside VOI, `1/16` = kinetic exclusions). Only voxels with `raw_mask[0] == 0` (when `raw_mask.max() > 0`) are real Functional Tumor Volume (FTV), decoded **before** `standardize_spatial_shape()` cropping/zero-padding. Missing SEG (`max == 0`) yields `has_seg = False`.
- **No future scan leakage in PDE events (`phase_c_dynamics.py`, `evaluate_end_to_end.py`)**: Surgical resection masks use only baseline `t = 0` `seg_coarse[0]`.
- **Non-trivial GBM DIOR target (`real_dataset.py`)**: Targets the **first post-baseline evaluable RANO visit** (`{SD: 44, PD: 32, PR: 1, CR: 2, ungraded: 12}`) instead of lifetime `max()`, avoiding `91%` end-stage PD collapse.

---

## 2. Data Representation Across Levels

```text
  Level 0 (VDS Raw Standardized 3D MRI + Clinical)
     │   GBM: (4, 192, 224, 160)   |  Breast: (4, 256, 256, 64)
     ▼
  Level 1 (Phase A: encoder_features.h5)
     │   Per-ch MedVAE L1 latents: (16, D/4, H/4, W/4) + h_visual: (768,)
     │   Targets: image_half (4, D/2..), seg_half (2, D/2..), seg_coarse (2, D/8..), phi_tissue
     ▼
  Level 2 (Phase B + Stage 3: latent_decomposition.h5)
     │   z_a: (4, D/4..), u_d: (8, D/8..), z_d_glob: (64,), z_p: (32,), z_s: (32,)
     │   v_sys_init: (160,), sigma2: (128,), q_stage1: (5,), ood_score, ood_flag
     ▼
  Level 3 (Phase C: Continuous-Discrete PDE Grid Omega_L)
     │   GBM Omega_L: (24, 28, 20) [~8 mm]  |  Breast Omega_L: (32, 32, 16)
     │   Paired with longitudinal time t_days, interventions (RT/chemo), baseline seg_coarse[0]
     ▼
  Level 4 (Stage 5: Clinical Reports & Counterfactuals)
         counterfactual_results.h5 + RANO_2.0 / BI-RADS JSON reports + EU AI Act SQLite audit DB
```

### Level-by-Level Specification

| Level | Stored Where | Exact Tensors / Fields | Physical Meaning & Usage |
|---|---|---|---|
| **Level 0 (Inputs)** | `horizon_master.vds.h5` (`MultimodalOncologyDataset`) | `image (4, D, H, W)`<br>`mask (2, D, H, W)` (or `None`)<br>`clinical (16,)`<br>`interventions`, `t_days`, `os_weeks`, `event`, `pcr`, `rano_ordinal`, `is_postop_jump` | Normalized full-res baseline & follow-up MRIs + sanitized clinical metadata. Used directly by **Stage 1** (baseline visit) and **Phase A** (all visits). |
| **Level 1 (Frozen L1 Cache)** | `encoder_features.h5` (`phase_a_encode.py`) | `h_visual (768,)`<br>`z_vae_per_channel (16, D/4, H/4, W/4)`<br>`image_half (4, D/2, H/2, W/2)`<br>`seg_half (2, D/2, H/2, W/2)`<br>`seg_coarse (2, D/8, H/8, W/8)`<br>`phi_tissue (1, D/8, H/8, W/8)`<br>Attrs: `tumor_vol_vox`, `has_seg`, `t_days`, `is_postop_jump` | `z_vae_per_channel` compresses each of the 4 MRI sequences cleanly by `4×` via frozen `MedVAE`. `phi_tissue` marks valid non-background tissue support on the coarse PDE grid; `tumor_vol_vox` counts single-compartment union tumor voxels `(m.amax(dim=1) > 0.5)`. |
| **Level 2 (Causal Latents)** | `latent_decomposition.h5` (`phase_b_latents.py`) | `z_a (4, D/4, H/4, W/4)`<br>`u_d (8, D/8, H/8, W/8)`<br>`z_d_glob (64,)`, `z_p (32,)`, `z_s (32,)`<br>`v_sys_init (160,)` = `[mu_d(64), mu_p(32), clinical(16), 0(48)]`<br>`sigma2 (128,)` = `exp([logvar_d, logvar_p, logvar_s])`<br>`q_stage1 (5,)`, `ood_score`, `ood_flag` | Clean, scanner-invariant biological decomposition per visit. Used by **Stage 3** OOD calibration (`165-D` `[mu_d, mu_p, logvar_d, q_stage1]`) and **Phase C** trajectory modeling. |
| **Level 3 (Biophysical PDE Grid $\Omega_L$)** | Runtime inside `ContinuousDiscreteJumpSolver` (`stage4_dynamics/`) | **GBM `u_d (8, 24, 28, 20)`**:<br>`ch0` viable tumor $u_v$, `ch1` necrotic $u_d$, `ch2` edema $u_e$, `ch3` pressure $p$, `ch4–7` residual morphological dynamics<br>**Breast `u_d (8, 32, 32, 16)`**:<br>`ch0` cellularity $u_c$, `ch1` vascular $K_{\text{trans}}$, `ch2` $v_e$, `ch3` $v_p$, `ch4–7` residual dynamics | Channels `0:2` are physically anchored to `seg_coarse` in Phase B and evolved continuously by biophysical PDEs (`gbm_biophysical.py`, `breast_fast_slow.py`) coupled with `160-D` `SystemicNeuralJumpODE`. |
| **Level 4 (Digital Twin Outputs)** | `evaluation/` & `counterfactual_results.h5` | `RANO_2.0_JSON_v1` / `ISPY2_BIRADS_JSON_v1` reports<br>`end_to_end_eval_{domain}.json`<br>`eu_ai_act_audit/audit_trail.jsonl` & `.db` | Held-out `split == 2` trajectory error vs persistence, `M=16` counterfactual regimen rankings + Darcy-warped 3D decoded volumes, MC Dropout pCR SD, and compliance records. |
