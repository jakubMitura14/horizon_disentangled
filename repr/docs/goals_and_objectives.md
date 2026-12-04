# Project Goals & Design Philosophy

**Horizon Disentangled** aims to build a clinically trustworthy, physics-grounded **Oncology Digital Twin** for longitudinal brain (**Glioblastoma / LUMIERE**) and breast cancer (**I-SPY2**) imaging. Rather than predicting a single black-box survival score from one scan, our goal is to answer counterfactual clinical questions:

> *"Given this patient's baseline 3D MRI and clinical profile, how will their tumor evolve over time, and which treatment regimen offers the best expected progression-free benefit with the lowest epistemic uncertainty?"*

---

## 1. What We Want to Achieve

1. **Clinically Grounded Baseline Understanding (Stage 1)**
   - Extract rich prognostic signal from native 3D multi-sequence MRI + clinical metadata without leaking future outcomes or relying on synthetic labels.
   - Respect the true mathematical structure of clinical endpoints: ordered response grades (DIOR), right-censored survival (Logistic Hazard + SurvRNC), pathological complete response (pCR), and cross-modal image-clinical alignment (Merlin).

2. **Causal Separation of Tumor vs. Anatomy vs. Scanner Confounders (Phase B / Stage 2)**
   - Ensure longitudinal disease forecasts reflect **real tumor biology**, not MRI scanner vendor differences, field strength (`1.5T` vs `3T`), or normal individual organ shape.
   - Compress scans into a clean, interpretable, disentangled latent space (`Z_A, U_D, z_D^glob, Z_P, Z_S`) while maintaining high-resolution 3D MRI reconstruction and accurate tumor segmentation.

3. **Automated Filtering of Noisy & Atypical Visits Before Modeling Progression (Stage 3)**
   - Clinical cohorts inevitably contain pseudo-progression (~3–4 weeks post-RT), post-surgical cavities mistaken for active tumor, and corrupted/unannotated scans.
   - Detect and down-weight out-of-distribution visits automatically so spurious artifacts never corrupt downstream disease trajectory slopes.

4. **Physics-Informed Longitudinal & Counterfactual Simulation (Phase C / Stage 4 & Stage 5)**
   - Replace unconstrained black-box frame interpolation with **continuous-discrete biophysical differential equations** coupled to a Systemic Neural Jump ODE:
     - **GBM**: Anisotropic Fisher-KPP diffusion-proliferation + screened Darcy mass-effect advection + Linear-Quadratic radiotherapy cell-kill + surgical resection shocks.
     - **Breast**: Fast-slow separation between months-long neoadjuvant chemotherapy cellularity/vascular remodeling and minutes-scale Extended Tofts pharmacokinetic contrast washout (`PE_early, PE_late, SER`).
   - Simulate `M = 16` posterior Monte Carlo trajectories per guideline-eligible treatment arm, warp baseline anatomy smoothly along physical Darcy pressure fields, generate structured clinical JSON reports (`RANO 2.0`, `BI-RADS`), and log full provenance under **EU AI Act (Articles 9–15)** governance.

5. **Native-Resolution 3D Scalability on JUPITER Supercomputer**
   - Train and profile full uncropped 3D volumes (`256×256×192`, billion-parameter 3D Vision Transformers, 756M-param Causal VAEs) across multi-GPU / multi-node Slingshot-11 clusters (`4–16` GH200 GPUs) with `100%` async HDF5 I/O-to-compute overlap and minimal memory bottlenecks.

---

## 2. Why the System Is Designed This Way

| Design Choice | Problem It Solves | How Horizon Disentangled Solves It |
|---|---|---|
| **Staged Pipeline (`Stage 1 → Phase A → B → C → 5`)** | Jointly backpropagating 1B-param 3D backbones, a 756M Causal VAE, and an RK4 PDE solver over 4–8 MRI visits would explode VRAM and waste compute re-running frozen encoders every epoch. | **Phase A** computes frozen `SwinUNETR` / `MedVAE` L1 encodings once to `encoder_features.h5`; **Phase B** trains Level 2 disentanglement cleanly in latent space; **Phase C** solves PDEs on tiny `8 mm` coarse grids (`24×28×20` / `32×32×16`) — a **32,768× state reduction** vs. full-res voxels (`420–512 KiB` per patient). |
| **Two-Scale Asymmetric Disentanglement** | Symmetric independence (`Z_A ⊥ U_D`) fails in oncology because tumors physically deform and displace surrounding healthy brain/breast tissue. | Separates fine anatomy `Z_A` (`D/4`) from coarse spatial disease `U_D` (`D/8`). **Asymmetric penalty**: strictly forces scanner style `Z_S ⊥ (Z_A, Z_D, Z_P)` and suppresses spurious `Z_D ↔ Z_P`, while allowing physical tumor-anatomy coupling during decoding and Darcy warping. |
| **Biophysical PDE + Neural Closure (Universal Differential Equation)** | Pure Neural ODEs lack mass conservation, struggle on sparse irregular visits (`3–6` scans over months), and cannot generalize cleanly to unseen RT doses or chemo timings. | Explicit Fisher-KPP / Darcy / Tofts equations handle physics, mass balance, and treatment shocks (`LQ` dose response, `t=0` cavity masking), while small bounded neural closures capture residual unmodeled biology. |
| **Uncertainty-Penalized Counterfactuals & Audits** | Point-estimate regimen recommendations hide high model uncertainty on out-of-distribution or sparse patients. | Ranks interventions via $\mathbb{E}[\text{TTP}] - \lambda_{\text{unc}}\cdot\text{SD}[\text{TTP}]$ over posterior draws, measures Stage 1 MC Dropout + Stage 4 trajectory variance, flags low concordance, and persists EU AI Act Art. 10–15 audit records. |
| **Strict Anti-Leakage Discipline** | Longitudinal datasets often store survival/pCR targets inside clinical tables, future follow-up segmentations, or exclusion bitflags that inflate fake metrics. | Outcome columns are zeroed in `dataset.py`; resection masks use strictly baseline `seg_coarse[0]`; I-SPY2 FTV masks decode `raw_mask[0] == 0`; Stage 1 ordinal loss masks strictly to `rano_ordinal >= 0`. |

---

## 3. Summary of Verified Post-Audit Benchmarks (`split == 2` Held-Out)

All stages were verified end-to-end on real JUPITER GH200 runs (`Jobs 3157659, 3157660, 3160480, 3160666`) plus 1–16 GPU scaling/profiling jobs (`3114093, 3146369, 3146370, 3146371, 3147268, 3147269`):

- **GBM (LUMIERE, `N=64/14/13`)**: Stage 1 `val c_index=0.5974` (test `0.5197`, DIOR `0.5385`); Stage 2 `val_recon_l1=0.0538`, `val_tumor_dice=0.2183`; Stage 3 flagged `30/638` visits; Stage 4 PDE-NJDE reduced held-out `split=2` trajectory MSE by **`-18.2%`** vs. persistence (`1.24480` vs. `1.52152`); `13/13` Stage 5 patients audited.
- **Breast (I-SPY2, `N=271/58/58`)**: Stage 1 test **`pcr_auroc=0.5904`** (`val=0.6355`, `acc=68.97%`); Stage 2 `val_recon_l1=0.0319`, FTV lesion `val_tumor_dice=0.1372`; Stage 3 flagged `59/1,421` visits; Stage 4 PDE-NJDE reduced held-out `split=2` MSE by **`-22.0%`** (`4.55705` vs. `5.84173`); `20/20` Stage 5 patients audited (`mean_concordance=0.989`).
- **Cluster Scaling & I/O**: `95.9%–99.5%` multi-node efficiency up to `16` GH200 GPUs (`422.52 vol/s` Phase A, `63.57 vol/s` Phase B CausalVAE, `275.28 traj/s` Phase C cuFFT PDE), `100.0%` async HDF5 I/O overlap (`0.27 ms` stall), `40.5 GiB → 0.63 GiB` conv3d memory reduction via DW-sep `final_conv`, and 7/7 XNAT checkpoint families validated.

---

## 4. Quick SLURM Run Commands & File Map

```bash
cd /e/home/jusers/mitura1/jupiter/repr
sbatch --export=ALL,HORIZON_DOMAIN=gbm,FORCE_RETRAIN=1 scripts/run_end_to_end_jupiter.sbatch
sbatch --export=ALL,HORIZON_DOMAIN=breast,FORCE_RETRAIN=1 scripts/run_end_to_end_jupiter.sbatch
```

| Path | Role |
|---|---|
| `src/pipeline/data/` | VDS HDF5 longitudinal (`dataset.py`) & visit (`visit_dataset.py`) readers + physics/z-score normalization (`transforms.py`) |
| `src/pipeline/stage1_supervisors/` | `SwinUNETR` / `MedNeXt` / `VISTA3D` + `TabularEncoder` + `CrossAttentionFusion` + FP32 DIOR/Survival/Merlin losses & trainer |
| `src/pipeline/phase_a_encode.py` | Frozen `h_visual`, `MedVAE` L1 latents, half/coarse targets (`encoder_features.h5`) |
| `src/pipeline/stage2_causal_vae/` + `phase_b_latents.py` | Two-Scale Causal VAE, offline `MedVAEBackbone`, `AsymmetricCausalDisentanglement` (TC + vCLUB), Stage 1 risk head |
| `src/pipeline/stage3_ood/` | `NormalityManifoldVAE` + kNN OOD scorer (`stage3_ood.pt`) |
| `src/pipeline/stage4_dynamics/` + `phase_c_dynamics.py` | GBM Darcy/Fisher-KPP/LQ & Breast Fast-Slow Tofts PDEs, cuFFT operators, Systemic NJDE, RK4 solver, `MaskedLeaveOneOutLoss` |
| `src/pipeline/stage5_synthesis_reporting/` | `CounterfactualSimulator`, `AgenticTreatmentHelper`, `AnatomicalSpatialWarper`, `VLMReportGenerator`, `EUAIActAuditLogger` |
| `scripts/` | `train_stage1_real.py`, `evaluate_end_to_end.py`, `run_end_to_end_jupiter.sbatch`, XNAT & multi-node profiling scripts |
