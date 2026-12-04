# Phases & Architecture

Instead of training one giant end-to-end 3D model all at once (which would exceed GPU memory and repeatedly re-encode frozen foundation backbones), Horizon Disentangled executes in modular stages with clean HDF5 handoffs on disk.

---

## Overview of Execution Order

1. **Stage 1 — Baseline Prognostic Supervisor** (`scripts/training/train_stage1_real.py`)
2. **Phase A — Frozen Feature & Target Extraction** (`src/pipeline/phase_a_encode.py`)
3. **Phase B + Stage 3 — Causal Disentanglement & OOD Filter** (`src/pipeline/phase_b_latents.py`)
4. **Phase C (Stage 4) — Longitudinal PDE-NJDE Dynamics** (`src/pipeline/phase_c_dynamics.py`)
5. **Stage 5 — Counterfactual Ranking & Clinical Reporting** (`scripts/evaluation/evaluate_end_to_end.py`)

---

## Stage 1: Multimodal Prognostic Supervisor

**Goal**: Predict baseline clinical prognosis directly from the baseline 3D MRI scan and 16-D sanitized tabular features before any longitudinal modeling.

- **Inputs**: Baseline `(4, D, H, W)` 3D MRI + `16-D` clinical vector (`static_clinical`, outcomes stripped).
- **Model (`MultimodalSupervisorTrunk`)**:
  - **Visual encoder**: `SwinUNETREncoder` (`BrainSegFounder` pretrained on BraTS for GBM, or `SuPreM` / `VoComni` / `VISTA3D`) or `MedNeXtEncoder` (for Breast DCE-MRI), outputting a `768-D` visual embedding.
  - **Tabular encoder**: 3-layer MLP (`TabularEncoder`) mapping `16-D` metadata → `256-D`.
  - **Fusion**: 2-layer `CrossAttentionFusion` combining visual and clinical embeddings into a `768-D` multimodal representation `h`.
  - **Heads**: 5-class ordinal DIOR/RANO head (`dior_cat`, `dior_cum`), 20-interval discrete survival hazard head (`hazard_head`), and binary pCR head (`binary_head`).
- **Output**: Trained checkpoint `stage1_{domain}_supervisor.pt` + held-out C-index, pCR AUROC/Brier, and RANO accuracy.

---

## Phase A: Frozen Feature & Target Extraction

**Goal**: Encode every patient visit once through frozen foundation backbones and compute exact downsampled ground-truth targets so Phase B trains rapidly without recomputing Level-1 3D encodings.

- **Inputs**: All visits per patient in `horizon_master.vds.h5`.
- **Frozen Encoders**:
  - Pretrained `SwinUNETREncoder` (`brainsegfounder_brats` or `suprem`) → `h_visual` (`768-D`).
  - Frozen per-channel 3D compressor `MedVAEBackbone` (`medvae_4_1_3d`, 4× spatial downsample) → `z_vae_per_channel` of shape `(16, D/4, H/4, W/4)` (`4` MRI channels × `4` latent channels).
- **Ground-Truth Targets Saved**: Half-res image `image_half`, half-res tumor mask `seg_half`, coarse PDE-grid tumor mask `seg_coarse`, coarse tissue support `phi_tissue`, `tumor_vol_vox`, visit timing `t_days`, and `interventions`.
- **Output**: `encoder_features.h5`.

---

## Phase B + Stage 3: Causal VAE & OOD Calibration

**Goal**: Disentangle each MRI visit into causally meaningful components separating disease progression from normal anatomy and scanner artifacts, then learn a normality boundary to filter corrupted/anomalous scans.

- **Phase B Model (`TwoScaleHierarchicalCausalVAE`)**:
  - **Level 2 Encoder** takes cached `z_vae_per_channel` (`cached=True`, frozen Level 1 encoder skipped) and splits it into:
    1. **`z_a`** `(4, D/4, H/4, W/4)`: static spatial anatomy.
    2. **`u_d`** `(8, D/8, H/8, W/8)`: coarse spatial disease state on grid $\Omega_L$ (channels `0:2` are anchored directly to viable/necrotic or cellularity/vascular tumor masks).
    3. **`z_d_glob`** `(64-D)`: global disease latent (mean/logvar).
    4. **`z_p`** `(32-D)`: global patient baseline physiology (mean/logvar).
    5. **`z_s`** `(32-D)`: scanner/acquisition style (mean/logvar).
  - **Decoder**: Upsamples `u_d`, fuses with `z_a`, injects `z_s` via adaptive normalization (`AdaGroupNorm3d`), reconstructs the 3D MRI via gradient-checkpointed stages + depthwise-separable `final_conv` (reduces `conv3d` workspace from `40.5 GiB` to `~0.63 GiB`), and predicts 3D tumor segmentation (`mask_pred`).
- **Stage 1 Risk Vector (`q_stage1`)**: Evaluates the real trained Stage 1 `TabularEncoder -> CrossAttentionFusion -> dior_cat` weights on `(h_visual, clinical)` for every visit.
- **Stage 3 OOD Filter (`Stage3OODFilter`)**: Trained strictly on `split == 0` 165-D vectors `[mu_d, mu_p, logvar_d, q_stage1]` using a `NormalityManifoldVAE` (`32-D` bottleneck) + k-nearest neighbors (`k=15`). Visits above the 95th training percentile get `ood_flag = 1`.
- **Outputs**: `phase_b_vae.pt`, `stage3_ood.pt`, and `latent_decomposition.h5`.

---

## Phase C (Stage 4): Coupled Biophysical PDE-NJDE

**Goal**: Predict how tumor spatial state `u_d(t)` and patient systemic state `v_sys(t)` evolve continuously across irregular follow-up visit intervals and discrete clinical interventions.

- **Two Coupled Dynamics Components (`ContinuousDiscreteJumpSolver`)**:
  1. **Continuous Drift (`step_rk4`, 4th-order Runge-Kutta with CFL sub-stepping)**:
     - **GBM (`GlioblastomaBiophysicalPDE` on `24×28×20`)**: Fisher-KPP anisotropic diffusion + proliferation, screened Darcy pressure advection (`solve_screened_darcy_pressure`), necrosis/edema dynamics, and a bounded CNN residual closure.
     - **Breast (`BreastFastSlowBiophysicalPDE` on `32×32×16`)**: Slow tumor cellularity diffusion/proliferation, vascular remodeling (`K_trans, v_e, v_p`), fast Extended Tofts PK contrast observation operator, and residual CNN closure.
     - **Systemic State (`SystemicNeuralJumpODE`)**: ResMLP evolving the `160-D` canonical vector `v_sys = [mu_d(64), mu_p(32), clinical(16), 0-pad(48)]` coupled to spatially pooled `u_d`.
  2. **Discrete Treatment Jumps (`build_real_event_schedule`)**:
     - **Surgical resection (GBM)**: Zeroes tumor occupancy inside the baseline (`t=0`) `seg_coarse[0]` region at postop timestamps — **never accesses future scans `seg_coarse[k]`**.
     - **Radiotherapy (GBM)**: Weekly Linear-Quadratic (LQ) cell-kill + `g_rt` residual shock from recorded RT `dose_gy`, `fractions`, and TMZ `drug_flags`.
     - **Neoadjuvant chemotherapy (Breast)**: Biweekly drug vector embedding applied via `g_nact` shock while preserving Phase B latent scales on channels `2..7`.
- **Output**: `phase_c_njde.pt` + validation trajectory MSE vs. naive persistence baseline.

---

## Stage 5: Counterfactual Ranking & Audited Reporting

**Goal**: Turn the trained models into an interpretable clinical Digital Twin evaluated strictly on held-out `split == 2` test patients.

- **Counterfactual Simulator (`CounterfactualSimulator`, `AgenticTreatmentHelper`)**:
  - Compares guideline-eligible regimens (`Standard_RT_60Gy_TMZ`, `Hypofractionated_RT_40Gy_TMZ`, `ShortCourse_RT_25Gy` for GBM; `Paclitaxel_{Ganetespib,MK2206,Control}_AC` for Breast).
  - Runs `M = 16` Monte Carlo trajectory draws perturbed by Phase B posterior uncertainty (`sigma2`), ranking regimens by:
    $$\text{Utility}(I) = \mathbb{E}[\text{TTP}(I)] - \lambda_{\text{unc}} \cdot \text{SD}[\text{TTP}(I)] \quad (\lambda_{\text{unc}} = 0.5)$$
  - Estimates smooth 3D anatomical displacement fields from Darcy pressure gradients (`_estimate_darcy_displacement`), warps baseline anatomy `z_a_0`, and decodes predicted 3D volumes via the Phase B VAE.
- **Clinical Reports & EU AI Act Audit (`VLMReportGenerator`, `EUAIActAuditLogger`)**:
  - Emits per-patient `RANO_2.0_JSON_v1` (GBM) or `ISPY2_BIRADS_JSON_v1` (Breast) JSON reports.
  - Quantifies epistemic uncertainty via `M = 8` genuine MC Dropout forward passes through Stage 1 (Breast `pcr_prob`) and `M = 8` Stage 4 relative volumetric MC ratios (GBM RANO).
  - Logs dataset provenance, model hashes, OOD scores, epistemic variance, concordance, and human oversight flags to SQLite + JSONL (EU AI Act Articles 10–15).
