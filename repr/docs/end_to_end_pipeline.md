# Production End-to-End Pipeline Modules (`phase_a` / `phase_b` / `phase_c` / `stage1` / `stage3` / `stage5`)

Zero-mock production training and held-out clinical evaluation across JUPITER 4x GH200 nodes reading directly from `data/hdf5/horizon_master.vds.h5` and `models/`.

## 1. Stage 1 Supervised Prognosis (`scripts/training/train_stage1_real.py`, `src/pipeline/stage1_supervisors/real_dataset.py`, `trainer.py`)
- **`Stage1ImagingVisitDataset`**: Filters `MultimodalOncologyDataset` for readable 3D imaging patients (`lumiere` GBM, `ispy2_ispy2` + `ispy2_acrin_6698` Breast) and returns standardized `(4, D, H, W)` baseline MRI, sanitized `clinical` vector, `os_weeks`, `event`, `pcr`, and first post-baseline evaluable `rano_ordinal` (avoiding lifetime `max()` collapse to PD).
- **`Stage1Trainer.train_step()`**: Computes real `DifferentialOrdinalLoss` strictly masked to valid `rano_ordinal >= 0` entries (never synthesizing pseudo-ordinal targets for Breast or ungraded visits), valid-duration `LogisticHazardLoss` + `SurvRNCLoss`, masked binary `pcr` BCE loss, and Merlin contrastive loss (`ClinicalTextEncoder` + `MerlinMultiTaskLoss`).
- **`run_stage1_training()` & `evaluate_stage1()`**: Trains strictly on `split == 0`, validates on `split == 1`, and reports held-out `split == 2` Harrell's C-index, DIOR/RANO accuracy, and pCR AUROC/Brier score.

## 2. Phase A Feature & Target Extraction (`src/pipeline/phase_a_encode.py`)
- **`encode_all_patients()`**: Runs frozen 4-channel `SwinUNETREncoder` (e.g., `brainsegfounder_brats` / `suprem`) and `MedVAEBackbone` (`medvae_4_1_3d`) in `bfloat16` across DDP ranks, saving `h_visual`, `z_vae_per_channel`, downsampled `image_half`, multi-compartment `seg_half` and `seg_coarse`, non-zero coarse tissue support `phi_tissue`, `rano_ordinal`, `is_postop_jump`, `tumor_vol_vox`, `interventions`, `split`, and survival/pCR outcomes.

## 3. Phase B Causal Disentanglement & Stage 3 OOD (`src/pipeline/phase_b_latents.py`, `src/pipeline/stage3_ood/filter.py`)
- **`train_phase_b()`**: Trains `TwoScaleHierarchicalCausalVAE` (`anatomy_channels=4`, `l2_channels=256`, frozen unused `vae_backbone`) strictly on `split == 0` with real MRI reconstruction (L1 + MSE), masked multi-compartment tumor segmentation (BCE + Soft Dice against `seg_half`), coarse `u_d` tumor-channel alignment against `seg_coarse`, and adversarial minimax `AsymmetricCausalDisentanglement` (FactorVAE TC + vCLUB). Evaluates held-out `val_recon_l1` and `val_tumor_dice` on `split > 0`.
- **`Stage3OODFilter`**: Calibrated strictly on `split == 0` `[mu_d, mu_p, logvar_d, q_stage1]` latents, then exports `latent_decomposition.h5` with per-visit `ood_score`, `ood_flag`, posterior variance `sigma2`, and `stage3_ood.pt` checkpoint.

## 4. Phase C Coupled Biophysical PDE-NJDE (`src/pipeline/phase_c_dynamics.py`)
- **`build_real_event_schedule()`**: Translates patient `interventions` records (RT dose/fractions, chemo drug flags) and clinical `is_postop_jump` resection timing using strictly baseline (`t=0`) `seg_coarse[0]` extent into continuous-time jump shocks (zero future-scan leakage).
- **`train_phase_c()` & `evaluate_phase_c()`**: Trains `ContinuousDiscreteJumpSolver` on `split == 0` multi-visit trajectories using real tissue phase-field `phi_tissue` and OOD-weighted `MaskedLeaveOneOutLoss` + coarse tumor supervision, benchmarking held-out `split > 0` trajectory MSE against a naive persistence baseline.

## 5. Stage 5 Held-Out Digital-Twin Evaluation (`scripts/evaluation/evaluate_end_to_end.py`, `src/pipeline/stage5_synthesis_reporting/`)
- **`CounterfactualSimulator` (`counterfactual.py`)**: Estimates smooth 3D anatomical displacement fields from `solve_screened_darcy_pressure()` velocity (`_estimate_darcy_displacement`), warps `z_a_0` via `AnatomicalSpatialWarper`, and decodes start/horizon counterfactual 3D MRIs.
- **`AgenticTreatmentHelper.rank_interventions()` (`treatment_helper.py`)**: Simulates all `M` MC posterior draws in one batched trajectory call per guideline regimen and ranks by `E[TTP] - lambda_unc * SD[TTP]`.
- **`evaluate_end_to_end.py`**: Strictly requires trained Stage 1–4 checkpoints (fails loudly if absent), evaluates held-out `split == 2` test patients using MC Dropout Stage 1 draws for Breast pCR uncertainty and real Stage 4 volumetric MC draws for GBM RANO draws, generates per-patient `RANO_2.0_JSON_v1` / `ISPY2_BIRADS_JSON_v1` clinical reports (`VLMReportGenerator`), and writes EU AI Act audit logs (`EUAIActAuditLogger`).
