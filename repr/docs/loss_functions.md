# Loss Functions & Training Objectives

Every loss in Horizon Disentangled serves a concrete clinical or causal purpose and strictly masks out missing or anomalous labels so no synthetic fallback targets are ever generated.

---

## 1. Stage 1 — Prognostic Supervision (`stage1_supervisors/losses.py`, `trainer.py`)

All Stage 1 losses run in explicit **FP32** outside the `bfloat16` backbone autocast to eliminate `log(1 - p)` underflow and pairwise distance gradient spikes.

$$
\mathcal{L}_{\text{Stage1}} = \mathcal{L}_{\text{DIOR}} + \mathcal{L}_{\text{SurvLH}} + 0.5\,\mathcal{L}_{\text{SurvRNC}} + 0.5\,\mathcal{L}_{\text{pCR}} + \mathcal{L}_{\text{Merlin}}
$$

| Loss Term | Goal ("Why it exists") | Formulation & Masking |
|---|---|---|
| **DIOR (`DifferentialOrdinalLoss`)** | Learn calibrated, rank-ordered RANO severity (`CR < PR < SD < PD`) and smooth embedding distances proportional to clinical grade difference. | $\mathcal{L}_{\text{CE}} + 1.0\,\mathcal{L}_{\text{cumBCE}} + 0.5\,\mathcal{L}_{\text{adj}} + 0.1\,\mathcal{L}_{\text{diff}}$. Enforces non-increasing cumulative rank probabilities and smooth pairwise L2 embedding spacing ($\epsilon = 10^{-8}$ inside $\sqrt{\cdot}$). **Masked strictly to `rano_ordinal >= 0`** (`0.0` on Breast and ungraded LUMIERE visits). |
| **Logistic Hazard (`LogisticHazardLoss`)** | Predict time-to-event risk over 20 discrete 10-week intervals while handling right-censored survival data properly. | Exact discrete survival negative log-likelihood summing $\log(1 - h_m)$ prior to event/censoring plus $\log h_k$ for uncensored events (`events == 1`). **Masked to `os_weeks > 0`**. |
| **SurvRNC (`SurvRNCLoss`)** | Structure the `768-D` fused patient embedding space continuously by survival time so similar-prognosis patients cluster together. | Censoring-aware Rank-N-Contrastive InfoNCE ($\tau = 0.2$) over admissible patient pairs ($\Delta T_{ij}$). **Masked to `os_weeks > 0`**. |
| **Binary Outcome BCE** | Predict pathological complete response (`pCR ∈ {0, 1}`) for neoadjuvant breast cancer. | `binary_cross_entropy_with_logits(binary_logit, pcr)`. **Masked strictly to `pcr >= 0`**. |
| **Merlin Multi-Task (`MerlinMultiTaskLoss`)** | Align visual MRI representations with clinical tabular phenotypes (structure-to-image grounding). | Symmetric `MerlinInfoNCE` between fused embedding & `ClinicalTextEncoder` + binary phenotype prediction BCE (`Clinical > 0` indicators). |

---

## 2. Phase B (Stage 2) — Causal VAE & Disentanglement (`phase_b_latents.py`, `disentanglement.py`)

Trained on `split == 0` visits via minimax optimization between the **VAE generator** (`optimizer_vae`) and **adversarial disentanglement networks** (`optimizer_aux` on detached latents).

$$
\mathcal{L}_{\text{VAE}} = \lambda_{\text{anat}}\,\mathcal{L}_{\text{recon}} + \lambda_{\text{dis}}\left(\mathcal{L}_{\text{seg}} + 0.5\,\mathcal{L}_{u_d}\right) + \lambda_{\text{KL}}\,\mathcal{L}_{\text{KL}} + 0.25\,\mathcal{L}_{\text{disentangle}}
$$
*(Default config weights: $\lambda_{\text{anat}} = 2.0$, $\lambda_{\text{dis}} = 2.0$, $\lambda_{\text{KL}} = 10^{-3}$, $\beta_{\text{TC}} = 1.5$, $\gamma_{\text{CLUB}} = 1.0$, $\alpha_{dp} = 0.5$.)*

| Loss Term | Goal ("Why it exists") | Formulation & Safeguards |
|---|---|---|
| **Reconstruction (`L_recon`)** | Ensure the decomposed latents `(z_a, u_d, z_s)` preserve complete 3D anatomy and sequence contrast without dropping fine detail. | `L1(recon, image_half) + 0.5 * MSE(recon, image_half)` at half resolution `(D/2, H/2, W/2)`. |
| **Tumor Segmentation (`L_seg`)** | Ground the disease representation directly on real radiologist tumor boundaries (not spurious background). | `0.5 * pos_weighted_BCE(mask_pred, seg_half) + SoftDice(mask_pred, seg_half)` (`pos_weight` capped to `[1, 20]` for tiny FTV breast lesions). **Masked strictly to `has_seg > 0`**. |
| **Coarse Spatial Anchor (`L_ud`)** | Force the first two channels of coarse PDE state `u_d` (`0:2`) to represent real spatial tumor occupancy before Phase C ODE integration. | `SmoothL1(ReLU(u_d[:, 0:2]), seg_coarse)` on $\Omega_L$, masked to `has_seg > 0`. |
| **Gaussian KL (`L_KL`)** | Regularize global latent posteriors (`z_d_glob, z_p, z_s`) toward standard normal priors so Stage 5 Monte Carlo sampling stays calibrated. | Analytical Gaussian KL summed over `mu/logvar` of `z_d_glob` (64-D), `z_p` (32-D), `z_s` (32-D). |
| **FactorVAE Total Correlation (`TC`)** | Strip scanner/protocol style `z_s` out of biological factors `[z_d_glob, z_p]` so predictions stay invariant across scanners/cohorts. | Binary discriminator trained to distinguish joint `(z_bio, z_s)` vs. shuffled marginals `(z_bio, perm(z_s))`; VAE minimizes non-negative `clamp(logit_joint - logit_perm, min=0)`. |
| **vCLUB Mutual Information (`I(X; Y)`)** | Enforce directional causal independence: keep style `z_s` independent of both disease `z_d_glob` and anatomy `z_a`, and prevent disease `z_d_glob` from encoding static patient baseline `z_p`. | Contrastive log-ratio upper bounds for `I(z_d_glob; z_s)`, `I(mean(z_a); z_s)`, and `0.5 * I(z_d_glob; z_p)`. Clamped `>= 0` so negative Monte Carlo samples cannot cause adversarial divergence. |

---

## 3. Stage 3 — Out-of-Distribution Manifold (`stage3_ood/filter.py`, `scoring.py`)

| Loss / Criterion | Goal ("Why it exists") | Details |
|---|---|---|
| **Normality Manifold VAE** | Learn the compact geometric manifold of clean in-distribution clinical visits `(split == 0)` so corrupted/atypical visits can be flagged before PDE training. | Trains `NormalityManifoldVAE` (`165-D -> 32-D -> 165-D`) with `recon_loss + 0.1 * kl_loss` on clean training vectors `[mu_d, mu_p, logvar_d, q_stage1]`. Combined normalized reconstruction error + `k=15` kNN distance sets the 95th-percentile threshold (`ood_flag ∈ {0, 1}`). |

---

## 4. Phase C (Stage 4) — Longitudinal Biophysical Dynamics (`masked_loss.py`)

$$
\mathcal{L}_{\text{Stage4}} = \mathcal{L}_{u} + \mathcal{L}_{v} + 0.2\,\mathcal{L}_{\text{phys}}
$$

| Loss Term | Goal ("Why it exists") | Details |
|---|---|---|
| **Masked Spatial MSE (`loss_u`)** | Teach the PDE-NJDE solver to accurately forecast the future 8-channel tumor field `u_d(t_k)` from baseline `t_0` + clinical interventions. | Squared error `(u_pred - u_gt)^2` weighted by tissue support mask `phi_tissue.clamp(min=0.1)` and `(1 - ood_flag)`, normalized over valid active elements. |
| **Masked Systemic MSE (`loss_v`)** | Keep the `160-D` systemic Neural Jump ODE aligned with observed longitudinal patient/disease states `v_sys(t_k)`. | Squared error `(v_pred - v_gt)^2` weighted by `(1 - ood_flag)`. |
| **Biophysical Tumor Regularizer (`loss_phys`)** | Keep evolved PDE channels `u_pred[:, 0:2]` physically consistent with observed future coarse tumor volume distributions during training. | `SmoothL1(clamp(u_pred[:, 0:2], 0, 2), seg_coarse_k)`. Note: `seg_coarse_k` is **only** a training target here; `build_real_event_schedule()` **never** uses `seg_coarse[k]` (`k >= 1`) as an input! |
