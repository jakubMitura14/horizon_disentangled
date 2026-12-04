# Loss Functions — Mathematical Design & Why Each Exists

Horizon Disentangled never trains on synthetic placeholder targets or unmasked missing labels. Below is **why each loss is designed the way it is** and how it operates mathematically inside the pipeline.

---

## 1. Stage 1 — Prognostic Supervision (`stage1_supervisors/losses.py`, `trainer.py`)

Stage 1 aligns 3D MRI + clinical metadata into one shared `768-D` patient representation $h$ while supervising multiple complementary clinical endpoints simultaneously. All losses run in explicit **FP32** outside `bfloat16` autocast so clamping near $0$ or $1$ never underflows $\log(1 - p)$ to `NaN`.

$$
\mathcal{L}_{\text{Stage1}} = \mathcal{L}_{\text{DIOR}} + \mathcal{L}_{\text{LH}} + 0.5\,\mathcal{L}_{\text{SurvRNC}} + 0.5\,\mathcal{L}_{\text{pCR}} + \mathcal{L}_{\text{Merlin}}
$$

### 1.1 Differential Ordinal Learning (`DifferentialOrdinalLoss` / DIOR)
- **Why standard Cross-Entropy isn't enough**: Clinical response grades (`CR < PR < MR < SD < PD`) are **ordered**, not independent categories. Confusing `CR` with `PD` is far worse clinically than confusing `PR` with `SD`, yet standard Cross-Entropy treats every wrong class equally.
- **How it is designed** (4 terms):
  1. Categorical Cross-Entropy $\mathcal{L}_{\text{CE}}$ for sharp discrete classification.
  2. Cumulative binary ordinal BCE over threshold heads $\hat{p}_k = \sigma(\mathbf{w}_k^\top h + b_k)$ predicting $P(c > k-1)$, weighted by `lambda_ord = 1.0`.
  3. **Adjacent monotonicity hinge** (`lambda_adj = 0.5`): $\sum_k \max(0, \hat{p}_{k+1} - \hat{p}_k + \delta)$ with margin $\delta = 0.05$, preventing logically impossible non-monotonic threshold predictions ($\hat{p}_{k+1} > \hat{p}_k$).
  4. **Pairwise metric alignment** (`lambda_diff = 0.1`): $(\|h_i - h_j\|_2 - \alpha |c_i - c_j|)^2$ ($\alpha = 0.5$, smoothed with $+10^{-8}$ inside $\sqrt{\cdot}$ so identical embeddings never produce infinite gradients), shaping the `768-D` embedding geometry so distance reflects clinical grade separation.
- **Masking**: Applied strictly to visits with real evaluable `rano_ordinal >= 0` (`0.0` on Breast I-SPY2 and ungraded LUMIERE visits).

### 1.2 Logistic Hazard + SurvRNC (`LogisticHazardLoss`, `SurvRNCLoss`)
- **Why combine both**: Medical survival data is **right-censored** (many patients leave the study alive).
  - **Logistic Hazard (`L_LH`)** discretizes follow-up into $M=20$ intervals (10 weeks each) and computes exact censored survival likelihood: uncensored patients must survive before interval $\kappa(i)$ and fail at $\kappa(i)$ ($\sum_{m<\kappa}\log(1-h_m) + \log h_\kappa$), while censored patients simply survive through $\kappa(i)$ ($\sum_{m\le\kappa}\log(1-h_m)$).
  - **SurvRNC (`lambda_survrnc = 0.5`, $\tau=0.2$)** acts directly on the continuous embedding geometry via censoring-admissible InfoNCE pairs, pulling patients with similar survival times closer than patients with distant outcomes (improving rank concordance).
- **Masking**: Computed strictly where `os_weeks > 0` (`valid_surv`).

### 1.3 Binary Outcome BCE & Merlin Contrastive Alignment
- **Binary pCR BCE (`0.5 * loss_bin`)**: Standard `BCEWithLogitsLoss` predicting pathological complete response (`pCR ∈ {0, 1}`), masked strictly to `pcr >= 0` (active in Breast I-SPY2).
- **Merlin Multi-Task Loss (`ClinicalTextEncoder + MerlinMultiTaskLoss`)**: Symmetric InfoNCE aligns visual embeddings with structured clinical text tokens + multi-label clinical phenotype BCE (`clinical > 0`), tying imaging features to clinical vocabulary.

---

## 2. Phase B (Stage 2) — Asymmetric Causal Disentanglement (`phase_b_latents.py`, `disentanglement.py`)

Training runs as a two-player **minimax loop**: the VAE (`optimizer_vae`) minimizes reconstruction + segmentation + causal leakage, while auxiliary discriminators (`optimizer_aux`) try to detect residual correlations on detached latents.

$$
\mathcal{L}_{\text{VAE}} = 2.0\,\mathcal{L}_{\text{recon}} + 2.0\left(\mathcal{L}_{\text{seg}} + 0.5\,\mathcal{L}_{u_d}\right) + 10^{-3}\,\mathcal{L}_{\text{KL}} + 0.25\,\mathcal{L}_{\text{disentangle}}
$$

### 2.1 Grounding Latents in Real Anatomy & Disease
- **Reconstruction (`L1 + 0.5 * MSE`)**: Forces `(z_a, u_d, z_s)` to preserve full 3D tissue structure and multi-sequence MRI contrast at half resolution.
- **Tumor Segmentation (`0.5 * pos_weighted_BCE + SoftDice`)**: Uses dynamic positive class weighting (clamped `[1, 20]` for small I-SPY2 FTV lesions) + Soft Dice, masked strictly to `has_seg > 0`. Without this loss, `u_d` could absorb generic background texture instead of actual tumor.
- **Coarse PDE State Anchor (`SmoothL1(ReLU(u_d[:, 0:2]), seg_coarse)`)**: Anchors the first two channels of coarse PDE state `u_d` directly to physical lesion density on grid $\Omega_L$ so Phase C PDEs start from meaningful biophysical compartments.
- **Gaussian KL (`kl_weight = 1e-3`)**: Keeps global posteriors `(z_d_glob, z_p, z_s)` smooth around $\mathcal{N}(0, I)$ for downstream Monte Carlo trajectory sampling.

### 2.2 Asymmetric Independence (`FactorVAE TC + vCLUB`)
- **Why *asymmetric* instead of making every variable independent**: Tumor growth ($U_D, z_D$) physically deforms healthy organs ($Z_A$), so forcing $Z_A \perp U_D$ is biologically wrong. Conversely, **scanner style $Z_S$ must NEVER leak into biological factors**, and **disease progression $z_D^{\text{glob}}$ should not duplicate static baseline patient state $Z_P$**:
  $$\mathcal{L}_{\text{disentangle}} = \beta_{\text{TC}}\,\text{TC}([z_D^{\text{glob}}, z_P], z_S) + \gamma_{\text{CLUB}}\!\left(\hat{I}_{\text{vCLUB}}(z_D^{\text{glob}}; z_S) + \hat{I}_{\text{vCLUB}}(\bar{z}_A; z_S) + \alpha_{dp}\,\hat{I}_{\text{vCLUB}}(z_D^{\text{glob}}; z_P)\right)$$
  *(With `beta_tc = 1.5`, `gamma_club = 1.0`, `alpha_dp = 0.5`.)*
- **How FactorVAE Total Correlation (`TC`) works**: Discriminator $D_\omega$ learns to tell paired joint latents `(z_bio, z_s)` apart from shuffled independent marginals `(z_bio, perm(z_s))`; the VAE encoder tries to fool $D_\omega$ (clamped $\ge 0$ to prevent collapse).
- **How vCLUB (`VariationalCLUB`) works**: Fits conditional Gaussian variational estimators $q_\theta(y \mid x)$ to compute an explicit upper bound on mutual information $I(X; Y) = \mathbb{E}_{p(x,y)}[\log q(y|x)] - \mathbb{E}_{p(x)p(y)}[\log q(y|x)]$. Clamped $\ge 0$ because true mutual information is non-negative (preventing unbounded negative generator divergence).

---

## 3. Stage 3 — Dual Reconstruction + kNN Anomaly Scoring (`stage3_ood/filter.py`, `scoring.py`)

- **Why detect OOD before Stage 4 ODE training**: Early post-RT scans often look larger due to **pseudo-progression** (edema/inflammation rather than true proliferation), and resection cavities can break continuity. Fitting ODE derivatives directly to these visits corrupts learned proliferation/kill rates.
- **How it is designed**: Fits a lightweight `NormalityManifoldVAE` (`165-D -> 32-D -> 165-D`, loss = `recon_loss + 0.1 * kl_loss`) on clean `split == 0` latent banks `[mu_d, mu_p, logvar_d, q_stage1]`, then scores each visit by standardized reconstruction error + standardized distance to its $k=15$ nearest training neighbors. Visits above the `95th` training percentile get `ood_flag = 1`.

---

## 4. Phase C (Stage 4) — Masked Longitudinal Dynamics (`masked_loss.py`)

$$
\mathcal{L}_{\text{Stage4}} = \mathcal{L}_{u} + \mathcal{L}_{v} + 0.2\,\mathcal{L}_{\text{phys}}
$$

- **Why masked leave-one-out over trajectories**: Longitudinal clinical scans occur at irregular intervals, some modalities may be missing, and Stage 3 OOD visits (`ood_flag == 1`) contain noise/pseudo-progression that the ODE should ignore rather than memorize.
- **How each term works**:
  1. **`loss_u` (Masked Spatial MSE)**: Evaluates $(\hat{u}_D(t_k) - u_D(t_k))^2$ multiplied by spatial tissue support `phi_tissue` and clean weight `(1 - ood_flag)`, normalized by active element count.
  2. **`loss_v` (Masked Systemic MSE)**: Evaluates $(\hat{v}_{\text{sys}}(t_k) - v_{\text{sys}}(t_k))^2$ weighted by `(1 - ood_flag)`.
  3. **`loss_phys` (`0.2` Biophysical Tumor Regularizer)**: `SmoothL1(clamp(u_pred[:, 0:2], 0, 2), seg_coarse_k)`, keeping predicted spatial channels physically consistent with future tumor distributions during training (while `build_real_event_schedule()` strictly uses only baseline `seg_coarse[0]`).
