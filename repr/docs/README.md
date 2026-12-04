# Horizon Disentangled — Documentation Overview

**Horizon Disentangled** is a longitudinal causal AI framework ("Digital Twin") for 3D oncology MRI. Starting from baseline and follow-up MRIs plus clinical records, it separates **patient anatomy**, **tumor biology**, **patient state**, and **scanner style**, forecasts future tumor trajectories using continuous-time biophysical differential equations, and simulates counterfactual ("what-if") treatments for **Glioblastoma (GBM / LUMIERE)** and **Breast Cancer (I-SPY2)**.

---

## Architecture at a Glance

```text
  RAW COHORTS (HDF5 VDS: LUMIERE GBM & I-SPY2 Breast; split 0=train, 1=val, 2=test)
        │
        ├──► [Stage 1] Multimodal Prognostic Supervisor (Baseline 3D MRI + Clinical -> RANO, Survival, pCR)
        │
        └──► [Phase A] Frozen 3D Feature & Target Extraction (encoder_features.h5)
                  │    Stores h_visual (768-D), MedVAE Level-1 latents (16×D/4×H/4×W/4),
                  │    half-res recon/mask targets, coarse seg_coarse & brain/breast mask phi_tissue
                  ▼
             [Phase B + Stage 3] Causal VAE Disentanglement + OOD Calibration (latent_decomposition.h5)
                  │    Splits Level-1 features into:
                  │      Z_A (anatomy), U_D (8-ch coarse spatial disease), Z_D^glob (64-D),
                  │      Z_P (32-D patient state), Z_S (32-D scanner style)
                  │    Flags out-of-distribution scans via Stage 3 Normality Manifold + kNN
                  ▼
             [Phase C / Stage 4] Coupled Biophysical PDE + Systemic Neural Jump ODE
                  │    Integrates dU_D/dt (GBM Fisher-KPP+Darcy or Breast Cellularity+Tofts PK)
                  │    and dv_sys/dt (160-D), applying treatment shocks (baseline resection, RT, NACT)
                  ▼
             [Stage 5] Counterfactual Simulation & Audited Clinical Reports
                       Draws 16 MC trajectories per regimen, Darcy-warps Z_A to decode 3D future MRIs,
                       outputs RANO 2.0 / BI-RADS JSON reports + EU AI Act Art. 10–15 audit logs
```

---

## Reading Guide

| Document | Best For Understanding |
|---|---|
| **[Phases & Architecture](phases_and_architecture.md)** | How Stages 1–5 and Phases A–C run step-by-step and connect together |
| **[Loss Functions & Goals](loss_functions.md)** | Mathematical design of every loss term: *why* it exists, how it works, weights & masking |
| **[Data & Representation Levels](data_levels.md)** | Exact cohorts, anti-leakage rules, tensor shapes, and HDF5 contents at Levels 0–4 |
| **[Goals & Design Philosophy](goals_and_objectives.md)** | What we want to achieve, *why* the pipeline is built this way, verified results & file map |

> All code documented here lives under `repr/` (`/e/home/jusers/mitura1/jupiter/repr/docs/`).
