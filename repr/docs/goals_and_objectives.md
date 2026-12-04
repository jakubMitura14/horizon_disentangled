# Goals, Verified Results, SLURM Execution & Code Map

Summary of scientific & HPC objectives, current verified results on JUPITER (NVIDIA GH200 120 GB nodes, ~95 GB usable CUDA VRAM, Slingshot-11 interconnect), and a quick map of every file in `repr/`.

---

## 1. Verified Post-Audit End-to-End Oncology Results (`split == 2` Held-Out)

All five stages (`Stage 1 -> Phase A -> Phase B + Stage 3 -> Phase C -> Stage 5`) were trained and evaluated end-to-end on real HDF5 cohorts with zero mocks, zero synthetic labels, sanitized clinical tables, FP32 Stage 1 losses, UCSF FTV lesion bitmask decoding (`raw_mask[0] == 0`), and baseline-only (`t=0`) resection cavities.

| Metric | GBM (LUMIERE, `3157659/3160666`)<br>`N=64 train / 14 val / 13 test` | Breast (I-SPY2, `3157660/3160480`)<br>`N=271 train / 58 val / 58 test` |
|---|---|---|
| **Stage 1 Prognosis** | `val c_index=0.5974` (`loss=4.8519`, 0 NaNs);<br>test `c_index=0.5197`, `dior_acc=0.5385`, `dior_mae=0.4615` | `val pcr_auroc=0.6355`;<br>test **`pcr_auroc=0.5904`**, `pcr_acc=68.97%`, `pcr_brier=0.2147` |
| **Stage 2 Causal VAE** | `val_recon_l1=0.0538` (`0.0534` test subset),<br>`val_tumor_dice=0.2183` (`0.2322` test subset) | `val_recon_l1=0.0319` (`0.0284` test subset),<br>FTV lesion `val_tumor_dice=0.1372` (`0.1495` test subset) |
| **Stage 3 OOD Filter** | `30 / 638` visits flagged (`threshold_95=3.0805`) | `59 / 1,421` visits flagged (`threshold_95=3.1548`) |
| **Stage 4 PDE-NJDE** | Val `1.18729` vs persist `1.42223` (`-16.5%`);<br>**Test `1.24480` vs persist `1.52152` (`-18.2%`)** | Val `4.67070` vs persist `6.16974` (`-24.3%`);<br>**Test `4.55705` vs persist `5.84173` (`-22.0%`)** |
| **Stage 5 Digital Twin** | `13/13` patients (`LUM_050` TTP `120.0d`),<br>`mean_concordance=1.0`, Darcy 3D decoded, EU AI Act `Compliant` | `20/20` patients (`ISP2_120001` FTV `25.83 → 4.63 cm³`, MC Dropout `sd=0.011`), `mean_concordance=0.989`, EU AI Act `Compliant` |

---

## 2. JUPITER Scaling, I/O & Pretrained Checkpoint Benchmarks

- **Multi-Node Scaling (`1 → 16` GH200 GPUs, `Jobs 3114093, 3146370, 3146371`)**:
  - **Phase A (`SwinUNETR-48`, DDP)**: `27.54` (1-GPU) → `107.59` (4-GPU, `97.7%`) → `215.02` (8-GPU, `97.6%`) → **`422.52 vol/s`** (16-GPU, **`95.9%` scaling efficiency**).
  - **Phase A Zero-Crop `VoComni-H` (`998.9M`, `(4,256,256,192)`, FSDP+compile)**: `10.79` (4-GPU) → `20.15` (8-GPU) → **`38.30 vol/s`** (16-GPU, `49.1 GB`).
  - **Phase B `CausalVAE` (746.7M–756M, DW-sep `final_conv` + grad ckpt + FSDP)**: solved `40.50 GiB` `conv3d` workspace bottleneck (`→ 0.63 GiB`); scales **`32.00` (8-GPU) → `63.57 vol/s` (16-GPU, `99.3%` 2→4 node efficiency)**.
  - **Phase C (`Spectral-GBM` 4mm cuFFT, DDP)**: `17.29` (1-GPU) → **`275.28 traj/s`** (16-GPU, **`99.5%` efficiency**); pushes `95.1%` VRAM (`90.39 GB`) at `batch=64`.
- **Real HDF5 Async I/O (`Jobs 3146369, 3147269`)**: Adding `num_workers=8, prefetch_factor=2` to `VisitLevelHDF5Dataset` drops exposed I/O stall from `1,258.5 ms/step` (`61.7%` stall) to **`0.27 ms/step`** (**`100.0%` overlap**, `2.75×` speedup on LUMIERE `(4,256,256,192)`; `14.44 vol/s` on I-SPY2).
- **XNAT Checkpoint Validation (`Job 3147268`, resource `40121`)**: Verified finite `bfloat16` fine-tuning on real LUMIERE data across `BrainSegFounder` (`182/182`), `SuPreM` (`126/126`), `VoComni-H` FSDP (`126/126`, `4.33 GB`), `medvae_4_1_3d` (`204/204`), `medvae_8_1_3d` (`248/248`), `stage2_causal_vae`, and `stage4_gbm_dynamics`.

---

## 3. Running on JUPITER SLURM

```bash
cd /e/home/jusers/mitura1/jupiter/repr

# Full 5-stage production E2E training + held-out split=2 evaluation (4x GH200)
sbatch --export=ALL,HORIZON_DOMAIN=gbm,FORCE_RETRAIN=1 scripts/run_end_to_end_jupiter.sbatch
sbatch --export=ALL,HORIZON_DOMAIN=breast,FORCE_RETRAIN=1 scripts/run_end_to_end_jupiter.sbatch

# Scaling & profiling benchmarks (1-node to 4-node / 16 GPUs, real HDF5 I/O, XNAT checkpoints)
sbatch scripts/profile_real_hdf5_jupiter.sbatch
sbatch scripts/profile_checkpoints_validation.sbatch
sbatch --nodes=4 scripts/profile_multinode_jupiter.sbatch
```

---

## 4. Code & Script Reference Map

### Production Pipeline (`repr/src/pipeline/`)
- **`config.py` / `checkpoint_utils.py`**: Central dataclasses (`HardwareConfig`, `DataConfig`, `Stage1–5Config`) and shape-safe pretrained weight loading (`brainsegfounder`, `suprem`, `vocomni_h`, `medvae`).
- **`data/dataset.py`, `visit_dataset.py`, `transforms.py`**: Longitudinal (`MultimodalOncologyDataset`) & per-visit (`VisitLevelHDF5Dataset`) Zstd HDF5 VDS readers, anti-leakage clinical sanitization, UCSF FTV bitmask decoder, and physics/z-score normalization.
- **`stage1_supervisors/` (`models.py`, `losses.py`, `real_dataset.py`, `trainer.py`)**: Visual encoders (`SwinUNETREncoder`, `MedNeXtEncoder`, `VISTA3DEncoder`), `TabularEncoder`, `CrossAttentionFusion`, `MultimodalSupervisorTrunk`, FP32 DIOR/SurvRNC/LogisticHazard/Merlin losses, and Stage 1 trainer.
- **`phase_a_encode.py`**: Distributed frozen Level-1 feature (`h_visual`, `z_vae_per_channel`) and multi-resolution target extractor (`encoder_features.h5`).
- **`stage2_causal_vae/` (`architecture.py`, `medvae_backbone.py`, `disentanglement.py`, `uncertainty.py`)** & **`phase_b_latents.py`**: Level 2 Causal VAE (`AdaGroupNorm3d`, DW-sep `final_conv`), offline `LDMAutoencoderKL3D` MedVAE loader, FactorVAE + vCLUB losses, real Stage 1 risk head inference (`_load_stage1_head`), and Stage 3 OOD calibration (`stage3_ood/filter.py`, `scoring.py`, `manifold_vae.py`).
- **`stage4_dynamics/` (`solver.py`, `gbm_biophysical.py`, `breast_fast_slow.py`, `spectral_laplacian.py`, `systemic_njde.py`, `masked_loss.py`)** & **`phase_c_dynamics.py`**: Baseline-only treatment schedule builder, RK4 coupled PDE-NJDE solver, cuFFT spectral derivatives, and OOD-masked trajectory loss.
- **`stage5_synthesis_reporting/` (`counterfactual.py`, `treatment_helper.py`, `spatial_warper.py`, `vlm_reporter.py`, `eu_ai_act_logger.py`)**: Batched counterfactual regimen ranking, Darcy 3D anatomical warping, RANO 2.0 / BI-RADS JSON generators, and EU AI Act audit logger.

### Scripts (`repr/scripts/`)
- **`training/train_stage1_real.py` & `evaluation/evaluate_end_to_end.py`**: CLI entry points for Stage 1 training and Stage 5 held-out digital-twin evaluation.
- **`run_end_to_end_jupiter.sbatch`**: Full 5-stage 4× GH200 production SLURM driver.
- **`download_xnat_checkpoints.py` & `validate_checkpoints.py`**: XNAT resource `40121` downloader + real-data `bf16` fine-tuning validator.
- **`profile_scaling_benchmark.py` & `profile_*.sbatch`**: 1–16 GPU scaling, native 3D occupancy, HDF5 I/O overlap, and checkpoint benchmarks.
