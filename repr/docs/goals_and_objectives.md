# Project Goals & Engineering Objectives (`repr/docs/`)

This document explains in detail **what we want to achieve** scientifically, algorithmically, and on the **JUPITER** supercomputer (NVIDIA GH200 120 GB nodes, ~95 GB usable CUDA VRAM per GPU) with the **Horizon Disentangled** benchmark and scaling suite.

---

## 1. Scientific & Clinical Mission

**Horizon Disentangled** is a Causal AI framework for longitudinal oncology ("Digital Twin") modeling tumor progression and treatment response across brain (**GBM / LUMIERE**) and breast (**I-SPY 2 / MinCrop**) cohorts.

The full pipeline separates medical imaging and clinical trajectories into causal factors and integrates them forward in continuous time:
1. **Phase A — Multimodal Feature Extraction (`stage1_supervisors`)**: Extract 3D anatomical/oncological representations using foundation 3D vision backbones (`SwinUNETR` / `VoComni-H` up to ~1B params, `VISTA3D`, `MedNeXt`) fused with clinical tabular data.
2. **Phase B — Hierarchical Causal Disentanglement (`stage2_causal_vae`)**: Disentangle high-resolution 3D volumes into anatomy (`Z_A`), coarse spatial disease (`U_D`), global disease (`z_D^glob`), patient state (`Z_P`), and scanner style (`Z_S`) using a ~756M-parameter Two-Scale Hierarchical Causal VAE.
3. **Phase C — Coupled Biophysical PDE-NJDE Dynamics (`stage4_dynamics`)**: Evolve the spatial disease field `U_D(t)` and 160-D systemic state `v_sys(t)` continuously via RK4 integration of biophysical PDEs (`Fisher-KPP + Darcy + LQ radiotherapy` for GBM; `Extended Tofts PK` for breast) coupled with a Systemic Neural Jump ODE and interrupted by discrete clinical intervention shocks.

---

## 2. Core HPC & Benchmarking Objectives

To transition Horizon Disentangled from single-GPU prototyping to production multi-GPU supercomputer runs on JUPITER, this reproduction package targets four concrete engineering goals:

### Goal 1: Apples-to-Apples Multi-GPU Scaling (Target: `> 95%` Efficiency, Strictly `≤ 100%`)
- **Why**: Earlier comparisons mixed eager 1-GPU execution with `torch.compile`-enabled 4-GPU execution, inflating apparent scaling efficiency above `100%` (e.g., `162%`). Superlinear artifacts obscure true NCCL communication overhead.
- **What we want to achieve**: Fair 1-GPU vs. 4-GPU strong/weak scaling measurements using identical compiler, precision (`bfloat16`), spectral operator, and per-GPU batch settings, verifying that FSDP (`FULL_SHARD`) and DDP (`static_graph=True`, `bucket_cap_mb=50`, `gradient_as_bucket_view=True` over NVLink-C2C) achieve near-linear `95–99%` scaling.
- **Measured Result (`Job 3114093`)**:
  - Phase A (`SwinUNETR-48`): `27.54 → 107.59 vol/s` (**3.91×**, **97.7%** efficiency)
  - Phase B (`CausalVAE-756M`): `21.65 → 84.70 vol/s` (**3.91×**, **97.8%** efficiency)
  - Phase C (`Spectral-GBM`, 4mm): `17.29 → 68.63 traj/s` (**3.97×**, **99.2%** efficiency)

### Goal 2: Zero-Cropping Native 3D Resolution
- **Why**: Sub-volume cropping (e.g., `128×128×64`) discards peripheral brain/breast context, breaks global anatomical continuity, and distorts mass-effect / edema boundaries.
- **What we want to achieve**: Run all phases at full native 3D resolution without cropping:
  - Phase A & B: `(4, 256, 256, 192)` volumes (12× larger than `128×128×64`), with Phase B decoding from `(16, 64, 64, 48)` back to `(4, 256, 256, 192)`.
  - Phase C: Upgrade from coarse `8mm` `(24, 28, 20)` grids to `4mm` `(48, 56, 40)` (8× more cells) and `2mm` ultra-fine `(96, 112, 80)` (64× more cells).

### Goal 3: High GH200 VRAM Occupancy (Target: `75–85%+` of 95 GB Usable VRAM)
- **Why**: Underutilized GPU memory wastes node-hours and limits batch size / model capacity. Each phase presents a distinct memory ceiling at full `(256, 256, 192)` resolution:
  1. **Cross-Phase CUDA Fragmentation**: Running Phases A, B, and C sequentially in one `torchrun` process leaves tens of GBs in reserved-but-unallocated CUDA allocator pools. **Solution**: Launch each phase in its own `torchrun` process (matching phased production training) with `PYTORCH_ALLOC_CONF=expandable_segments:True`.
  2. **Phase A (`VoComni-H` 998.9M)**: Hard ceiling at `batch=2/gpu` (`50.16 GB`, **52.8%**) because Swin3D window attention allocates `9.97–19.94 GiB` per batch increment. *Future goal*: finer-grained activation checkpointing inside Swin3D attention blocks to reach `batch=3–4/gpu` (`70–80%`).
  3. **Phase B (`CausalVAE` 746.7M–756M)**: A dense `Conv3d(C, C, kernel_size=3)` in `final_conv` at `(256, 256, 192)` triggers a `40.50 GiB` `im2col` workspace at `l2_channels=512` (OOM even at `batch=1`).
     - *Throughput-optimal solution*: `--l2-channels 256` + `batch=4/gpu` → `66.16 GB` (**69.6%** occupancy) at **14.22 vol/s**.
     - *Architecture-preserving solution*: Replace `final_conv`'s dense `3×3×3` conv with a depthwise-separable `3×3×3` (`groups=C`) + `1×1×1` pointwise conv (cutting `im2col` workspace **64×** to `~0.63 GiB`) + decoder gradient checkpointing → restores `l2_channels=512` at `batch=4/gpu` reaching `75.08 GB` (**79.0%** occupancy), with a recompute throughput tradeoff (`0.56 vol/s`).
  4. **Phase C (`Spectral-GBM-Solver`)**: Replaces memory-bound finite-difference stencils with compute-bound `torch.fft.rfftn/irfftn` (NVIDIA cuFFT) for spectral accuracy and `1.19×` kernel speedup. Reaches **83.3%** at `batch=56` (`79.14 GB`), **95.1%** at `batch=64` (`90.39 GB`), and **73.5%** on the `2mm` ultra-fine grid (`69.85 GB`, `batch=6`).

### Goal 4: Self-Contained Reproducibility & Complete Documentation
- **Why**: Benchmark experiments on HPC clusters must be easy to audit, re-run on SLURM, profile with `nsys`/PyTorch Profiler, and hand off to collaborators.
- **What we want to achieve**: A standalone `repr/` directory containing only the exact Python modules, SLURM `.sbatch` scripts, cohort metadata/HDF5 data links, reference JSON artifacts, and file-by-file / function-by-function documentation needed to reproduce every reported number.

---

## 3. Target Operating Profiles

| Operating Mode | Phase A | Phase B | Phase C |
|---|---|---|---|
| **Max Throughput** | `VoComni-H`, `b=2`, FSDP+compile (`52.8%`, `10.79 vol/s`) | `l2=256`, `b=4`, FSDP, no-ckpt (`69.6%`, `14.22 vol/s`) | `4mm`, `b=64`, Spectral (`95.1%`, `69.02 traj/s`) |
| **Max Occupancy** | `VoComni-H`, `b=2`, FSDP+compile (`52.8%`, `10.79 vol/s`) | `l2=512`, `b=4`, DW-sep+ckpt (`79.0%`, `0.56 vol/s`) | `4mm`, `b=64`, Spectral (`95.1%`, `69.02 traj/s`) |
| **Max Fidelity** | `VoComni-H`, `b=2`, FSDP+compile (`52.8%`) | `l2=256`, `b=4` (`69.6%`) | `2mm (96×112×80)`, `b=6`, Spectral (`73.5%`, `8.60 traj/s`) |

---

## 4. Next Milestones Beyond This Benchmark

1. **Real HDF5 DataLoader Integration**: Benchmark end-to-end training reading from `data/hdf5/horizon_master.vds.h5` (`gbm_lumiere.h5`, `breast_ispy2_s00..s07.h5`) to profile I/O vs. compute overlap.
2. **Checkpoint Integration**: Download XNAT `HORIZON_CHECKPOINTS` (resource `40121`) into `models/` and validate fine-tuning from pretrained `VoComni-H` / `BrainSegFounder` / `MedVAE` weights.
3. **Multi-Node Scaling (2–4 Nodes / 8–16 GH200 GPUs)**: Extend `torchrun` `--nnodes` across Slingshot-11 interconnect to measure inter-node FSDP scaling.
