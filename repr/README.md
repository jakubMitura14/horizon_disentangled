# Horizon Disentangled — Reproducible SLURM Scaling & Profiling Suite (`repr/`)

Self-contained reproducibility package for benchmarking, profiling, and scaling the **Horizon Disentangled** 3D oncology pipeline on **JUPITER** (NVIDIA GH200 120 GB nodes, ~95 GB usable CUDA VRAM per GPU, Slingshot-11 interconnect).

Accessible directly via symlink at: `/e/home/jusers/mitura1/jupiter/repr` → `/e/project1/numedai-scale/mitura1/horizon_disentangled/repr`.

## Directory Layout

```text
repr/
├── README.md                              # This file: setup, SLURM execution, profiling, results
├── requirements.txt                       # Python package requirements (PyTorch 2.6+/2.9+, MONAI, etc.)
├── activate_env.sh -> .../activate_lymph.sh
├── logs -> /e/scratch/.../horizon_logs    # Live SLURM .out/.err logs symlink
├── outputs -> /e/scratch/.../horizon_profiling  # Profiling JSON outputs symlink
├── data/
│   ├── README.md                          # Data specification (synthetic GPU tensors + VDS HDF5 cohorts)
│   ├── hdf5 -> /e/project1/.../horizon_data/hdf5  # 22 GB preprocessed HDF5 cohorts + horizon_master.vds.h5
│   ├── dataset_encoded.csv                # Encoded clinical cohort table
│   ├── dataset_summary.csv                # Cohort summary metadata
│   ├── phased_pipeline.json               # Phased pipeline configuration
│   └── reference_results/                 # Verified JSON outputs from JUPITER GH200 jobs
├── models/
│   ├── checkpoints/ -> .../models/checkpoints         # Trained Stage 1–4 checkpoints
│   ├── VoCo/ -> .../models/VoCo                       # VoComni-H (4.33 GB), VoComni-L, VoComni-B
│   ├── BrainSegFounder/ -> .../models/BrainSegFounder # BRATS/UKB/ATLAS pretrain & finetune
│   ├── MedVAE/ -> .../models/MedVAE                   # MedVAE 4× & 8× 3D checkpoints
│   ├── SuPreM/ -> .../models/SuPreM                   # SuPreM SwinUNETR checkpoints
│   ├── VISTA3D-CTMR/ -> .../models/VISTA3D-CTMR       # NVIDIA VISTA3D 218M weights
│   ├── configs/ -> .../models/configs                 # Extracted model YAML/JSON configs
│   ├── checkpoints_manifest.json -> ...               # XNAT resource 40121 manifest
│   └── new_models_manifest.json -> ...                # Additional XNAT model manifest
├── scripts/
│   ├── profile_scaling_benchmark.py       # Main PyTorch/FSDP/DDP/cuFFT/HDF5 benchmark runner
│   ├── validate_checkpoints.py            # Checkpoint loading + bf16 fine-tuning validator
│   ├── download_xnat_checkpoints.py       # XNAT resource 40121 downloader & .partXX reconstructor
│   ├── xnat_credentials.txt -> ...        # Local XNAT credentials symlink (gitignored)
│   ├── profile_scaling_jupiter.sbatch     # Apples-to-apples 1-GPU vs 4-GPU scaling
│   ├── profile_native_max_jupiter.sbatch  # Zero-cropping (256×256×192) max-occupancy
│   ├── profile_push_occupancy_v2.sbatch   # High-occupancy Phase B (DW-sep+ckpt) & Phase C (batch=64, 2mm)
│   ├── profile_real_hdf5_jupiter.sbatch   # Real HDF5 DataLoader sync vs. async I/O-compute overlap
│   ├── profile_checkpoints_validation.sbatch # Multi-GPU checkpoint & FSDP fine-tuning validation
│   └── profile_multinode_jupiter.sbatch   # 2–4 node (8–16 GPU) Slingshot-11 FSDP/DDP scaling
├── src/
│   └── pipeline/
│       ├── config.py                      # PipelineConfig, HardwareConfig, Stage1–5 configs
│       ├── checkpoint_utils.py            # Shape-safe checkpoint extraction & loading
│       ├── data/                          # MultimodalOncologyDataset, VisitLevelHDF5Dataset, transforms
│       ├── stage1_supervisors/models.py   # Phase A: SwinUNETR / VoComni-H / VISTA3D / MedNeXt encoders
│       ├── stage2_causal_vae/             # Phase B: TwoScaleHierarchicalCausalVAE + offline MedVAEBackbone
│       └── stage4_dynamics/               # Phase C: Spectral cuFFT PDE + Systemic NJ-ODE + RK4 solver
└── docs/
    ├── README.md                          # Documentation index
    ├── goals_and_objectives.md            # Detailed goals, targets, bottlenecks solved, operating profiles
    ├── benchmark_and_slurm.md             # profile_scaling_benchmark.py & all .sbatch scripts
    ├── data_and_checkpoints.md            # Real HDF5 VDS pipeline, XNAT downloader, checkpoint validation
    ├── stage1_models.md                   # stage1_supervisors/models.py (every class & method)
    ├── stage2_causal_vae.md               # stage2_causal_vae (architecture + offline LDM MedVAE)
    └── stage4_dynamics.md                 # All 6 modules in stage4_dynamics/
```

---

## 1. Environment Setup (JUPITER Supercomputer)

The SLURM scripts load JUPITER's `Stages/2026` modules and activate the Python virtual environment (`./activate_env.sh`):

```bash
module purge
module load Stages/2026
module load GCCcore/14.3.0
module load Python
source /e/home/jusers/mitura1/jupiter/repr/activate_env.sh
```

---

## 2. Running on SLURM

Submit any experiment directly from `/e/home/jusers/mitura1/jupiter/repr`:

```bash
cd /e/home/jusers/mitura1/jupiter/repr

# 1. Apples-to-apples 1-GPU vs 4-GPU scaling comparison (97.7–99.2% efficiency)
sbatch scripts/profile_scaling_jupiter.sbatch

# 2. Zero-cropping full native 3D resolution (4, 256, 256, 192) & 4mm PDE
sbatch scripts/profile_native_max_jupiter.sbatch

# 3. High-occupancy Phase B (DW-sep + grad checkpoint) & Phase C (batch=64 & 2mm PDE)
sbatch scripts/profile_push_occupancy_v2.sbatch

# 4. Real HDF5 DataLoader I/O-vs-Compute Overlap (horizon_master.vds.h5)
sbatch scripts/profile_real_hdf5_jupiter.sbatch

# 5. Pretrained XNAT Checkpoint Loading & GPU Fine-Tuning Validation
sbatch scripts/profile_checkpoints_validation.sbatch

# 6. Multi-Node Scaling across Slingshot-11 (2 nodes = 8 GPUs, or 4 nodes = 16 GPUs)
sbatch scripts/profile_multinode_jupiter.sbatch
sbatch --nodes=4 scripts/profile_multinode_jupiter.sbatch
```

Monitor jobs and inspect outputs directly via the `logs/` and `outputs/` symlinks:

```bash
squeue -u "$USER"
ls -lt logs/
ls -lt outputs/
```

---

## 3. Detailed Documentation

See [`docs/README.md`](docs/README.md) and [`docs/goals_and_objectives.md`](docs/goals_and_objectives.md) for full architecture, function-level documentation, and verified results across 1–16 GPUs, real HDF5 VDS I/O overlap (`100.0%`), and XNAT checkpoint fine-tuning validation.
