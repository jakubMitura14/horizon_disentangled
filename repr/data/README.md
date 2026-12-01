# Data & Reference Artifacts (`repr/data/`)

## 1. Benchmark Input Sources

1. **Real HDF5 Virtual Dataset (`data/hdf5/horizon_master.vds.h5`, 22 GB symlink)**:
   Unifies preprocessed longitudinal oncology cohorts:
   - **`gbm_lumiere.h5`**: 91 GBM patients, 638 visits, native `(4, 256, 256, 192)` 4-sequence brain MRI (`CT1/T1/T2/FLAIR`).
   - **`breast_ispy2_s00..s07.h5`**: 387 breast cancer patients, 1,421 visits, `(3, 256, 256, 134)` DCE kinetic maps.
   - **`breast_mincrop_s00..s02.h5`**: 1,081 DCE crop visits.
   - **`gbm_tabular_cohorts.h5`**: `burdenko_gbm` (180), `cfb_gbm` (264), `mu_glioma_post` (173).
   Loaded via `--data-mode hdf5` (`VisitLevelHDF5Dataset`).
2. **Synthetic On-Device `bfloat16` Tensors (`--data-mode synthetic`)**:
   Isolates GPU compute, VRAM saturation, FSDP/DDP all-reduce, and cuFFT throughput without storage variance.

## 2. Included Cohort Metadata & Configs

| File | Description |
|------|-------------|
| `dataset_encoded.csv` | Encoded longitudinal oncology cohort table |
| `dataset_summary.csv` | Summary statistics and cohort breakdown |
| `phased_pipeline.json` | Phased training hyperparameters and hardware configuration |
| `hdf5/` | Symlink to `/e/project1/numedai-scale/mitura1/horizon_data/hdf5` (22 GB VDS + cohorts) |

## 3. Verified Reference Profiling Results (`reference_results/`)

| File | SLURM Job | Summary |
|------|-----------|---------|
| `scaling_1vs4gpu_3114093.json` | `3114093` | Apples-to-apples 1-GPU vs 4-GPU scaling (97.7–99.2% eff.) + Spectral vs FD |
| `native_max_phase_{a,b,c}_3114634.json` | `3114634` | Zero-cropping native `(256,256,192)` 4-GPU max-occupancy (52.8%, 69.6%, 83.3%) |
| `phase_b_dwsep_l512_b4_3116189.json` | `3116189` | Phase B `l2=512` DW-sep + grad ckpt (79.0% occ, 75.08 GB) |
| `phase_c_batch64_3116189.json` | `3116189` | Phase C 4mm `batch=64/gpu` (95.1% occ, 90.39 GB) |
| `phase_c_2mm_b6_3116189.json` | `3116189` | Phase C 2mm `(96,112,80)` ultra-fine PDE (73.5% occ) |
| `multinode_8gpu_{scaling,vocomni,vae}_3146370.json` | `3146370` | 2-node / 8-GPU Slingshot-11 scaling (`97.6%` Phase A, `99.5%` Phase C, `VoComni-H` `20.15 vol/s`) |
| `multinode_16gpu_{scaling,vocomni,vae}_3146371.json` | `3146371` | 4-node / 16-GPU Slingshot-11 scaling (`422.52 vol/s` = `95.9%` Phase A, `275.28 traj/s` = `99.5%` Phase C, `VoComni-H` `38.30 vol/s`, `CausalVAE` `99.3%` 2→4 node) |
| `hdf5_lumiere_sync_w0_3147269.json` | `3147269` | Real LUMIERE `(4,256,256,192)` + `VoComni-H` sync `num_workers=0` (`3.92 vol/s`, `61.7%` I/O stall) |
| `hdf5_lumiere_async_w8_3147269.json` | `3147269` | Real LUMIERE `(4,256,256,192)` + `VoComni-H` async `num_workers=8` (`10.79 vol/s`, `100.0%` overlap) |
| `hdf5_ispy2_async_w8_3146369.json` | `3146369` | Real I-SPY2 `(4,256,256,128)` `batch=4` (`14.44 vol/s`, `86.9%` VRAM, `100.0%` overlap) |
| `checkpoint_validation_3147268.json` | `3147268` | All 7 XNAT checkpoints loaded & verified across 4× GH200 bf16 fine-tuning |
