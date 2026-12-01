# Real HDF5 Data Pipeline & Checkpoint Integration (`repr/`)

Covers all modules implementing Milestone 1 (Real HDF5 VDS DataLoader + I/O overlap profiling) and Milestone 2 (XNAT `HORIZON_CHECKPOINTS` integration & validation).

---

## 1. `src/pipeline/data/visit_dataset.py`

### Class `VisitLevelHDF5Dataset(Dataset)`
Per-visit 3D imaging dataset backed by `data/hdf5/horizon_master.vds.h5` (virtual dataset unifying `gbm_lumiere.h5`, `breast_ispy2_s00..s07.h5`, and `breast_mincrop_s00..s02.h5`).
- **`__init__(self, vds_path="data/hdf5/horizon_master.vds.h5", domain=None, cohorts=None, target_shape=(256, 256, 192), dtype=torch.bfloat16, max_visits=None, normalize=True)`**: Scans `registry/patients` and indexes every visit containing `"brain_mri"`, `"ispy2_kinetic"`, or `"breast_mincrop"` as `(uid, visit_key, domain, cohort, mod_key)`. Keeps HDF5 handles closed at init for safe multi-worker `fork()`.
- **`__len__(self) -> int`**: Returns indexed visit count.
- **`_get_h5(self) -> h5py.File`**: Lazily opens per-worker SWMR HDF5 handle with `hdf5plugin` registered and a `256 MB` (`1024 * 101` slots) chunk cache.
- **`_load_image_tensor(self, v_sub, mod_key) -> torch.Tensor`**: Reads compressed 3D volume, applies domain-specific physics/z-score normalization (`build_multisequence_brain_mri` or `build_physics_normalized_breast_dce`) and spatial standardization, and casts to `self.dtype`.
- **`__getitem__(self, idx) -> Dict[str, Any]`**: Returns `{image, clinical, uid, visit, domain, cohort}`.
- **`close(self)`**: Closes worker/dataset HDF5 handle.

### Function `build_real_hdf5_loader(...) -> Tuple[DataLoader, Optional[DistributedSampler], VisitLevelHDF5Dataset]`
Constructs `VisitLevelHDF5Dataset`, attaches `DistributedSampler` when `world_size > 1`, sets `worker_init_fn`, `pin_memory=True`, and `persistent_workers=True` + `prefetch_factor` when `num_workers > 0`.

---

## 2. `src/pipeline/data/dataset.py` & `src/pipeline/data/transforms.py`

- **`MultimodalOncologyDataset`**: Original patient-level longitudinal VDS reader returning all visits + intervention schedules per patient.
- **`worker_init_fn(worker_id)`**: Registers `hdf5plugin` Zstd/Blosc filters per DataLoader worker, clears inherited `h5_file` handles, and seeds NumPy deterministically.
- **`normalize_brain_sequence(arr, mask=None)`**: Percentile clip `[0.5, 99.5]` and z-score inside non-zero brain mask.
- **`standardize_spatial_shape(arr, target_shape)`**: Center-crops or symmetric zero-pads `(C, D, H, W)` to `target_shape`.
- **`build_physics_normalized_breast_dce(s0, s1, s2, ser=None, target_shape=(256,256,64))`**: Builds 4-channel `(S0_norm, PE_early, PE_late, SER)` tensor.
- **`build_multisequence_brain_mri(vol_4seq, target_shape=(192,224,160))`**: Normalizes all 4 MRI sequences (CT1/T1/T2/FLAIR) and standardizes shape.

---

## 3. `src/pipeline/checkpoint_utils.py`

- **`resolve_checkpoint_path(name_or_path: str) -> str`**: Maps preset aliases (`stage1_gbm`, `stage2_causal_vae`, `stage4_gbm`, `medvae_4x_3d`, etc.) or relative paths across `models/`, `horizon_data/`, and `repr/`.
- **`extract_state_dict(ckpt: Any) -> Dict[str, Tensor]`**: Extracts tensor dictionary across Stage 1/2/4 (`vae_state`, `model_state`, `solver_state`) and Lightning (`state_dict`, `net`, `model`) formats.
- **`load_matching_weights(model, name_or_path, prefixes=...) -> Dict[str, Any]`**: Strips DDP/wrapper prefixes, filters to shape-matching keys, calls `load_state_dict(matched, strict=False)`, and returns `{path, exists, loaded, total_target, skipped_shape, missing, unexpected}`.

---

## 4. `scripts/download_xnat_checkpoints.py` & `scripts/validate_checkpoints.py`

- **`download_xnat_checkpoints.py`**:
  - `load_credentials(cred_path)`: Reads server/alias/secret from `scripts/xnat_credentials.txt` or `XNAT_*` env vars.
  - `download_one(...)`: Stream-downloads files from XNAT resource `40121` (`HORIZON_CHECKPOINTS`) into exact `FILE_TO_SUBDIR` paths (`VoCo/`, `BrainSegFounder/`, `MedVAE/model_weights/`, `SuPreM/`, `VISTA3D-CTMR/`, `checkpoints/`).
  - `reconstruct_parts(out_dir)`: Concatenates `.part00/.part01/...` split files (such as `VoComni_H.pt` 4.33 GB) and removes temporary parts.
- **`validate_checkpoints.py`**:
  - `_run_finetune_steps(model, step_fn, n_steps=3)`: Runs `AdamW` bf16 forward/backward/step on real LUMIERE `(4, 256, 256, 192)` HDF5 volumes and verifies finite losses and positive gradient norms.
  - `validate_swin(...)`: Validates `BrainSegFounder-BRATS` (182/182), `SuPreM` (126/126, 1ch->4ch adapted), and `VoComni-H` (126/126, 1ch->4ch adapted + FSDP `FULL_SHARD`).
  - `validate_medvae(...)`: Validates offline `LDMAutoencoderKL3D` loading of `vae_4x_1c_3D.ckpt` (204/204) and `vae_8x_1c_3D.ckpt` (248/248).
  - `validate_stage2_ckpt(...)` & `validate_stage4_ckpt(...)`: Validates Stage 2 CausalVAE and Stage 4 GBM Spectral Dynamics fine-tuning steps.
