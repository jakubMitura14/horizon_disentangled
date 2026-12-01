"""Visit-level PyTorch Dataset and Distributed DataLoader builder for HDF5 VDS.

Indexes individual imaging visits across `horizon_master.vds.h5` (backing files:
`gbm_lumiere.h5`, `breast_ispy2_s00..s07.h5`, `breast_mincrop_s00..s02.h5`) so
every `__getitem__` loads exactly one 3D visit volume for Phase A/B training and
I/O-vs-compute overlap profiling across single-GPU and multi-node SLURM runs.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from src.pipeline.data.dataset import worker_init_fn
from src.pipeline.data.transforms import (
    build_multisequence_brain_mri,
    build_physics_normalized_breast_dce,
    standardize_spatial_shape,
)


class VisitLevelHDF5Dataset(Dataset):
    """Per-visit 3D imaging dataset backed by `horizon_master.vds.h5`.

    Builds a lightweight index of `(uid, visit_key, domain, cohort, mod_key)`
    tuples at construction time without keeping file handles open across fork().
    Each DataLoader worker lazily opens its own SWMR HDF5 handle with a 256 MB
    chunk cache via `_get_h5()` and `worker_init_fn`.
    """

    IMAGE_KEYS = ("brain_mri", "ispy2_kinetic", "breast_mincrop")

    def __init__(
        self,
        vds_path: str = "data/hdf5/horizon_master.vds.h5",
        domain: Optional[str] = None,
        cohorts: Optional[Tuple[str, ...]] = None,
        target_shape: Tuple[int, int, int] = (256, 256, 192),
        dtype: torch.dtype = torch.bfloat16,
        max_visits: Optional[int] = None,
        normalize: bool = True,
    ):
        self.vds_path = str(Path(vds_path).resolve())
        self.target_shape = target_shape
        self.dtype = dtype
        self.normalize = normalize
        self.h5_file: Optional[h5py.File] = None
        self.samples: List[Tuple[str, str, str, str, str]] = []

        import hdf5plugin  # noqa: F401 — register Blosc/Zstd decompression filters

        with h5py.File(self.vds_path, "r", swmr=True) as master:
            reg = master["registry/patients"][:]
            patients_grp = master["patients"]

            for row in reg:
                uid = row["uid"].decode("ascii")
                p_dom = row["domain"].decode("ascii")
                p_coh = row["cohort"].decode("ascii")
                if domain is not None and p_dom != domain:
                    continue
                if cohorts is not None and p_coh not in cohorts:
                    continue
                if uid not in patients_grp or "visits" not in patients_grp[uid]:
                    continue

                v_grp = patients_grp[uid]["visits"]
                for v_key in sorted(v_grp.keys()):
                    v_sub = v_grp[v_key]
                    mod_key = next((k for k in self.IMAGE_KEYS if k in v_sub), None)
                    if mod_key is None:
                        continue
                    self.samples.append((uid, v_key, p_dom, p_coh, mod_key))
                    if max_visits is not None and len(self.samples) >= max_visits:
                        break
                if max_visits is not None and len(self.samples) >= max_visits:
                    break

        if not self.samples:
            raise RuntimeError(
                f"No imaging visits found in {self.vds_path} "
                f"(domain={domain}, cohorts={cohorts})"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _get_h5(self) -> h5py.File:
        if self.h5_file is None:
            import hdf5plugin  # noqa: F401

            self.h5_file = h5py.File(
                self.vds_path,
                "r",
                swmr=True,
                rdcc_nslots=1024 * 101,
                rdcc_nbytes=256 * 1024 * 1024,
                rdcc_w0=0.75,
            )
        return self.h5_file

    def _load_image_tensor(self, v_sub: h5py.Group, mod_key: str) -> torch.Tensor:
        raw = v_sub[mod_key][:]
        if not self.normalize:
            arr = raw.astype(np.float32)
            if arr.shape[0] < 4:
                pad = np.zeros((4 - arr.shape[0], *arr.shape[1:]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            return torch.from_numpy(standardize_spatial_shape(arr[:4], self.target_shape)).to(self.dtype)

        if mod_key == "brain_mri":
            arr = build_multisequence_brain_mri(raw, self.target_shape)
        elif mod_key == "ispy2_kinetic":
            s0_synth = np.ones_like(raw[1], dtype=np.float32)
            arr = build_physics_normalized_breast_dce(
                s0_synth, raw[1], raw[2], ser=raw[0], target_shape=self.target_shape
            )
        else:  # breast_mincrop (3, Y, X, Z)
            arr = build_physics_normalized_breast_dce(
                raw[0], raw[1], raw[2], target_shape=self.target_shape
            )
        return torch.from_numpy(arr).to(self.dtype)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        uid, v_key, p_dom, p_coh, mod_key = self.samples[idx]
        h5 = self._get_h5()
        p_grp = h5["patients"][uid]
        v_sub = p_grp["visits"][v_key]

        img = self._load_image_tensor(v_sub, mod_key)

        sc = np.zeros((16,), dtype=np.float32)
        if "static_clinical" in p_grp:
            sc_raw = p_grp["static_clinical"][:]
            n_copy = min(len(sc_raw), 16)
            sc[:n_copy] = sc_raw[:n_copy]

        return {
            "image": img,
            "clinical": torch.from_numpy(sc).to(self.dtype),
            "uid": uid,
            "visit": v_key,
            "domain": p_dom,
            "cohort": p_coh,
        }

    def close(self) -> None:
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None


def build_real_hdf5_loader(
    vds_path: str,
    batch_size: int,
    target_shape: Tuple[int, int, int] = (256, 256, 192),
    domain: Optional[str] = None,
    cohorts: Optional[Tuple[str, ...]] = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    world_size: int = 1,
    rank: int = 0,
    max_visits: Optional[int] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[DataLoader, Optional[DistributedSampler], VisitLevelHDF5Dataset]:
    """Construct a PyTorch DataLoader (plus optional DistributedSampler) over `horizon_master.vds.h5`."""
    dataset = VisitLevelHDF5Dataset(
        vds_path=vds_path,
        domain=domain,
        cohorts=cohorts,
        target_shape=target_shape,
        dtype=dtype,
        max_visits=max_visits,
    )
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        if world_size > 1
        else None
    )
    loader_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "sampler": sampler,
        "shuffle": (sampler is None),
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": len(dataset) >= batch_size * max(world_size, 1),
        "worker_init_fn": worker_init_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor

    loader = DataLoader(dataset, **loader_kwargs)
    return loader, sampler, dataset
