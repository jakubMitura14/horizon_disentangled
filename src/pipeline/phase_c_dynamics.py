"""Phase C: Biophysical PDE-NJDE Longitudinal Dynamics Training on Real Trajectories.

Trains ContinuousDiscreteJumpSolver (coupled spatial GBM/Breast biophysical PDE +
Systemic Neural Jump ODE) on cached Phase B patient trajectories:
  - Strictly trains on split == 0 (holds out split > 0 for evaluation)
  - Real spatial tissue phase-field `phi_tissue` (non-zero inside anatomy)
  - Real clinical `event_schedule` constructed from HDF5 `interventions`, surgical
    resection cavities (`is_postop_jump`), RT doses/fractions, and chemo schedules
  - Real supervision via MaskedLeaveOneOutLoss (with Stage 3 OOD flags) plus
    coarse tumor segmentation/burden consistency & Extended Tofts / LQ physics
  - Evaluates held-out patients against persistence baseline and saves metrics + predictions
"""

import os
import json
import argparse
import logging
import time
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import h5py
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from src.pipeline.stage4_dynamics.solver import ContinuousDiscreteJumpSolver
from src.pipeline.stage4_dynamics.masked_loss import MaskedLeaveOneOutLoss

logger = logging.getLogger("phase_c")


def build_real_event_schedule(
    domain: str,
    interventions: np.ndarray,
    t_days: torch.Tensor,
    is_postop: torch.Tensor,
    seg_coarse: torch.Tensor,
) -> List[Dict[str, Any]]:
    """Construct discrete treatment jump events strictly from baseline anatomy & treatment schedule."""
    schedule: List[Dict[str, Any]] = []
    t_max = float(t_days[-1].item()) if len(t_days) > 0 else 0.0
    # Strictly use baseline (t=0) lesion mask so zero future scan information ever enters the ODE
    seg_0 = seg_coarse[0] if seg_coarse.dim() == 5 else seg_coarse
    baseline_cavity = (seg_0.amax(dim=0, keepdim=True) > 0.05).float().unsqueeze(0)  # (1, 1, D, H, W)

    # 1. Surgical resection shocks from clinical postop timing and baseline lesion extent
    resection_applied = False
    for k in range(1, len(t_days)):
        if int(is_postop[k].item()) == 1 and domain == "gbm" and not resection_applied:
            t_jump = 0.5 * (float(t_days[k - 1].item()) + float(t_days[k].item()))
            schedule.append({
                "t": max(t_jump, float(t_days[k - 1].item()) + 1e-2),
                "type": "resection",
                "cavity_mask": baseline_cavity.clone(),
            })
            resection_applied = True

    # 2. Structured intervention table records
    if interventions is not None and len(interventions) > 0:
        for iv in interventions:
            iv_t = float(iv["t_days"])
            type_id = int(iv["type_id"])
            dose_gy = float(iv["dose_gy"])
            fractions = int(iv["fractions"])
            drug_flags = int(iv["drug_flags"])

            if domain == "gbm" and type_id == 1 and dose_gy > 0.0:
                # Group daily fractions into weekly LQ blocks so ODE integration stays fast without 35 redundant splits
                n_fx = max(1, min(fractions if fractions > 0 else 30, 35))
                n_blocks = max(1, (n_fx + 4) // 5)
                block_dose = dose_gy / float(n_blocks)
                tmz = 1.0 if drug_flags > 0 else 0.0
                for wk in range(n_blocks):
                    tj = iv_t + wk * 7.0
                    if 0.0 < tj <= max(t_max, 1.0):
                        schedule.append({"t": float(tj), "type": "radiotherapy", "dose_gy": block_dose, "tmz_dose": tmz})
            elif domain == "breast" and (type_id == 3 or drug_flags > 0):
                vec = torch.zeros(16, dtype=torch.float32)
                for bit in range(16):
                    if (drug_flags >> bit) & 1:
                        vec[bit] = 1.0
                if vec.sum() == 0:
                    vec[0] = 1.0
                # Weekly/bi-weekly infusion markers across the active neoadjuvant course
                end_t = max(t_max, iv_t + 28.0)
                t_c = max(iv_t, 7.0)
                while t_c <= end_t:
                    schedule.append({"t": float(t_c), "type": "chemotherapy", "drug_vec": vec})
                    t_c += 14.0

    schedule.sort(key=lambda e: e["t"])
    return schedule


class LatentTrajectoryDataset(Dataset):
    """Reads longitudinal latent trajectories and real metadata from Phase B HDF5."""

    def __init__(self, latent_h5_path: str, min_visits: int = 2, split_filter: Optional[Tuple[int, ...]] = None):
        self.h5_path = latent_h5_path
        self.h5_file = None
        self.split_filter = set(split_filter) if split_filter is not None else None

        self.patient_index: List[Tuple[str, List[str], int, str]] = []
        with h5py.File(latent_h5_path, "r", swmr=True) as h5:
            for uid in sorted(h5.get("patients", {}).keys()):
                p_grp = h5[f"patients/{uid}"]
                split = int(p_grp.attrs.get("split", 0))
                domain = str(p_grp.attrs.get("domain", h5.attrs.get("domain", "gbm")))
                if self.split_filter is not None and split not in self.split_filter:
                    continue
                visits_grp = p_grp.get("visits", {})
                # Sort strictly by ascending visit t_days (tie-break by visit key)
                visit_keys = sorted(
                    visits_grp.keys(),
                    key=lambda vk: (float(visits_grp[vk].attrs.get("t_days", 0.0)), vk),
                )
                if len(visit_keys) >= min_visits:
                    self.patient_index.append((uid, visit_keys, split, domain))

    def __len__(self) -> int:
        return len(self.patient_index)

    def _get_h5(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r", swmr=True)
        return self.h5_file

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        uid, visit_keys, split, domain = self.patient_index[idx]
        h5 = self._get_h5()
        p_grp = h5[f"patients/{uid}"]

        u_d_list, v_sys_list, phi_list, seg_list = [], [], [], []
        t_days_list, ood_list, postop_list, vol_list = [], [], [], []
        t0 = float(p_grp[f"visits/{visit_keys[0]}"].attrs.get("t_days", 0.0))

        for vk in visit_keys:
            vg = p_grp[f"visits/{vk}"]
            u_d_list.append(torch.from_numpy(vg["u_d"][:].astype(np.float32)))
            v_sys_list.append(torch.from_numpy(vg["v_sys_init"][:].astype(np.float32)))
            phi_list.append(torch.from_numpy(vg["phi_tissue"][:].astype(np.float32)))
            seg_list.append(torch.from_numpy(vg["seg_coarse"][:].astype(np.float32)))
            # Offset relative to patient's baseline scan time t0 so ODE starts cleanly at 0.0
            t_days_list.append(max(0.0, float(vg.attrs.get("t_days", 0.0)) - t0))
            ood_list.append(int(vg.attrs.get("ood_flag", 0)))
            postop_list.append(int(vg.attrs.get("is_postop_jump", 0)))
            vol_list.append(float(vg.attrs.get("tumor_vol_vox", 0.0)))

        ivs = p_grp["interventions"][:] if "interventions" in p_grp else np.zeros((0,), dtype=[
            ("t_days", "<f4"), ("type_id", "u1"), ("dose_gy", "<f4"), ("fractions", "u1"), ("drug_flags", "<u2")
        ])

        t_days_t = torch.tensor(t_days_list, dtype=torch.float32)
        postop_t = torch.tensor(postop_list, dtype=torch.long)
        seg_t = torch.stack(seg_list)
        schedule = build_real_event_schedule(domain, ivs, t_days_t, postop_t, seg_t[0])

        return {
            "uid": uid,
            "split": split,
            "domain": domain,
            "u_d": torch.stack(u_d_list),
            "v_sys": torch.stack(v_sys_list),
            "phi": phi_list[0],  # baseline anatomical support on Omega_L
            "seg_coarse": seg_t,
            "t_days": t_days_t,
            "ood_flags": torch.tensor(ood_list, dtype=torch.float32),
            "tumor_vols": torch.tensor(vol_list, dtype=torch.float32),
            "schedule": schedule,
            "n_visits": len(visit_keys),
        }


def _trajectory_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_t = max(item["n_visits"] for item in batch)
    u_d_pad, v_sys_pad, seg_pad, t_pad, ood_pad, mask_pad, phis = [], [], [], [], [], [], []
    schedules, uids, splits, domains = [], [], [], []

    for item in batch:
        T = item["n_visits"]
        pad_t = max_t - T
        u_d = item["u_d"]
        v_sys = item["v_sys"]
        seg = item["seg_coarse"]
        t_days = item["t_days"]
        ood = item["ood_flags"]
        if pad_t > 0:
            u_d = torch.cat([u_d, u_d[-1:].expand(pad_t, -1, -1, -1, -1)], dim=0)
            v_sys = torch.cat([v_sys, v_sys[-1:].expand(pad_t, -1)], dim=0)
            seg = torch.cat([seg, seg[-1:].expand(pad_t, -1, -1, -1, -1)], dim=0)
            t_days = torch.cat([t_days, t_days[-1:].expand(pad_t)], dim=0)
            ood = torch.cat([ood, torch.ones(pad_t)], dim=0)

        m = torch.zeros(max_t, dtype=torch.bool)
        m[:T] = True
        u_d_pad.append(u_d)
        v_sys_pad.append(v_sys)
        seg_pad.append(seg)
        t_pad.append(t_days)
        ood_pad.append(ood)
        mask_pad.append(m)
        phis.append(item["phi"])
        schedules.append(item["schedule"])
        uids.append(item["uid"])
        splits.append(item["split"])
        domains.append(item["domain"])

    return {
        "u_d": torch.stack(u_d_pad),
        "v_sys": torch.stack(v_sys_pad),
        "seg_coarse": torch.stack(seg_pad),
        "phi": torch.stack(phis),
        "t_days": torch.stack(t_pad),
        "ood_flags": torch.stack(ood_pad),
        "mask": torch.stack(mask_pad),
        "schedules": schedules,
        "uids": uids,
        "splits": splits,
        "domains": domains,
    }


def _worker_init_fn(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        worker_info.dataset.h5_file = None
        np.random.seed((torch.initial_seed() + worker_id) % 2**32)


def setup_distributed():
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    if "SLURM_PROCID" in os.environ and int(os.environ.get("SLURM_NPROCS", 1)) > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ.get("SLURM_NPROCS", 1))
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def _move_schedule_to_device(schedule: List[Dict[str, Any]], device: torch.device) -> List[Dict[str, Any]]:
    out = []
    for ev in schedule:
        ev_c = dict(ev)
        if "cavity_mask" in ev_c and isinstance(ev_c["cavity_mask"], torch.Tensor):
            ev_c["cavity_mask"] = ev_c["cavity_mask"].to(device)
        if "drug_vec" in ev_c and isinstance(ev_c["drug_vec"], torch.Tensor):
            ev_c["drug_vec"] = ev_c["drug_vec"].to(device)
        out.append(ev_c)
    return out


def _forward_patient_trajectory(
    solver: ContinuousDiscreteJumpSolver,
    u_0: torch.Tensor,
    v_0: torch.Tensor,
    phi_0: torch.Tensor,
    t_days_valid: torch.Tensor,
    schedule: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[float, Tuple[torch.Tensor, torch.Tensor]]:
    eval_ts = sorted(set([0.0] + [float(t) for t in t_days_valid[1:].tolist() if t > 0.0]))
    sched_dev = _move_schedule_to_device(schedule, device)
    return solver.forward_trajectory(
        u_d_0=u_0,
        v_sys_0=v_0,
        phi_mask=phi_0,
        event_schedule=sched_dev,
        eval_timestamps=eval_ts,
    )


@torch.no_grad()
def evaluate_phase_c(
    solver: ContinuousDiscreteJumpSolver,
    val_loader: DataLoader,
    device: torch.device,
    export_h5_path: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate held-out longitudinal forecasting accuracy vs baseline persistence."""
    solver.eval()
    u_mses, persist_u_mses, v_mses, vol_maes = [], [], [], []
    h5_out = h5py.File(export_h5_path, "w") if export_h5_path else None

    for batch in val_loader:
        u_d = batch["u_d"].to(device)
        v_sys = batch["v_sys"].to(device)
        phi = batch["phi"].to(device)
        seg_c = batch["seg_coarse"].to(device)
        t_days = batch["t_days"].to(device)
        mask = batch["mask"].to(device)

        for b in range(u_d.size(0)):
            n_vis = int(mask[b].sum().item())
            if n_vis < 2:
                continue
            uid = batch["uids"][b]
            traj = _forward_patient_trajectory(
                solver, u_d[b, 0:1], v_sys[b, 0:1], phi[b:b+1], t_days[b, :n_vis], batch["schedules"][b], device
            )
            if h5_out is not None:
                pg = h5_out.require_group(f"patients/{uid}")
                pg.attrs["split"] = int(batch["splits"][b])

            for k in range(1, n_vis):
                tk = float(t_days[b, k].item())
                if tk <= 0.0 or tk not in traj:
                    continue
                u_pred, v_pred = traj[tk]
                u_gt = u_d[b, k:k+1]
                v_gt = v_sys[b, k:k+1]
                u_mses.append(float(F.mse_loss(u_pred.float(), u_gt.float()).item()))
                persist_u_mses.append(float(F.mse_loss(u_d[b, 0:1].float(), u_gt.float()).item()))
                v_mses.append(float(F.mse_loss(v_pred.float(), v_gt.float()).item()))

                pred_burden = float((torch.clamp(u_pred[:, 0:2], min=0.0) * phi[b:b+1]).sum().item())
                gt_burden = float(seg_c[b, k].sum().item())
                vol_maes.append(abs(pred_burden - gt_burden))
                if h5_out is not None:
                    vg = pg.require_group(f"visits/v_{k:02d}_t_{int(round(tk))}")
                    if "u_d_pred" in vg:
                        del vg["u_d_pred"]
                    if "v_sys_pred" in vg:
                        del vg["v_sys_pred"]
                    vg.create_dataset("u_d_pred", data=u_pred.float().cpu().squeeze(0).numpy().astype(np.float16), compression="gzip")
                    vg.create_dataset("v_sys_pred", data=v_pred.float().cpu().squeeze(0).numpy().astype(np.float32), compression="gzip")

    if h5_out is not None:
        h5_out.close()

    return {
        "val_u_mse": float(np.mean(u_mses)) if u_mses else 0.0,
        "val_persist_u_mse": float(np.mean(persist_u_mses)) if persist_u_mses else 0.0,
        "val_v_mse": float(np.mean(v_mses)) if v_mses else 0.0,
        "val_coarse_tumor_mae": float(np.mean(vol_maes)) if vol_maes else 0.0,
        "num_eval_intervals": len(u_mses),
    }


def train_phase_c(
    config_path: str,
    latent_features_path: str = "outputs/latent_decomposition.h5",
    decoder_checkpoint: str = "outputs/checkpoints/phase_b_vae.pt",
    output_path: str = "outputs/counterfactual_results.h5",
    checkpoint_dir: str = "outputs/checkpoints",
    epochs: Optional[int] = None,
    domain_override: Optional[str] = None,
    destroy_dist: bool = True,
):
    """Train coupled PDE + Systemic NJDE on real longitudinal trajectories (split==0)."""
    rank, world_size, local_rank = setup_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r") as f:
        phased_cfg = json.load(f)
    pc_cfg = phased_cfg["phase_c"]
    cluster_cfg = phased_cfg.get("cluster", {})
    domain = domain_override or phased_cfg["domain"]

    num_epochs = epochs or pc_cfg["training"]["epochs"]
    lr = min(float(pc_cfg["training"]["lr"]), 3e-4)
    batch_size = pc_cfg["training"]["batch_size"]
    grad_accum = max(1, pc_cfg["training"]["gradient_accumulation_steps"])

    train_ds = LatentTrajectoryDataset(latent_features_path, min_visits=2, split_filter=(0,))
    if len(train_ds) == 0:
        raise RuntimeError(f"No multi-visit training (split=0) trajectories found in {latent_features_path}")
    val_ds = LatentTrajectoryDataset(latent_features_path, min_visits=2, split_filter=(1, 2))

    eff_bs = min(batch_size, max(1, len(train_ds) // max(world_size, 1)))
    sampler = DistributedSampler(train_ds, rank=rank, num_replicas=world_size, shuffle=True) if world_size > 1 else None
    n_workers = min(8, max(1, (os.cpu_count() or 4) // max(world_size, 1)))

    loader = DataLoader(
        train_ds,
        batch_size=eff_bs,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=n_workers,
        pin_memory=True,
        persistent_workers=(n_workers > 0),
        prefetch_factor=2 if n_workers > 0 else None,
        collate_fn=_trajectory_collate_fn,
        worker_init_fn=_worker_init_fn,
        drop_last=len(train_ds) >= eff_bs * max(world_size, 1),
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(16, max(1, len(val_ds))), shuffle=False, num_workers=2, collate_fn=_trajectory_collate_fn
    ) if len(val_ds) > 0 else None

    solver = ContinuousDiscreteJumpSolver(domain=domain, dt_cfl_days=max(14.0, float(pc_cfg["pde"].get("dt_days_cfl", 7.0)))).to(device)
    if dist.is_initialized():
        solver.wrap_for_cluster()

    masked_loss = MaskedLeaveOneOutLoss(lambda_phys=0.2).to(device)
    effective_lr = min(lr * (max(world_size, 1) ** 0.5) * grad_accum, 5e-4)
    optimizer = torch.optim.AdamW(solver.parameters(), lr=effective_lr, weight_decay=pc_cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs), eta_min=effective_lr * 0.05)

    if is_main:
        logger.info(
            f"Phase C: domain={domain}, train_trajs={len(train_ds)}, val_trajs={len(val_ds)}, "
            f"epochs={num_epochs}, lr={effective_lr:.2e}"
        )

    best_val_u = float("inf")
    best_metrics = {}
    best_solver_state = None
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "phase_c_njde.pt"

    for epoch in range(num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        solver.train()
        epoch_loss, n_batches = 0.0, 0
        t0 = time.time()

        for batch in loader:
            u_d = batch["u_d"].to(device, non_blocking=True)
            v_sys = batch["v_sys"].to(device, non_blocking=True)
            seg_c = batch["seg_coarse"].to(device, non_blocking=True)
            phi = batch["phi"].to(device, non_blocking=True)
            t_days = batch["t_days"].to(device, non_blocking=True)
            ood_flags = batch["ood_flags"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            batch_loss_val = 0.0
            n_patients_valid = 0
            b_size = u_d.size(0)

            for b in range(b_size):
                n_vis = int(mask[b].sum().item())
                if n_vis < 2:
                    continue

                # Run ODE/PDE in FP32 for exact finite-difference numerical stability (grid is tiny 24x28x20)
                traj = _forward_patient_trajectory(
                    solver, u_d[b, 0:1].float(), v_sys[b, 0:1].float(), phi[b:b+1].float(),
                    t_days[b, :n_vis], batch["schedules"][b], device
                )

                patient_loss = torch.tensor(0.0, device=device)
                n_steps_b = 0
                for k in range(1, n_vis):
                    tk = float(t_days[b, k].item())
                    if tk <= 0.0 or tk not in traj:
                        continue
                    u_pred, v_pred = traj[tk]
                    u_gt = u_d[b, k:k+1].float()
                    v_gt = v_sys[b, k:k+1].float()
                    mask_u = phi[b:b+1].float().clamp(min=0.1)
                    mask_v = torch.ones_like(v_gt)
                    phys_reg = F.smooth_l1_loss(torch.clamp(u_pred[:, 0:2], 0.0, 2.0), seg_c[b, k:k+1].float())

                    step_loss, _ = masked_loss(
                        u_d_pred=u_pred, u_d_gt=u_gt, mask_u=mask_u,
                        v_sys_pred=v_pred, v_sys_gt=v_gt, mask_v=mask_v,
                        ood_flags=ood_flags[b, k:k+1], phys_regularizer=phys_reg,
                    )
                    patient_loss = patient_loss + step_loss
                    n_steps_b += 1

                if n_steps_b > 0:
                    norm_loss = (patient_loss / n_steps_b) / max(1, b_size)
                    norm_loss.backward()
                    batch_loss_val += float((patient_loss / n_steps_b).item())
                    n_patients_valid += 1

            # Synchronize parameter gradients uniformly across ranks regardless of
            # variable per-rank RK4 steps or conditional jump-MLP execution.
            if dist.is_initialized():
                for param in solver.parameters():
                    if not param.requires_grad:
                        continue
                    g = param.grad if param.grad is not None else torch.zeros_like(param.data)
                    dist.all_reduce(g, op=dist.ReduceOp.AVG)
                    param.grad = g

            if n_patients_valid > 0 or dist.is_initialized():
                nn.utils.clip_grad_norm_(solver.parameters(), max_norm=1.0)
                optimizer.step()
                if n_patients_valid > 0:
                    epoch_loss += batch_loss_val / n_patients_valid
                    n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        if is_main and (epoch % max(1, num_epochs // 5) == 0 or epoch == num_epochs - 1):
            val_msg = ""
            if val_loader is not None:
                val_m = evaluate_phase_c(solver, val_loader, device)
                val_msg = (
                    f" | val_u_mse={val_m['val_u_mse']:.5f} (persist={val_m['val_persist_u_mse']:.5f})"
                    f" val_vol_mae={val_m['val_coarse_tumor_mae']:.2f}"
                )
                if val_m["val_u_mse"] <= best_val_u:
                    best_val_u = val_m["val_u_mse"]
                    best_metrics = dict(val_m, epoch=epoch + 1, train_loss=avg_loss)
                    best_solver_state = {k: v.detach().cpu().clone() for k, v in solver.state_dict().items()}
            logger.info(f"  Epoch {epoch+1}/{num_epochs}: train_loss={avg_loss:.5f}{val_msg} ({elapsed:.1f}s)")

    if is_main:
        if best_solver_state is not None:
            solver.load_state_dict(best_solver_state, strict=True)
            logger.info(f"  Restored best Phase C checkpoint from epoch {best_metrics.get('epoch')} (val_u_mse={best_val_u:.5f})")
        raw_state = solver.state_dict()
        torch.save({
            "spatial_pde_state": getattr(solver.spatial_pde, "module", solver.spatial_pde).state_dict(),
            "systemic_ode_state": getattr(solver.systemic_ode, "module", solver.systemic_ode).state_dict(),
            "solver_state": raw_state,
            "domain": domain,
            "config": pc_cfg,
            "metrics": best_metrics,
        }, str(ckpt_path))
        if val_loader is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            final_eval = evaluate_phase_c(solver, val_loader, device, export_h5_path=output_path)
            best_metrics.update(final_eval)
        with open(str(ckpt_dir / "phase_c_metrics.json"), "w") as mf:
            json.dump({"domain": domain, "train_trajectories": len(train_ds), "val_trajectories": len(val_ds), **best_metrics}, mf, indent=2)
        logger.info(f"  Phase C checkpoint saved -> {ckpt_path}")

    if destroy_dist and dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Phase C: PDE-NJDE Longitudinal Dynamics")
    parser.add_argument("--config", type=str, default="configs/phased_pipeline.json")
    parser.add_argument("--latent-features", type=str, default="outputs/latent_decomposition.h5")
    parser.add_argument("--decoder-checkpoint", type=str, default="outputs/checkpoints/phase_b_vae.pt")
    parser.add_argument("--output", type=str, default="outputs/counterfactual_results.h5")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--domain", type=str, default=None, choices=["gbm", "breast"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    train_phase_c(
        config_path=args.config,
        latent_features_path=args.latent_features,
        decoder_checkpoint=args.decoder_checkpoint,
        output_path=args.output,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        domain_override=args.domain,
    )


if __name__ == "__main__":
    main()
