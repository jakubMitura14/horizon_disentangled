"""Stage 5 — Counterfactual Trajectory Simulator.

Simulates "what-if" patient trajectories under candidate clinical
interventions by running the Stage 4 continuous-discrete jump solver
with alternative event schedules. Optionally decodes warped anatomy
back to 3D imaging volumes via the Stage 2 VAE decoder.

Key classes:
    CounterfactualSimulator: Runs candidate regimen trajectories and
        returns tumor volume curves and optional decoded 3D volumes.

Example:
    >>> sim = CounterfactualSimulator(domain='gbm', solver=solver, vae=vae)
    >>> result = sim.simulate_regimen(u_d_0, v_sys_0, z_a_0, z_s_ref, schedule)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple
from src.pipeline.stage4_dynamics.solver import ContinuousDiscreteJumpSolver
from src.pipeline.stage2_causal_vae.architecture import TwoScaleHierarchicalCausalVAE
from src.pipeline.stage5_synthesis_reporting.spatial_warper import AnatomicalSpatialWarper

class CounterfactualSimulator(nn.Module):
    """
    Simulates counterfactual patient trajectories under candidate clinical interventions,
    warping baseline anatomy and generating 3D imaging and volumetric curves.
    """
    def __init__(
        self,
        domain: str = "gbm",
        solver: Optional[ContinuousDiscreteJumpSolver] = None,
        vae: Optional[TwoScaleHierarchicalCausalVAE] = None
    ):
        super().__init__()
        self.domain = domain
        self.solver = solver if solver is not None else ContinuousDiscreteJumpSolver(domain=domain)
        self.vae = vae
        self.warper = AnatomicalSpatialWarper()

    @torch.no_grad()
    def _estimate_darcy_displacement(
        self,
        u_t: torch.Tensor,
        target_spatial: Tuple[int, ...],
        dt_days: float,
    ) -> torch.Tensor:
        """Estimate smooth 3D anatomical displacement (B, 3, D, H, W) from Darcy pressure gradient."""
        B = u_t.size(0)
        device = u_t.device
        pde = getattr(self.solver.spatial_pde, "module", self.solver.spatial_pde)
        total_tumor = torch.clamp(u_t[:, 0:1] + u_t[:, 1:2], min=0.0)
        if hasattr(pde, "solve_screened_darcy_pressure") and dt_days > 0.0:
            _, (v_z, v_y, v_x) = pde.solve_screened_darcy_pressure(total_tumor)
            dx = float(getattr(pde, "dx", 8.0))
            vel_coarse = torch.cat([v_z, v_y, v_x], dim=1) * (dt_days / max(dx, 1.0))
            vel_full = F.interpolate(
                vel_coarse, size=target_spatial, mode="trilinear", align_corners=True
            )
            return torch.clamp(vel_full, -4.0, 4.0)
        return torch.zeros((B, 3, *target_spatial), device=device, dtype=u_t.dtype)

    @torch.no_grad()
    def simulate_regimen(
        self,
        u_d_0: torch.Tensor,                      # (B, 8, D, H, W)
        v_sys_0: torch.Tensor,                    # (B, 160)
        z_a_0: torch.Tensor,                      # (B, C_a, D_A, H_A, W_A)
        z_s_ref: torch.Tensor,                    # (B, 32)
        candidate_schedule: List[Dict[str, Any]],
        horizon_days: float = 180.0,
        eval_interval_days: float = 30.0,
        phi_mask: Optional[torch.Tensor] = None,
        decode_3d: bool = True,
    ) -> Dict[str, Any]:
        """Simulates counterfactual trajectory and optionally decodes 3D anatomical volumes."""
        eval_times = [float(x) for x in torch.arange(0.0, horizon_days + 1e-4, eval_interval_days).tolist()]
        if float(horizon_days) not in eval_times:
            eval_times.append(float(horizon_days))

        phi = phi_mask if phi_mask is not None else torch.ones_like(u_d_0[:, 0:1])
        traj = self.solver.forward_trajectory(
            u_d_0=u_d_0,
            v_sys_0=v_sys_0,
            phi_mask=phi,
            event_schedule=candidate_schedule,
            eval_timestamps=eval_times,
        )

        timestamps = sorted(traj.keys())
        tumor_vols: List[float] = []
        tumor_vols_batch: List[torch.Tensor] = []
        decoded_vols: Dict[float, torch.Tensor] = {}

        for t in timestamps:
            u_t, v_t = traj[t]
            if self.domain == "gbm":
                # Channel 0 (viable tumor) + Channel 1 (necrotic tumor)
                tumor_field = torch.clamp(u_t[:, 0:1] + u_t[:, 1:2], min=0.0)
            else:
                # Breast Fast-Slow PDE: Channel 0 is tumor cellularity u_c; Channel 1 is K_trans
                tumor_field = torch.clamp(u_t[:, 0:1], min=0.0)
            per_sample_vol = tumor_field.sum(dim=(-4, -3, -2, -1))
            tumor_vols_batch.append(per_sample_vol.detach().cpu())
            tumor_vols.append(float(per_sample_vol.mean().item()))

            if decode_3d and self.vae is not None and (t == 0.0 or t == timestamps[-1]):
                # Decode mean state across MC draws to avoid O(M * D * H * W) full-res 3D allocation
                u_dec = u_t.mean(dim=0, keepdim=True) if u_t.size(0) > 1 else u_t
                za_dec = z_a_0[0:1] if z_a_0.size(0) > 1 else z_a_0
                zs_dec = z_s_ref.mean(dim=0, keepdim=True) if z_s_ref.size(0) > 1 else z_s_ref
                disp = self._estimate_darcy_displacement(u_dec, za_dec.shape[2:], float(t))
                warped_za = self.warper(za_dec, disp)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=za_dec.is_cuda):
                    recon, _ = self.vae.decode(warped_za, u_dec, zs_dec)
                decoded_vols[t] = recon.float().detach().cpu()

        return {
            "timestamps": timestamps,
            "tumor_volumes": tumor_vols,
            "tumor_volumes_per_sample": torch.stack(tumor_vols_batch, dim=0),
            "traj_states": traj,
            "decoded_volumes": decoded_vols,
            "final_u_d": traj[timestamps[-1]][0].detach().cpu(),
            "final_v_sys": traj[timestamps[-1]][1].detach().cpu(),
        }
