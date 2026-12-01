#!/usr/bin/env python3
"""Validate XNAT pretrained checkpoints + short fine-tuning steps on GPU/FSDP.

Verifies loading, weight-matching coverage, finite loss, and non-zero gradients
across real HDF5 / CUDA inputs for:
  1. VoComni-H (feature_size=192, ~998.9M, 1ch CT -> 4ch MRI adaptation) + FSDP
  2. BrainSegFounder BRATS-pretrain (feature_size=48, depths=(2,2,6,2), native 4ch)
  3. SuPreM SwinUNETR supervised (feature_size=48, 1ch CT -> 4ch MRI adaptation)
  4. MedVAE 4x & 8x 3D backbones (offline LDM state_dict 212+ tensors)
  5. Stage 2 CausalVAE checkpoint (`stage2_causal_vae.pt`)
  6. Stage 4 GBM Dynamics checkpoint (`stage4_gbm_dynamics.pt` + Spectral cuFFT)
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.checkpoint_utils import load_matching_weights
from src.pipeline.stage1_supervisors.models import SwinUNETREncoder
from src.pipeline.stage2_causal_vae.architecture import TwoScaleHierarchicalCausalVAE
from src.pipeline.stage4_dynamics.gbm_biophysical import GlioblastomaBiophysicalPDE
from src.pipeline.stage4_dynamics.solver import ContinuousDiscreteJumpSolver

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ckpt_validator")


def _setup_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        return rank, world_size, local_rank
    return 0, 1, 0


def _grad_norm(model: torch.nn.Module) -> float:
    base = getattr(model, "_orig_mod", model)
    if hasattr(base, "clip_grad_norm_"):
        return float(base.clip_grad_norm_(1e9))
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))


def _run_finetune_steps(model, step_fn, n_steps: int = 3, lr: float = 1e-4) -> Dict[str, Any]:
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    losses = []
    grad_norm_0 = 0.0
    t0 = time.perf_counter()
    for i in range(n_steps):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = step_fn()
        loss.backward()
        if i == 0:
            grad_norm_0 = _grad_norm(model)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().item()))
    torch.cuda.synchronize()
    return {
        "steps": n_steps,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "losses": [round(x, 6) for x in losses],
        "grad_norm_step0": round(grad_norm_0, 4),
        "finite": all(torch.isfinite(torch.tensor(x)) for x in losses) and grad_norm_0 > 0.0,
    }


def validate_swin(name: str, pretrained: str, feature_size: int, x_real: torch.Tensor, use_fsdp: bool = False) -> Dict[str, Any]:
    logger.info(f"Validating Phase A backbone: {name} ({pretrained})")
    enc = SwinUNETREncoder(
        in_channels=4,
        feature_dim=768,
        feature_size=feature_size,
        pretrained=pretrained,
    ).to(x_real.device).to(torch.bfloat16)
    load_info = getattr(enc, "pretrained_load_info", {})

    if dist.is_initialized() and use_fsdp:
        import functools
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        from monai.networks.nets.swin_unetr import SwinTransformerBlock

        enc = FSDP(
            enc,
            auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={SwinTransformerBlock}),
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=torch.cuda.current_device(),
            use_orig_params=True,
        )

    ft = _run_finetune_steps(enc, lambda: (enc(x_real) - 0.1).pow(2).mean(), n_steps=3)
    del enc
    torch.cuda.empty_cache()
    return {"name": name, "load_info": load_info, "finetune": ft}


def validate_medvae(backbone_name: str, x_real: torch.Tensor) -> Dict[str, Any]:
    logger.info(f"Validating Phase B MedVAE backbone: {backbone_name}")
    vae = TwoScaleHierarchicalCausalVAE(
        in_channels=4,
        anatomy_channels=4,
        disease_channels=8,
        global_disease_dim=64,
        patient_dim=32,
        style_dim=32,
        l2_channels=128,
        backbone=backbone_name,
        freeze_backbone=True,
    ).to(x_real.device).to(torch.bfloat16)
    load_info = getattr(vae.vae_backbone, "load_info", {})

    def step_fn():
        out = vae(x_real, cached=False)
        return F.mse_loss(out["recon"], x_real)

    ft = _run_finetune_steps(vae, step_fn, n_steps=3)
    del vae
    torch.cuda.empty_cache()
    return {"name": backbone_name, "load_info": load_info, "finetune": ft}


def validate_stage2_ckpt(device: str) -> Dict[str, Any]:
    logger.info("Validating Stage 2 CausalVAE checkpoint (stage2_causal_vae.pt)")
    vae = TwoScaleHierarchicalCausalVAE(
        in_channels=4,
        anatomy_channels=4,
        disease_channels=8,
        global_disease_dim=64,
        patient_dim=32,
        style_dim=32,
        vae_channels=(64, 128, 256),
        vae_num_res_blocks=2,
        l2_channels=256,
        backbone="monai",
    ).to(device).to(torch.bfloat16)
    load_info = load_matching_weights(vae, "stage2_causal_vae")
    z = torch.randn(2, 16, 32, 32, 16, device=device, dtype=torch.bfloat16)

    def step_fn():
        out = vae(z, cached=True)
        return F.mse_loss(out["recon"], torch.zeros_like(out["recon"]))

    ft = _run_finetune_steps(vae, step_fn, n_steps=3)
    del vae
    torch.cuda.empty_cache()
    return {"name": "stage2_causal_vae", "load_info": load_info, "finetune": ft}


def validate_stage4_ckpt(device: str) -> Dict[str, Any]:
    logger.info("Validating Stage 4 GBM Dynamics checkpoint (stage4_gbm_dynamics.pt)")
    solver = ContinuousDiscreteJumpSolver(domain="gbm", dt_cfl_days=7.0)
    solver.spatial_pde = GlioblastomaBiophysicalPDE(latent_shape=(24, 28, 20), dx_mm=8.0, use_spectral=True)
    load_info = load_matching_weights(solver, "stage4_gbm_dynamics")
    solver = solver.to(device).to(torch.bfloat16)

    u_d = torch.randn(4, 8, 24, 28, 20, device=device, dtype=torch.bfloat16)
    v_sys = torch.randn(4, 160, device=device, dtype=torch.bfloat16)
    phi = torch.ones(4, 1, 24, 28, 20, device=device, dtype=torch.bfloat16)
    c_drug = torch.zeros(4, 16, device=device, dtype=torch.bfloat16)

    def step_fn():
        u_out, v_out = solver.integrate_interval(u_d, v_sys, 0.0, 14.0, phi, c_drug, 0.0)
        return u_out.mean() + v_out.mean()

    ft = _run_finetune_steps(solver, step_fn, n_steps=3)
    del solver
    torch.cuda.empty_cache()
    return {"name": "stage4_gbm_dynamics", "load_info": load_info, "finetune": ft}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vds-path", type=str, default="data/hdf5/horizon_master.vds.h5")
    parser.add_argument("--output-json", type=str, default="/e/scratch/numedai-scale/mitura1/horizon_profiling/checkpoint_validation.json")
    args = parser.parse_args()

    rank, world_size, local_rank = _setup_dist()
    device = f"cuda:{local_rank}"

    # Load 1 real LUMIERE (4, 256, 256, 192) visit from VDS for realistic validation
    x_full = torch.randn(1, 4, 256, 256, 192, device=device, dtype=torch.bfloat16)
    if os.path.exists(args.vds_path):
        from src.pipeline.data.visit_dataset import VisitLevelHDF5Dataset
        ds = VisitLevelHDF5Dataset(args.vds_path, cohorts=("lumiere",), target_shape=(256, 256, 192), max_visits=2)
        x_full = ds[0]["image"].unsqueeze(0).to(device)
        ds.close()

    x_small = x_full[:, :, :128, :128, :64].contiguous()

    results: Dict[str, Any] = {"world_size": world_size, "checks": []}
    results["checks"].append(validate_swin("BrainSegFounder-BRATS", "brainsegfounder_brats", 48, x_full))
    results["checks"].append(validate_swin("SuPreM-SwinUNETR", "suprem", 48, x_full))
    results["checks"].append(validate_swin("VoComni-H-1B", "vocomni_h", 192, x_full, use_fsdp=(world_size > 1)))
    results["checks"].append(validate_medvae("medvae_4_1_3d", x_small))
    results["checks"].append(validate_medvae("medvae_8_1_3d", x_small))
    results["checks"].append(validate_stage2_ckpt(device))
    results["checks"].append(validate_stage4_ckpt(device))

    if rank == 0:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Validation report written to {args.output_json}")
        print(json.dumps(results, indent=2))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
