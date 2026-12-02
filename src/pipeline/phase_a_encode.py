"""Phase A: Pretrained Encoder Feature & Ground-Truth Target Extraction -> HDF5.

Runs frozen pretrained encoders (SwinUNETR + MedVAE) on all raw 3D MRI volumes
and stores cached L1 latents + global visual embeddings alongside real imaging
and segmentation ground-truth targets (downsampled image, seg_tumor, tissue phi
mask, split, and clinical/intervention metadata) for zero-mock downstream Phases B & C.

DDP-aware: shards patients across GPUs, writes per-rank HDF5, and merges on rank 0.
"""

import os
import json
import argparse
import logging
import torch
import torch.nn.functional as F
import torch.distributed as dist
import h5py
import numpy as np
from pathlib import Path
from typing import Optional

from src.pipeline.config import PipelineConfig
from src.pipeline.stage1_supervisors.models import SwinUNETREncoder
from src.pipeline.stage2_causal_vae.medvae_backbone import MedVAEBackbone
from src.pipeline.data.dataset import MultimodalOncologyDataset

logger = logging.getLogger("phase_a")


def setup_distributed():
    """Initialize DDP if running under torchrun/SLURM."""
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


def _downsample_seg_and_phi(
    img: torch.Tensor, mask: Optional[torch.Tensor], coarse_size: tuple
) -> tuple:
    """Compute half-res image target, half-res/coarse tumor mask, and coarse tissue phi."""
    half_size = tuple(max(1, s // 2) for s in img.shape[2:])
    image_half = F.interpolate(img.float(), size=half_size, mode="trilinear", align_corners=False)

    # Non-background tissue support on coarse PDE grid Omega_L
    tissue_full = (img.float().abs().amax(dim=1, keepdim=True) > 1e-3).float()
    phi_tissue = (F.interpolate(tissue_full, size=coarse_size, mode="trilinear", align_corners=False) > 0.25).to(torch.uint8)

    has_seg = (mask is not None) and bool((mask > 0.5).any().item())
    if has_seg:
        m = (mask > 0.5).float()
        if m.dim() == 4:
            m = m.unsqueeze(0)
        if m.shape[1] == 1:
            m = m.repeat(1, 2, 1, 1, 1)
        elif m.shape[1] > 2:
            m = m[:, :2]
        # Union across compartments avoids double-counting 2-channel tumor masks
        tumor_vol_vox = float((m.amax(dim=1) > 0.5).sum().item())
        seg_half = (F.interpolate(m, size=half_size, mode="nearest") > 0.5).to(torch.uint8)
        seg_coarse = torch.clamp(F.interpolate(m, size=coarse_size, mode="area"), 0.0, 1.0)
    else:
        tumor_vol_vox = 0.0
        seg_half = torch.zeros((1, 2, *half_size), dtype=torch.uint8)
        seg_coarse = torch.zeros((1, 2, *coarse_size), dtype=torch.float32)

    return image_half, seg_half, seg_coarse, phi_tissue, has_seg, tumor_vol_vox


@torch.no_grad()
def encode_all_patients(
    config_path: str,
    output_path: str = "outputs/encoder_features.h5",
    domain_override: Optional[str] = None,
    visual_override: Optional[str] = None,
    vds_path: Optional[str] = None,
    cohort_override: Optional[str] = None,
    max_patients: Optional[int] = None,
    destroy_dist: bool = True,
):
    """Forward-pass all patient 3D MRI visits through frozen encoders and store real targets."""
    rank, world_size, local_rank = setup_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r") as f:
        phased_cfg = json.load(f)

    pa_cfg = phased_cfg["phase_a"]
    domain = domain_override or phased_cfg["domain"]
    vis_cfg = pa_cfg["encoders"]["visual_encoder"]
    vae_cfg = pa_cfg["encoders"]["vae_encoder"]
    default_vis = "brainsegfounder_brats" if domain == "gbm" and domain_override else vis_cfg["selected"]
    selected_visual = visual_override or default_vis
    selected_vae = vae_cfg["selected"]
    vis_opts = vis_cfg["options"][selected_visual]
    vae_opts = vae_cfg["options"][selected_vae]

    dtype = getattr(torch, pa_cfg.get("dtype", "bfloat16")) if torch.cuda.is_available() else torch.float32
    comp_lvl = int(pa_cfg.get("compression_level", 4))

    if is_main:
        logger.info(
            f"Phase A: domain={domain}, visual={selected_visual}, vae={selected_vae}, "
            f"dtype={dtype}, world_size={world_size}"
        )

    visual_encoder = SwinUNETREncoder(
        in_channels=4,
        feature_dim=vis_opts["feature_dim"],
        feature_size=vis_opts["feature_size"],
        depths=tuple(vis_opts["depths"]),
        pretrained=selected_visual,
    ).to(device, dtype=dtype).eval()
    for p in visual_encoder.parameters():
        p.requires_grad = False

    medvae = MedVAEBackbone(
        model_name=selected_vae,
        target_latent_channels=vae_opts["latent_channels"],
        freeze_backbone=True,
    )
    if torch.cuda.is_available():
        medvae = medvae.to(device=device, dtype=dtype, memory_format=torch.channels_last_3d).eval()
    else:
        medvae = medvae.to(device=device, dtype=dtype).eval()
    for p in medvae.parameters():
        p.requires_grad = False

    pipeline_cfg = PipelineConfig()
    resolved_vds = vds_path or pipeline_cfg.data.master_vds_path
    dataset = MultimodalOncologyDataset(
        vds_path=resolved_vds,
        domain=domain,
        cohort=cohort_override,
        load_images=True,
        brain_shape=pipeline_cfg.data.brain_spatial_shape,
        breast_shape=pipeline_cfg.data.breast_spatial_shape,
        max_patients=max_patients,
    )

    my_indices = list(range(len(dataset)))[rank::world_size]
    if is_main:
        logger.info(f"Phase A dataset ({resolved_vds}): {len(dataset)} patients indexed")

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_path = output_dir / f"encoder_features_rank{rank}.h5" if world_size > 1 else Path(output_path)

    n_encoded, n_skipped_visits, n_skipped_patients = 0, 0, 0

    with h5py.File(str(rank_path), "w") as out_h5:
        out_h5.attrs["encoder_visual"] = selected_visual
        out_h5.attrs["encoder_vae"] = selected_vae
        out_h5.attrs["feature_dim"] = int(vis_opts["feature_dim"])
        out_h5.attrs["domain"] = domain
        out_h5.attrs["rank"] = rank

        for idx in my_indices:
            try:
                sample = dataset[idx]
            except KeyError:
                n_skipped_patients += 1
                continue

            img_visits = [v for v in sample["visits"] if v.get("has_image") and v.get("image") is not None]
            if not img_visits:
                n_skipped_patients += 1
                continue

            uid = sample["uid"]
            p_grp = out_h5.require_group(f"patients/{uid}")
            p_grp.attrs["domain"] = sample["domain"]
            p_grp.attrs["cohort"] = sample["cohort"]
            p_grp.attrs["split"] = int(sample.get("split", 0))
            p_grp.attrs["pcr"] = int(sample.get("pcr", -1))
            p_grp.attrs["event"] = int(sample.get("event", 0))
            p_grp.attrs["os_weeks"] = float(sample.get("os_weeks", -1.0))

            if "clinical" in sample:
                p_grp.create_dataset("clinical", data=sample["clinical"].numpy().astype(np.float32), compression="gzip")

            ivs = sample.get("interventions", [])
            if len(ivs) > 0:
                p_grp.create_dataset("interventions", data=np.asarray(ivs))

            for visit in sample["visits"]:
                if not visit.get("has_image") or visit.get("image") is None:
                    n_skipped_visits += 1
                    continue

                img_cpu = visit["image"].unsqueeze(0)  # (1, 4, D, H, W)
                img = img_cpu.to(device, dtype=dtype)
                if img.is_cuda:
                    img = img.to(memory_format=torch.channels_last_3d)
                vk = visit["key"]

                h_visual = visual_encoder(img)
                z_channels = [medvae.encode_stage_2_inputs(img[:, c : c + 1]).half().cpu() for c in range(img.shape[1])]
                z_vae = torch.cat(z_channels, dim=1)  # (1, 16, D/4, H/4, W/4)

                # Derive exact L2 coarse shape from D/4 -> D/8
                coarse_size = tuple(max(1, s // 2) for s in z_vae.shape[2:])
                img_half, seg_half, seg_coarse, phi_tissue, has_seg, tumor_vol_vox = _downsample_seg_and_phi(
                    img_cpu, visit.get("mask"), coarse_size
                )

                v_grp = out_h5.require_group(f"patients/{uid}/visits/{vk}")
                v_grp.create_dataset("h_visual", data=h_visual.cpu().to(torch.float16).squeeze(0).numpy(), compression="gzip", compression_opts=comp_lvl)
                v_grp.create_dataset("z_vae_per_channel", data=z_vae.squeeze(0).numpy().astype(np.float16), compression="gzip", compression_opts=comp_lvl)
                v_grp.create_dataset("image_half", data=img_half.squeeze(0).numpy().astype(np.float16), compression="gzip", compression_opts=comp_lvl)
                v_grp.create_dataset("seg_half", data=seg_half.squeeze(0).numpy().astype(np.uint8), compression="gzip", compression_opts=comp_lvl)
                v_grp.create_dataset("seg_coarse", data=seg_coarse.squeeze(0).numpy().astype(np.float16), compression="gzip", compression_opts=comp_lvl)
                v_grp.create_dataset("phi_tissue", data=phi_tissue.squeeze(0).numpy().astype(np.uint8), compression="gzip", compression_opts=comp_lvl)

                v_grp.attrs["t_days"] = float(visit.get("t_days", 0.0))
                v_grp.attrs["rano_ordinal"] = int(visit.get("rano_ordinal", -2))
                v_grp.attrs["is_postop_jump"] = int(visit.get("is_postop_jump", 0))
                v_grp.attrs["has_seg"] = int(has_seg)
                v_grp.attrs["tumor_vol_vox"] = tumor_vol_vox
                v_grp.attrs["domain"] = domain
                n_encoded += 1

    dataset.close()
    logger.info(f"Rank {rank}: encoded {n_encoded} image visits, skipped {n_skipped_visits} visits / {n_skipped_patients} patients")

    if world_size > 1:
        dist.barrier()
        if is_main:
            logger.info("Merging Phase A rank HDF5 files...")
            with h5py.File(output_path, "w") as merged:
                merged.attrs["encoder_visual"] = selected_visual
                merged.attrs["encoder_vae"] = selected_vae
                merged.attrs["feature_dim"] = int(vis_opts["feature_dim"])
                merged.attrs["domain"] = domain
                merged.attrs["world_size"] = world_size
                for r in range(world_size):
                    rp = output_dir / f"encoder_features_rank{r}.h5"
                    with h5py.File(str(rp), "r") as rank_h5:
                        for uid_key in rank_h5.get("patients", {}):
                            rank_h5.copy(f"patients/{uid_key}", merged.require_group("patients"), name=uid_key)
                    rp.unlink()
            logger.info(f"Phase A complete -> {output_path}")
        dist.barrier()
    else:
        logger.info(f"Phase A complete -> {output_path}")

    if destroy_dist and dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Phase A: Encoder Feature & Target Extraction")
    parser.add_argument("--config", type=str, default="configs/phased_pipeline.json")
    parser.add_argument("--output", type=str, default="outputs/encoder_features.h5")
    parser.add_argument("--domain", type=str, default=None, choices=["gbm", "breast"])
    parser.add_argument("--visual-encoder", type=str, default=None)
    parser.add_argument("--vds-path", type=str, default=None)
    parser.add_argument("--cohort", type=str, default=None)
    parser.add_argument("--max-patients", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    encode_all_patients(
        config_path=args.config,
        output_path=args.output,
        domain_override=args.domain,
        visual_override=args.visual_encoder,
        vds_path=args.vds_path,
        cohort_override=args.cohort,
        max_patients=args.max_patients,
    )


if __name__ == "__main__":
    main()
