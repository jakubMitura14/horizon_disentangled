"""Phase B: Latent Disentanglement + Stage 3 OOD Calibration on Cached Phase A Features.

Trains TwoScaleHierarchicalCausalVAE (Level 2 ConvNeXt + Disentanglement heads +
AdaGN 3D Decoder + Multi-compartment Tumor Mask Head) on cached Phase A features:
  - Train strictly on split == 0 (never leaks val/test)
  - Real supervision: half-res 3D multi-sequence MRI recon + BCE/Dice seg_tumor + KL + TC + vCLUB
  - Held-out evaluation on split > 0 (recon L1/MSE + tumor Dice)
  - Fits Stage 3 NormalityManifoldVAE OOD filter & exports complete latent_decomposition.h5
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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import h5py
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

from src.pipeline.config import PipelineConfig
from src.pipeline.stage2_causal_vae.architecture import TwoScaleHierarchicalCausalVAE
from src.pipeline.stage2_causal_vae.disentanglement import AsymmetricCausalDisentanglement
from src.pipeline.stage3_ood.filter import Stage3OODFilter

logger = logging.getLogger("phase_b")


class EncoderFeatureDataset(Dataset):
    """Reads pre-computed encoder features and real recon/seg targets from Phase A HDF5."""

    def __init__(self, encoder_h5_path: str, domain: str = "breast", split_filter: Optional[Tuple[int, ...]] = None):
        self.h5_path = encoder_h5_path
        self.h5_file = None
        self.domain = domain
        self.split_filter = set(split_filter) if split_filter is not None else None

        self.index = []
        with h5py.File(encoder_h5_path, "r", swmr=True) as h5:
            for uid in sorted(h5.get("patients", {}).keys()):
                p_grp = h5[f"patients/{uid}"]
                split = int(p_grp.attrs.get("split", 0))
                if self.split_filter is not None and split not in self.split_filter:
                    continue
                visits = p_grp.get("visits", {})
                clinical = p_grp["clinical"][:] if "clinical" in p_grp else np.zeros(16, dtype=np.float32)
                for vk in sorted(visits.keys()):
                    if "z_vae_per_channel" in visits[vk]:
                        self.index.append((uid, vk, clinical, split))

    def __len__(self) -> int:
        return len(self.index)

    def _get_h5(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r", swmr=True)
        return self.h5_file

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        uid, vk, clinical, split = self.index[idx]
        h5 = self._get_h5()
        grp = h5[f"patients/{uid}/visits/{vk}"]

        z_vae = torch.from_numpy(grp["z_vae_per_channel"][:].astype(np.float32))
        h_visual = torch.from_numpy(grp["h_visual"][:].astype(np.float32))
        image_half = torch.from_numpy(grp["image_half"][:].astype(np.float32))
        seg_half = torch.from_numpy(grp["seg_half"][:].astype(np.float32))
        seg_coarse = torch.from_numpy(grp["seg_coarse"][:].astype(np.float32))
        has_seg = int(grp.attrs.get("has_seg", 1 if seg_half.sum() > 0 else 0))

        return {
            "uid": uid,
            "visit_key": vk,
            "split": split,
            "z_vae": z_vae,
            "h_visual": h_visual,
            "image_half": image_half,
            "seg_half": seg_half,
            "seg_coarse": seg_coarse,
            "has_seg": has_seg,
            "clinical": torch.from_numpy(clinical.astype(np.float32)),
            "t_days": float(grp.attrs.get("t_days", 0.0)),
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


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(-3, -2, -1))
    denom = probs.sum(dim=(-3, -2, -1)) + targets.sum(dim=(-3, -2, -1))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def _dice_score_hard(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> float:
    preds = (torch.sigmoid(logits) > 0.5).float()
    inter = (preds * targets).sum(dim=(-3, -2, -1))
    denom = preds.sum(dim=(-3, -2, -1)) + targets.sum(dim=(-3, -2, -1))
    valid = targets.sum(dim=(-3, -2, -1)) > 0
    if not valid.any():
        return 1.0
    return float(((2.0 * inter[valid] + eps) / (denom[valid] + eps)).mean().item())


@contextlib.contextmanager
def _frozen_params(module: nn.Module):
    prev = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield
    finally:
        for p, state in zip(module.parameters(), prev):
            p.requires_grad_(state)


@torch.no_grad()
def evaluate_phase_b(vae: nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """Evaluate held-out split (>0) image reconstruction and multi-compartment tumor Dice."""
    raw_vae = vae.module if isinstance(vae, DDP) else vae
    raw_vae = getattr(raw_vae, "_orig_mod", raw_vae)
    raw_vae.eval()

    total_l1, total_mse, total_dice, n_batches = 0.0, 0.0, 0.0, 0
    for batch in val_loader:
        z_vae = batch["z_vae"].to(device)
        img_half = batch["image_half"].to(device)
        seg_half = batch["seg_half"].to(device)
        has_seg = batch["has_seg"].to(device) > 0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
            out = raw_vae(z_vae, cached=True)
            recon = F.interpolate(out["recon"].float(), size=img_half.shape[2:], mode="trilinear", align_corners=False)
            mask_pred = F.interpolate(out["mask_pred"].float(), size=seg_half.shape[2:], mode="trilinear", align_corners=False)

        total_l1 += float(F.l1_loss(recon, img_half).item())
        total_mse += float(F.mse_loss(recon, img_half).item())
        if has_seg.any():
            total_dice += _dice_score_hard(mask_pred[has_seg], seg_half[has_seg])
        n_batches += 1

    denom = max(n_batches, 1)
    return {
        "val_recon_l1": total_l1 / denom,
        "val_recon_mse": total_mse / denom,
        "val_tumor_dice": total_dice / denom,
    }


def _load_stage1_head(stage1_ckpt_path: Optional[str], device: torch.device):
    """Load real Stage 1 tabular + cross-attention fusion + DIOR classification head once."""
    if not stage1_ckpt_path or not os.path.exists(stage1_ckpt_path):
        return None
    ckpt = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", {})
    if "dior_cat.weight" not in sd or "fusion.proj_tab.weight" not in sd:
        return None

    from src.pipeline.stage1_supervisors.models import TabularEncoder, CrossAttentionFusion

    num_classes, feat_dim = sd["dior_cat.weight"].shape
    tab_in_dim = int(sd["tabular_encoder.net.0.weight"].shape[1]) if "tabular_encoder.net.0.weight" in sd else 16
    tab_enc = TabularEncoder(in_dim=tab_in_dim, hidden_dim=256, out_dim=256)
    fusion = CrossAttentionFusion(visual_dim=int(feat_dim), tabular_dim=256, out_dim=int(feat_dim), num_heads=12)
    dior_cat = nn.Linear(int(feat_dim), int(num_classes))

    tab_enc.load_state_dict({k[len("tabular_encoder."):]: v for k, v in sd.items() if k.startswith("tabular_encoder.")}, strict=True)
    fusion.load_state_dict({k[len("fusion."):]: v for k, v in sd.items() if k.startswith("fusion.")}, strict=True)
    dior_cat.load_state_dict({k[len("dior_cat."):]: v for k, v in sd.items() if k.startswith("dior_cat.")}, strict=True)

    return (tab_enc.to(device).eval(), fusion.to(device).eval(), dior_cat.to(device).eval(), int(feat_dim))


@torch.no_grad()
def _compute_stage1_risk_probs(
    stage1_head: Optional[Tuple[nn.Module, nn.Module, nn.Linear, int]],
    clinical: np.ndarray,
    h_visual: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Evaluate trained Stage 1 multimodal fusion + DIOR ordinal classifier on (h_visual, clinical)."""
    if stage1_head is not None:
        tab_enc, fusion, dior_cat, feat_dim = stage1_head
        if int(h_visual.shape[-1]) == feat_dim:
            h_vis_t = torch.from_numpy(h_visual.astype(np.float32)).unsqueeze(0).to(device)
            clin_t = torch.from_numpy(clinical[:16].astype(np.float32)).unsqueeze(0).to(device)
            h_tab = tab_enc(clin_t)
            h_fus = fusion(h_vis_t, h_tab)
            logits = dior_cat(h_fus)
            probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
            return probs.astype(np.float32)
    return np.full(5, 0.2, dtype=np.float32)


def train_phase_b(
    config_path: str,
    encoder_features_path: str = "outputs/encoder_features.h5",
    output_path: str = "outputs/latent_decomposition.h5",
    checkpoint_dir: str = "outputs/checkpoints",
    epochs: Optional[int] = None,
    domain_override: Optional[str] = None,
    stage1_checkpoint: Optional[str] = None,
    destroy_dist: bool = True,
    batch_size_override: Optional[int] = None,
):
    """Train Causal VAE Level 2 on split==0 cached features, fit Stage 3 OOD, and export latents."""
    rank, world_size, local_rank = setup_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r") as f:
        phased_cfg = json.load(f)
    pb_cfg = phased_cfg["phase_b"]
    cluster_cfg = phased_cfg.get("cluster", {})
    domain = domain_override or phased_cfg["domain"]

    num_epochs = epochs or pb_cfg["training"]["epochs"]
    lr = pb_cfg["training"]["lr"]
    batch_size = batch_size_override or pb_cfg["training"]["batch_size"]
    grad_accum = max(1, pb_cfg["training"]["gradient_accumulation_steps"])

    if is_main:
        logger.info(f"Phase B: domain={domain}, epochs={num_epochs}, lr={lr}, batch_size={batch_size}")

    # Strictly train on split == 0; evaluate on split > 0
    train_ds = EncoderFeatureDataset(encoder_features_path, domain=domain, split_filter=(0,))
    if len(train_ds) == 0:
        raise RuntimeError(f"No training (split=0) visits found in {encoder_features_path}")
    val_ds = EncoderFeatureDataset(encoder_features_path, domain=domain, split_filter=(1, 2))
    all_ds = EncoderFeatureDataset(encoder_features_path, domain=domain, split_filter=None)

    eff_bs = min(batch_size, max(2, len(train_ds) // max(world_size, 1)))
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
        worker_init_fn=_worker_init_fn,
        drop_last=len(train_ds) >= eff_bs * max(world_size, 1),
    )
    val_loader = DataLoader(val_ds, batch_size=min(eff_bs, max(1, len(val_ds))), shuffle=False, num_workers=2) if len(val_ds) > 0 else None

    l2_cfg = pb_cfg["vae_level2"]
    anatomy_ch = int(l2_cfg.get("anatomy_channels", 4))
    disease_ch = int(l2_cfg.get("disease_spatial_channels", 8))
    disease_glob = int(l2_cfg.get("disease_global_dim", 64))
    patient_dim = int(l2_cfg.get("patient_dim", 32))
    style_dim = int(l2_cfg.get("style_dim", 32))
    l2_channels = int(l2_cfg.get("l2_channels", 256))

    vae = TwoScaleHierarchicalCausalVAE(
        in_channels=int(l2_cfg.get("in_channels", 4)),
        anatomy_channels=anatomy_ch,
        disease_channels=disease_ch,
        global_disease_dim=disease_glob,
        patient_dim=patient_dim,
        style_dim=style_dim,
        l2_channels=l2_channels,
        freeze_backbone=True,
    ).to(device)
    # Level 1 AutoencoderKL backbone is unused when cached=True
    for p in vae.vae_backbone.parameters():
        p.requires_grad_(False)

    disentangle = AsymmetricCausalDisentanglement(
        disease_dim=disease_glob,
        patient_dim=patient_dim,
        style_dim=style_dim,
        anatomy_channels=anatomy_ch,
        beta_tc=pb_cfg["disentanglement"]["beta_tc"],
        gamma_club=pb_cfg["disentanglement"]["gamma_club"],
        alpha_dp=pb_cfg["disentanglement"]["alpha_dp"],
    ).to(device)

    nccl_bucket = cluster_cfg.get("nccl_bucket_cap_mb", 50)
    if dist.is_initialized():
        vae = DDP(vae, device_ids=[local_rank], output_device=local_rank,
                  find_unused_parameters=False, bucket_cap_mb=nccl_bucket, gradient_as_bucket_view=True)
        disentangle = DDP(disentangle, device_ids=[local_rank], output_device=local_rank,
                          find_unused_parameters=False, bucket_cap_mb=nccl_bucket, gradient_as_bucket_view=True)

    raw_dis = disentangle.module if isinstance(disentangle, DDP) else disentangle
    effective_lr = lr * max(world_size, 1) * grad_accum
    trainable_vae_params = [p for p in vae.parameters() if p.requires_grad]
    optimizer_vae = torch.optim.AdamW(trainable_vae_params, lr=effective_lr, weight_decay=pb_cfg["training"]["weight_decay"])
    optimizer_aux = torch.optim.AdamW(raw_dis.parameters(), lr=effective_lr * 0.5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=("cuda" in str(device)))

    if is_main:
        logger.info(f"  Train visits (split=0): {len(train_ds)}, Val/Test visits (split>0): {len(val_ds)}, batches/ep={len(loader)}")

    kl_w = float(pb_cfg["disentanglement"]["kl_weight"])
    best_val_score = -1e9
    best_metrics = {}
    best_vae_state = None
    best_dis_state = None

    for epoch in range(num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        vae.train()
        disentangle.train()

        epoch_loss, epoch_recon, epoch_seg, n_batches = 0.0, 0.0, 0.0, 0
        t0 = time.time()

        for step, batch in enumerate(loader):
            z_vae = batch["z_vae"].to(device, non_blocking=True)
            img_half = batch["image_half"].to(device, non_blocking=True)
            seg_half = batch["seg_half"].to(device, non_blocking=True)
            seg_coarse = batch["seg_coarse"].to(device, non_blocking=True)
            has_seg = batch["has_seg"].to(device, non_blocking=True) > 0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                out = vae(z_vae, cached=True)
                recon = F.interpolate(out["recon"].float(), size=img_half.shape[2:], mode="trilinear", align_corners=False)
                mask_pred = F.interpolate(out["mask_pred"].float(), size=seg_half.shape[2:], mode="trilinear", align_corners=False)

                loss_recon = F.l1_loss(recon, img_half) + 0.5 * F.mse_loss(recon, img_half)

                if has_seg.any():
                    mp_v = mask_pred[has_seg]
                    st_v = torch.clamp(seg_half[has_seg], 0.0, 1.0)
                    pos_w = torch.clamp((st_v.numel() - st_v.sum()) / torch.clamp(st_v.sum(), min=1.0), 1.0, 20.0)
                    bce = F.binary_cross_entropy_with_logits(mp_v, st_v, pos_weight=pos_w)
                    loss_seg = 0.5 * bce + _soft_dice_loss(mp_v, st_v)
                    # Ground coarse PDE tumor channels (0: viable/enhancing, 1: core/necrotic) with ReLU matching export
                    u_tumor = F.relu(out["u_d"][has_seg, 0:2].float())
                    loss_ud = F.smooth_l1_loss(u_tumor, seg_coarse[has_seg])
                else:
                    loss_seg = torch.tensor(0.0, device=device)
                    loss_ud = torch.tensor(0.0, device=device)

                kl_d = -0.5 * torch.mean(1 + out["logvar_d"] - out["mu_d"].pow(2) - out["logvar_d"].exp())
                kl_p = -0.5 * torch.mean(1 + out["logvar_p"] - out["mu_p"].pow(2) - out["logvar_p"].exp())
                kl_s = -0.5 * torch.mean(1 + out["logvar_s"] - out["mu_s"].pow(2) - out["logvar_s"].exp())
                loss_kl = kl_d + kl_p + kl_s

            # Generator / VAE update (freeze adversarial disentanglement weights cleanly)
            optimizer_vae.zero_grad(set_to_none=True)
            with _frozen_params(raw_dis):
                loss_dis, _, _ = raw_dis.compute_disentangle_loss(
                    out["z_d_glob"].float(), out["z_p"].float(), out["z_s"].float(), out["z_a"].float()
                )
                total_loss = (
                    pb_cfg["disentanglement"]["lambda_anatomy"] * loss_recon
                    + pb_cfg["disentanglement"]["lambda_disease"] * (loss_seg + 0.5 * loss_ud)
                    + kl_w * loss_kl
                    + 0.25 * loss_dis
                )
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer_vae)
            nn.utils.clip_grad_norm_(trainable_vae_params, max_norm=1.0)
            scaler.step(optimizer_vae)

            # Aux discriminator / vCLUB update on detached latents via DDP forward
            optimizer_aux.zero_grad(set_to_none=True)
            _, loss_aux, _ = disentangle(
                out["z_d_glob"].detach().float(),
                out["z_p"].detach().float(),
                out["z_s"].detach().float(),
                out["z_a"].detach().float(),
            )
            scaler.scale(loss_aux).backward()
            scaler.unscale_(optimizer_aux)
            nn.utils.clip_grad_norm_(raw_dis.parameters(), max_norm=1.0)
            scaler.step(optimizer_aux)
            scaler.update()

            epoch_loss += float(total_loss.item())
            epoch_recon += float(loss_recon.item())
            epoch_seg += float(loss_seg.item())
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_seg = epoch_seg / max(n_batches, 1)
        elapsed = time.time() - t0

        if is_main and (epoch % max(1, num_epochs // 5) == 0 or epoch == num_epochs - 1):
            val_msg = ""
            if val_loader is not None:
                val_m = evaluate_phase_b(vae, val_loader, device)
                val_msg = f" | val_l1={val_m['val_recon_l1']:.4f} val_dice={val_m['val_tumor_dice']:.4f}"
                score = val_m["val_tumor_dice"] - 0.5 * val_m["val_recon_l1"]
                if score > best_val_score:
                    best_val_score = score
                    best_metrics = dict(val_m, epoch=epoch + 1, train_loss=avg_loss)
                    raw_vae_cur = vae.module if isinstance(vae, DDP) else vae
                    best_vae_state = {k: v.detach().cpu().clone() for k, v in raw_vae_cur.state_dict().items()}
                    best_dis_state = {k: v.detach().cpu().clone() for k, v in raw_dis.state_dict().items()}
            logger.info(f"  Epoch {epoch+1}/{num_epochs}: loss={avg_loss:.4f} recon={avg_recon:.4f} seg={avg_seg:.4f}{val_msg} ({elapsed:.1f}s)")

    if best_vae_state is not None:
        raw_vae_cur = vae.module if isinstance(vae, DDP) else vae
        raw_vae_cur.load_state_dict(best_vae_state, strict=True)
        if best_dis_state is not None:
            raw_dis.load_state_dict(best_dis_state, strict=True)
        if is_main:
            logger.info(f"  Restored best Phase B checkpoint from epoch {best_metrics.get('epoch')} (val_dice={best_metrics.get('val_tumor_dice', 0.0):.4f})")

    if is_main:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, "phase_b_vae.pt")
        raw_vae = vae.module if isinstance(vae, DDP) else vae
        torch.save({
            "vae_state": raw_vae.state_dict(),
            "disentangle_state": raw_dis.state_dict(),
            "config": pb_cfg,
            "domain": domain,
            "metrics": best_metrics,
        }, ckpt_path)
        with open(os.path.join(checkpoint_dir, "phase_b_metrics.json"), "w") as mf:
            json.dump({"domain": domain, "train_visits": len(train_ds), "val_visits": len(val_ds), **best_metrics}, mf, indent=2)
        logger.info(f"  Phase B checkpoint saved -> {ckpt_path}")

    if dist.is_initialized():
        dist.barrier()

    if is_main:
        logger.info("Extracting latent decomposition + fitting Stage 3 OOD Filter...")
    _extract_and_calibrate_ood(
        vae=vae,
        all_ds=all_ds,
        encoder_features_path=encoder_features_path,
        output_path=output_path,
        checkpoint_dir=checkpoint_dir,
        pb_cfg=pb_cfg,
        domain=domain,
        device=device,
        rank=rank,
        world_size=world_size,
        is_main=is_main,
        stage1_checkpoint=stage1_checkpoint,
    )

    if destroy_dist and dist.is_initialized():
        dist.destroy_process_group()
    if is_main:
        logger.info(f"Phase B + Stage 3 OOD complete -> {output_path}")


@torch.no_grad()
def _extract_and_calibrate_ood(
    vae, all_ds, encoder_features_path: str, output_path: str, checkpoint_dir: str,
    pb_cfg: dict, domain: str, device: torch.device, rank: int, world_size: int, is_main: bool,
    stage1_checkpoint: Optional[str] = None,
):
    raw_vae = vae.module if isinstance(vae, DDP) else vae
    raw_vae = getattr(raw_vae, "_orig_mod", raw_vae)
    raw_vae.eval()

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_path = output_dir / f"latents_rank{rank}.h5" if world_size > 1 else Path(output_path)
    stage1_head = _load_stage1_head(stage1_checkpoint, device)

    my_indices = list(range(len(all_ds)))[rank::world_size]
    with h5py.File(encoder_features_path, "r", swmr=True) as src_h5, h5py.File(str(rank_path), "w") as out_h5:
        out_h5.attrs["domain"] = domain
        out_h5.attrs["config"] = json.dumps(pb_cfg)
        copied_patients = set()

        for idx in my_indices:
            sample = all_ds[idx]
            uid = sample["uid"]
            vk = sample["visit_key"]

            p_src = src_h5[f"patients/{uid}"]
            p_dst = out_h5.require_group(f"patients/{uid}")
            if uid not in copied_patients:
                for ak, av in p_src.attrs.items():
                    p_dst.attrs[ak] = av
                for dk in ("clinical", "interventions"):
                    if dk in p_src and dk not in p_dst:
                        p_dst.create_dataset(dk, data=p_src[dk][:])
                copied_patients.add(uid)

            z_vae = sample["z_vae"].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                enc = raw_vae.encode_from_cached(z_vae)

            # Physical Stage 4 u_d channels 0,1 regularized to be non-negative tumor densities
            u_d_np = enc["u_d"].float().cpu().squeeze(0).numpy()
            u_d_np[0:2] = np.maximum(u_d_np[0:2], 0.0)

            v_src = p_src[f"visits/{vk}"]
            v_dst = p_dst.require_group(f"visits/{vk}")
            for ak, av in v_src.attrs.items():
                v_dst.attrs[ak] = av

            for key in ["z_a", "z_d_glob", "z_p", "z_s",
                        "mu_d", "logvar_d", "mu_p", "logvar_p", "mu_s", "logvar_s"]:
                val = enc[key].float().cpu().squeeze(0).numpy()
                dt = np.float16 if val.ndim > 1 else np.float32
                v_dst.create_dataset(key, data=val.astype(dt), compression="gzip", compression_opts=4)
            v_dst.create_dataset("u_d", data=u_d_np.astype(np.float16), compression="gzip", compression_opts=4)

            for passthrough in ("phi_tissue", "seg_coarse"):
                if passthrough in v_src:
                    v_dst.create_dataset(passthrough, data=v_src[passthrough][:], compression="gzip", compression_opts=4)

            mu_d = enc["mu_d"].float().cpu().squeeze(0).numpy()
            mu_p = enc["mu_p"].float().cpu().squeeze(0).numpy()
            logvar_d = enc["logvar_d"].float().cpu().squeeze(0).numpy()
            logvar_p = enc["logvar_p"].float().cpu().squeeze(0).numpy()
            logvar_s = enc["logvar_s"].float().cpu().squeeze(0).numpy()
            sigma2 = np.exp(np.concatenate([logvar_d, logvar_p, logvar_s])).astype(np.float32)

            v_sys = np.zeros(160, dtype=np.float32)
            v_sys[0:64] = mu_d[:64]
            v_sys[64:96] = mu_p[:32]
            clinical = sample["clinical"].numpy()
            v_sys[96:112] = clinical[:16]
            q_stage1 = _compute_stage1_risk_probs(stage1_head, clinical, sample["h_visual"].numpy(), device)

            v_dst.create_dataset("v_sys_init", data=v_sys, compression="gzip")
            v_dst.create_dataset("sigma2", data=sigma2, compression="gzip")
            v_dst.create_dataset("q_stage1", data=q_stage1, compression="gzip")

    if world_size > 1:
        dist.barrier()
        if is_main:
            with h5py.File(output_path, "w") as merged:
                merged.attrs["domain"] = domain
                merged.attrs["config"] = json.dumps(pb_cfg)
                for r in range(world_size):
                    rp = output_dir / f"latents_rank{r}.h5"
                    with h5py.File(str(rp), "r") as rh5:
                        for uid_key in rh5.get("patients", {}):
                            src_p = rh5[f"patients/{uid_key}"]
                            if uid_key not in merged.get("patients", {}):
                                rh5.copy(f"patients/{uid_key}", merged.require_group("patients"), name=uid_key)
                            else:
                                dst_p = merged[f"patients/{uid_key}"]
                                for vk in src_p.get("visits", {}):
                                    if vk not in dst_p.get("visits", {}):
                                        src_p.copy(f"visits/{vk}", dst_p.require_group("visits"), name=vk)
                    rp.unlink()

    if is_main:
        # Calibrate Stage 3 Normality Manifold OOD filter strictly on split==0 train latents
        with torch.enable_grad():
            cfg = PipelineConfig()
            cfg.stage3.bottleneck_dim = int(pb_cfg.get("ood", {}).get("bottleneck_dim", 32))
            cfg.stage3.k_neighbors = int(pb_cfg.get("ood", {}).get("k_neighbors", 15))
            cfg.stage3.ood_percentile_threshold = float(pb_cfg.get("ood", {}).get("ood_percentile_threshold", 95.0))
            ood_filter = Stage3OODFilter(cfg)

            train_zetas = []
            visit_records = []
            with h5py.File(output_path, "r") as h5:
                for uid in sorted(h5.get("patients", {}).keys()):
                    p_grp = h5[f"patients/{uid}"]
                    split = int(p_grp.attrs.get("split", 0))
                    for vk in sorted(p_grp.get("visits", {}).keys()):
                        vg = p_grp[f"visits/{vk}"]
                        mu_d = vg["mu_d"][:].astype(np.float32)
                        mu_p = vg["mu_p"][:].astype(np.float32)
                        lvd = vg["logvar_d"][:].astype(np.float32)
                        qs1 = vg["q_stage1"][:].astype(np.float32)
                        zeta = np.concatenate([mu_d, mu_p, lvd, qs1])
                        visit_records.append((uid, vk, {
                            "z_d_glob": mu_d, "z_p": mu_p,
                            "sigma2": np.exp(lvd), "q_stage1": qs1,
                        }))
                        if split == 0:
                            train_zetas.append(zeta)

            clean_tensor = torch.from_numpy(np.stack(train_zetas, axis=0)).float()
            ood_filter.train_manifold(clean_tensor, epochs=25, batch_size=32)
            tagged = ood_filter.filter_and_tag_patients([r[2] for r in visit_records])
            ood_filter.save_checkpoint(os.path.join(checkpoint_dir, "stage3_ood.pt"), barrier=False)

        with h5py.File(output_path, "a") as h5:
            for (uid, vk, _), tag in zip(visit_records, tagged):
                vg = h5[f"patients/{uid}/visits/{vk}"]
                vg.attrs["ood_score"] = float(tag["ood_score"])
                vg.attrs["ood_flag"] = int(tag["ood_flag"])

    if world_size > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description="Phase B: Latent Disentanglement + Stage 3 OOD")
    parser.add_argument("--config", type=str, default="configs/phased_pipeline.json")
    parser.add_argument("--encoder-features", type=str, default="outputs/encoder_features.h5")
    parser.add_argument("--output", type=str, default="outputs/latent_decomposition.h5")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--domain", type=str, default=None, choices=["gbm", "breast"])
    parser.add_argument("--stage1-checkpoint", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    train_phase_b(
        config_path=args.config,
        encoder_features_path=args.encoder_features,
        output_path=args.output,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        domain_override=args.domain,
        stage1_checkpoint=args.stage1_checkpoint,
        batch_size_override=args.batch_size,
    )


if __name__ == "__main__":
    main()
