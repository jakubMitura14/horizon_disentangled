"""Checkpoint loading and shape-safe adaptation helpers for Phases A, B, C."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def resolve_checkpoint_path(name_or_path: str) -> str:
    """Resolve preset names or relative paths against `models/` and `horizon_data/models/`."""
    presets = {
        "stage1_gbm": "models/checkpoints/stage1_gbm_supervisor.pt",
        "stage1_gbm_supervisor": "models/checkpoints/stage1_gbm_supervisor.pt",
        "stage1_gbm_real": "models/checkpoints/stage1_gbm_real.pt",
        "stage1_breast_real": "models/checkpoints/stage1_breast_real.pt",
        "stage2_causal_vae": "models/checkpoints/stage2_causal_vae.pt",
        "stage2_vae_real": "models/checkpoints/stage2_vae_real.pt",
        "stage4_gbm": "models/checkpoints/stage4_gbm_dynamics.pt",
        "stage4_gbm_dynamics": "models/checkpoints/stage4_gbm_dynamics.pt",
        "stage4_gbm_real": "models/checkpoints/stage4_gbm_real.pt",
        "stage4_breast_real": "models/checkpoints/stage4_breast_real.pt",
        "medvae_4x_3d": "models/MedVAE/model_weights/vae_4x_1c_3D.ckpt",
        "medvae_8x_3d": "models/MedVAE/model_weights/vae_8x_1c_3D.ckpt",
    }
    candidate = presets.get(name_or_path.lower(), name_or_path)
    if os.path.exists(candidate):
        return candidate
    for base in (
        "/e/project1/numedai-scale/mitura1/horizon_data",
        "/e/project1/numedai-scale/mitura1/horizon_disentangled",
        "/e/project1/numedai-scale/mitura1/horizon_disentangled/repr",
    ):
        alt = os.path.join(base, candidate)
        if os.path.exists(alt):
            return alt
    return candidate


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """Extract tensor state_dict from Stage 1/2/4 or PyTorch Lightning checkpoints."""
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(ckpt)}")
    for key in ("vae_state", "model_state", "solver_state", "state_dict", "net", "model"):
        val = ckpt.get(key)
        if isinstance(val, dict):
            return val
    return {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}


def load_matching_weights(
    model: nn.Module,
    name_or_path: str,
    prefixes: tuple = ("module.", "vae.", "model.", "solver."),
) -> Dict[str, Any]:
    """Load all shape-matching parameters from a checkpoint into `model` safely."""
    path = resolve_checkpoint_path(name_or_path)
    if not os.path.exists(path):
        logger.warning(f"Checkpoint not found: {path}")
        return {"path": path, "loaded": 0, "total_target": len(model.state_dict()), "exists": False}

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = extract_state_dict(ckpt)
    target_sd = model.state_dict()

    matched: Dict[str, torch.Tensor] = {}
    skipped_shape = 0
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        clean_k = k
        for pfx in prefixes:
            if clean_k.startswith(pfx):
                clean_k = clean_k[len(pfx):]
        if clean_k in target_sd:
            if v.shape == target_sd[clean_k].shape:
                matched[clean_k] = v
            else:
                skipped_shape += 1

    missing, unexpected = model.load_state_dict(matched, strict=False)
    info = {
        "path": path,
        "exists": True,
        "loaded": len(matched),
        "total_target": len(target_sd),
        "skipped_shape": skipped_shape,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }
    logger.info(
        f"Loaded checkpoint {Path(path).name}: matched={info['loaded']}/{info['total_target']}, "
        f"skipped_shape={skipped_shape}, missing={info['missing']}"
    )
    return info
