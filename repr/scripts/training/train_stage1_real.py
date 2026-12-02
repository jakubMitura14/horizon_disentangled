"""Real Stage 1 Training & Held-Out Clinical Validation (DIOR + LogisticHazard + SurvRNC + pCR)."""

import os
import json
import time
import argparse
import logging

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from src.pipeline.config import PipelineConfig
from src.pipeline.data.dataset import worker_init_fn
from src.pipeline.stage1_supervisors.trainer import Stage1Trainer
from src.pipeline.stage1_supervisors.real_dataset import Stage1ImagingVisitDataset, evaluate_stage1

logger = logging.getLogger("train_stage1_real")


def run_stage1_training(
    config: PipelineConfig,
    domain: str = "gbm",
    epochs: int = 20,
    pretrained: str = None,
    vds_path: str = None,
    destroy_dist: bool = True,
) -> dict:
    """Train Stage 1 on split == 0 real MRI volumes and evaluate held-out split == 1/2."""
    config.stage1.num_epochs = epochs
    config.stage1.warmup_epochs = min(3, max(1, epochs // 4))
    os.makedirs(config.data.checkpoints_dir, exist_ok=True)

    resolved_vds = vds_path or config.data.master_vds_path
    trainer = Stage1Trainer(config, domain=domain)
    if pretrained:
        raw_m = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        raw_m = getattr(raw_m, "_orig_mod", raw_m)
        if hasattr(raw_m, "visual_encoder") and hasattr(raw_m.visual_encoder, "load_pretrained_weights"):
            raw_m.visual_encoder.load_pretrained_weights(pretrained)

    train_ds = Stage1ImagingVisitDataset(
        vds_path=resolved_vds, domain=domain, split=0,
        brain_shape=config.data.brain_spatial_shape, breast_shape=config.data.breast_spatial_shape,
    )
    val_ds = Stage1ImagingVisitDataset(
        vds_path=resolved_vds, domain=domain, split=1,
        brain_shape=config.data.brain_spatial_shape, breast_shape=config.data.breast_spatial_shape,
    )
    test_ds = Stage1ImagingVisitDataset(
        vds_path=resolved_vds, domain=domain, split=2,
        brain_shape=config.data.brain_spatial_shape, breast_shape=config.data.breast_spatial_shape,
    )
    if len(train_ds) == 0:
        raise RuntimeError(f"No Stage 1 training imaging patients for domain={domain} in {resolved_vds}")

    bs = min(config.stage1.batch_size, max(2, len(train_ds) // max(1, trainer.world_size)))
    train_loader, sampler = trainer.make_dataloader(train_ds, batch_size=bs, shuffle=True)
    if len(train_loader) == 0:
        train_loader = DataLoader(
            train_ds, batch_size=min(bs, len(train_ds)), sampler=sampler,
            shuffle=(sampler is None), num_workers=2, worker_init_fn=worker_init_fn,
        )
    val_loader = DataLoader(val_ds, batch_size=min(bs, max(1, len(val_ds))), shuffle=False, num_workers=2, worker_init_fn=worker_init_fn) if len(val_ds) > 0 else None
    test_loader = DataLoader(test_ds, batch_size=min(bs, max(1, len(test_ds))), shuffle=False, num_workers=2, worker_init_fn=worker_init_fn) if len(test_ds) > 0 else None

    if trainer.is_main:
        logger.info(f"Stage 1 [{domain}] train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, world={trainer.world_size}")

    best_score, best_val_metrics = -1e9, {}
    best_model_state = None
    ckpt_path = os.path.join(config.data.checkpoints_dir, f"stage1_{domain}_supervisor.pt")

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        losses = []
        n_b = len(train_loader)
        for step, batch in enumerate(train_loader):
            is_last = ((step + 1) % trainer.grad_accum_steps == 0) or (step + 1 == n_b)
            m = trainer.train_step(batch, is_last_accum_step=is_last)
            losses.append(m["loss_total"])
        trainer.scheduler.step()

        avg_loss = float(np.mean(losses)) if losses else 0.0
        if trainer.is_main and (epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1):
            val_m = evaluate_stage1(trainer.model, val_loader, trainer.device) if val_loader is not None else {}
            score = val_m.get("pcr_auroc", val_m.get("c_index", -avg_loss))
            if score >= best_score:
                best_score = score
                best_val_metrics = dict(val_m, epoch=epoch + 1, train_loss=avg_loss)
                raw_m = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
                raw_m = getattr(raw_m, "_orig_mod", raw_m)
                best_model_state = {k: v.detach().cpu().clone() for k, v in raw_m.state_dict().items()}
            logger.info(f"  Epoch {epoch+1}/{epochs} loss={avg_loss:.4f} val={val_m} ({time.time()-t0:.1f}s)")

    if trainer.is_main and best_model_state is not None:
        raw_m = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        raw_m = getattr(raw_m, "_orig_mod", raw_m)
        raw_m.load_state_dict(best_model_state, strict=True)
    trainer.save_checkpoint(ckpt_path)

    test_m = {}
    if trainer.is_main:
        test_m = evaluate_stage1(trainer.model, test_loader, trainer.device) if test_loader is not None else {}
        logger.info(f"Stage 1 [{domain}] HELD-OUT TEST METRICS: {test_m}")
        out_json = os.path.join(config.data.checkpoints_dir, f"stage1_{domain}_metrics.json")
        with open(out_json, "w") as jf:
            json.dump({"domain": domain, "train_n": len(train_ds), "val_n": len(val_ds), "test_n": len(test_ds), "best_val": best_val_metrics, "held_out_test": test_m}, jf, indent=2)

    if destroy_dist and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return {"checkpoint": ckpt_path, "best_val": best_val_metrics, "held_out_test": test_m}


def main():
    parser = argparse.ArgumentParser(description="Real Stage 1 Supervisor Training + Evaluation")
    parser.add_argument("--domain", type=str, default="gbm", choices=["gbm", "breast"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--vds-path", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    config = PipelineConfig()
    config.stage1.lr = args.lr
    config.stage1.batch_size = args.batch_size
    config.data.checkpoints_dir = args.checkpoint_dir
    if args.no_compile:
        config.hardware.use_compile = False

    run_stage1_training(
        config=config, domain=args.domain, epochs=args.epochs,
        pretrained=args.pretrained, vds_path=args.vds_path, destroy_dist=True,
    )


if __name__ == "__main__":
    main()
