"""Production Full Training Driver (Zero-Mock End-to-End 5-Stage Pipeline).

Launches real HDF5-backed Stage 1 -> Phase A -> Phase B + Stage 3 OOD -> Phase C ->
Held-Out Stage 5 Digital-Twin Evaluation via `PipelineOrchestrator`.
"""

import argparse
import os
import torch.distributed as dist

from src.pipeline.config import PipelineConfig
from src.pipeline.orchestrator import PipelineOrchestrator


def main():
    parser = argparse.ArgumentParser(description="Horizon Disentangled - Real End-to-End Training")
    parser.add_argument("--domain", default="gbm", choices=["gbm", "breast"])
    parser.add_argument("--stage1-epochs", type=int, default=20)
    parser.add_argument("--stage2-epochs", type=int, default=40)
    parser.add_argument("--stage4-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--artifacts-dir", type=str, default="outputs")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig()
    cfg.stage1.batch_size = args.batch_size
    cfg.data.checkpoints_dir = args.checkpoint_dir
    cfg.data.artifacts_dir = args.artifacts_dir
    if args.no_compile:
        cfg.hardware.use_compile = False

    orch = PipelineOrchestrator(cfg)
    results = orch.run_all(
        domain=args.domain,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage4_epochs=args.stage4_epochs,
    )
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        print(f"End-to-end {args.domain} run finished in {results['total_elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
