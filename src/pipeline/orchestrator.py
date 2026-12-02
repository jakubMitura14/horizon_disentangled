"""Master Orchestrator for the Real 5-Stage Horizon Disentangled Pipeline.

Executes all stages exclusively on real HDF5 oncology data (`horizon_master.vds.h5`)
with zero synthetic batches or mock targets:
  Stage 1 -> Real DIOR/Survival/pCR Supervisor (`run_stage1_training`)
  Stage 2 & 3 -> Real Phase A feature extraction + Phase B Causal VAE + Stage 3 OOD
  Stage 4 -> Real Phase C PDE-NJDE longitudinal trajectory training
  Stage 5 -> Real Held-Out Digital-Twin Evaluation + Counterfactual Ranking + Clinical Reporting
"""

import os
import sys
import time
import json
import logging
import torch
import torch.distributed as dist
from typing import Dict, Any, Optional

from src.pipeline.config import PipelineConfig
from src.pipeline.phase_a_encode import encode_all_patients
from src.pipeline.phase_b_latents import train_phase_b
from src.pipeline.phase_c_dynamics import train_phase_c
from src.pipeline.stage5_synthesis_reporting.eu_ai_act_logger import EUAIActAuditLogger

logger = logging.getLogger("horizon_pipeline")


class PipelineOrchestrator:
    """Real end-to-end 5-stage orchestrator across JUPITER/cluster GPUs."""

    def __init__(self, config: Optional[PipelineConfig] = None, phased_config_path: str = "configs/phased_pipeline.json"):
        self.config = config or PipelineConfig()
        self.phased_config_path = phased_config_path
        self.device = torch.device(self.config.hardware.device)
        os.makedirs(self.config.data.checkpoints_dir, exist_ok=True)
        os.makedirs(self.config.data.artifacts_dir, exist_ok=True)
        self.audit_logger = EUAIActAuditLogger(log_dir=os.path.join(self.config.data.artifacts_dir, "eu_ai_act_audit"))
        self._setup_logging()

    def _setup_logging(self):
        is_main = not (dist.is_initialized() and dist.get_rank() != 0)
        level = logging.INFO if is_main else logging.WARNING
        handlers = [logging.StreamHandler(sys.stdout)]
        if is_main:
            handlers.append(logging.FileHandler(os.path.join(self.config.data.artifacts_dir, "pipeline.log"), mode="a"))
        logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", handlers=handlers)

    def _paths(self, domain: str) -> Dict[str, str]:
        art = self.config.data.artifacts_dir
        ckpt = self.config.data.checkpoints_dir
        return {
            "enc_h5": os.path.join(art, f"encoder_features_{domain}.h5"),
            "lat_h5": os.path.join(art, f"latent_decomposition_{domain}.h5"),
            "cf_h5": os.path.join(art, f"counterfactual_results_{domain}.h5"),
            "s1_ckpt": os.path.join(ckpt, f"stage1_{domain}_supervisor.pt"),
            "s2_ckpt": os.path.join(ckpt, "phase_b_vae.pt"),
            "s3_ckpt": os.path.join(ckpt, "stage3_ood.pt"),
            "s4_ckpt": os.path.join(ckpt, "phase_c_njde.pt"),
        }

    def run_stage1(self, domain: str = "gbm", num_epochs: int = 20, pretrained: Optional[str] = None) -> Dict[str, Any]:
        from scripts.training.train_stage1_real import run_stage1_training
        t0 = time.time()
        default_pre = pretrained or ("brainsegfounder_brats" if domain == "gbm" else "suprem")
        res = run_stage1_training(
            config=self.config, domain=domain, epochs=num_epochs,
            pretrained=default_pre, vds_path=self.config.data.master_vds_path, destroy_dist=False,
        )
        return {"stage": 1, "domain": domain, "elapsed_seconds": time.time() - t0, **res}

    def run_stage2(self, domain: str = "gbm", num_epochs: int = 40) -> Dict[str, Any]:
        t0 = time.time()
        p = self._paths(domain)
        if not os.path.exists(p["enc_h5"]):
            encode_all_patients(
                config_path=self.phased_config_path, output_path=p["enc_h5"],
                domain_override=domain, vds_path=self.config.data.master_vds_path, destroy_dist=False,
            )
        train_phase_b(
            config_path=self.phased_config_path,
            encoder_features_path=p["enc_h5"],
            output_path=p["lat_h5"],
            checkpoint_dir=self.config.data.checkpoints_dir,
            epochs=num_epochs,
            domain_override=domain,
            stage1_checkpoint=p["s1_ckpt"],
            destroy_dist=False,
        )
        return {"stage": 2, "domain": domain, "checkpoint": p["s2_ckpt"], "latents": p["lat_h5"], "elapsed_seconds": time.time() - t0}

    def run_stage3(self, domain: str = "gbm", num_epochs: int = 25) -> Dict[str, Any]:
        p = self._paths(domain)
        if not os.path.exists(p["s3_ckpt"]):
            return self.run_stage2(domain=domain, num_epochs=max(10, num_epochs))
        return {"stage": 3, "domain": domain, "checkpoint": p["s3_ckpt"], "note": "Calibrated on split=0 latents in Phase B"}

    def run_stage4(self, domain: str = "gbm", num_epochs: int = 40) -> Dict[str, Any]:
        t0 = time.time()
        p = self._paths(domain)
        train_phase_c(
            config_path=self.phased_config_path,
            latent_features_path=p["lat_h5"],
            decoder_checkpoint=p["s2_ckpt"],
            output_path=p["cf_h5"],
            checkpoint_dir=self.config.data.checkpoints_dir,
            epochs=num_epochs,
            domain_override=domain,
            destroy_dist=False,
        )
        return {"stage": 4, "domain": domain, "checkpoint": p["s4_ckpt"], "elapsed_seconds": time.time() - t0}

    def run_stage5(self, domain: str = "gbm") -> Dict[str, Any]:
        import subprocess
        t0 = time.time()
        p = self._paths(domain)
        if dist.is_initialized() and dist.get_rank() != 0:
            dist.barrier()
            return {"stage": 5, "domain": domain, "rank_skipped": True}

        eval_out = os.path.join(self.config.data.artifacts_dir, "evaluation")
        cmd = [
            sys.executable, "-m", "scripts.evaluation.evaluate_end_to_end",
            "--domain", domain,
            "--config", self.phased_config_path,
            "--encoder-features", p["enc_h5"],
            "--latents", p["lat_h5"],
            "--stage1-ckpt", p["s1_ckpt"],
            "--phase-b-ckpt", p["s2_ckpt"],
            "--stage3-ckpt", p["s3_ckpt"],
            "--phase-c-ckpt", p["s4_ckpt"],
            "--output-dir", eval_out,
        ]
        subprocess.run(cmd, check=True)
        summary_file = os.path.join(eval_out, f"end_to_end_eval_{domain}.json")
        with open(summary_file, "r") as sf:
            summary = json.load(sf)
        if dist.is_initialized():
            dist.barrier()
        return {"stage": 5, "domain": domain, "elapsed_seconds": time.time() - t0, "summary_path": summary_file, **summary}

    def run_all(
        self,
        domain: str = "gbm",
        stage1_epochs: int = 20,
        stage2_epochs: int = 40,
        stage3_epochs: int = 25,
        stage4_epochs: int = 40,
    ) -> Dict[str, Any]:
        t0 = time.time()
        results = {
            "stage1": self.run_stage1(domain=domain, num_epochs=stage1_epochs),
            "stage2": self.run_stage2(domain=domain, num_epochs=stage2_epochs),
            "stage3": self.run_stage3(domain=domain, num_epochs=stage3_epochs),
            "stage4": self.run_stage4(domain=domain, num_epochs=stage4_epochs),
            "stage5": self.run_stage5(domain=domain),
            "total_elapsed_seconds": time.time() - t0,
        }
        if dist.is_initialized():
            dist.destroy_process_group()
        return results

    def run_stage(self, stage: int, domain: str = "gbm", **kwargs) -> Dict[str, Any]:
        if stage == 1:
            return self.run_stage1(domain=domain, **kwargs)
        if stage == 2:
            return self.run_stage2(domain=domain, **kwargs)
        if stage == 3:
            return self.run_stage3(domain=domain, **kwargs)
        if stage == 4:
            return self.run_stage4(domain=domain, **kwargs)
        if stage == 5:
            return self.run_stage5(domain=domain, **kwargs)
        raise ValueError(f"Unknown stage: {stage}. Must be 1-5.")
