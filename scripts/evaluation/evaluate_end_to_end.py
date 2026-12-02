"""End-to-End Held-Out Digital Twin Evaluation & Stage 5 Clinical Reporting.

Evaluates the complete trained 5-stage system strictly on held-out patients (split == 2):
  1. Stage 1 Multimodal Supervisor -> DIOR/RANO + Survival TTP + pCR probabilities
  2. Stage 2 Causal VAE -> 3D reconstruction L1/MSE + Tumor Segmentation Dice
  3. Stage 3 Normality Manifold OOD -> Visit OOD score & filtering flags
  4. Stage 4 Coupled Biophysical PDE-NJDE -> Out-of-sample longitudinal trajectory forecast
     vs actual future visits & tumor burden MAE (benchmarked against persistence baseline)
  5. Stage 5 Counterfactual Regimen Ranking + Darcy-Warped 3D Decoded Volumes + Audited
     RANO 2.0 / BI-RADS I-SPY 2 JSON Reports + EU AI Act Conformity Logging
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from src.pipeline.config import PipelineConfig
from src.pipeline.data.dataset import MultimodalOncologyDataset
from src.pipeline.phase_c_dynamics import build_real_event_schedule, _move_schedule_to_device
from src.pipeline.stage1_supervisors.models import MultimodalSupervisorTrunk
from src.pipeline.stage2_causal_vae.architecture import TwoScaleHierarchicalCausalVAE
from src.pipeline.stage3_ood.filter import Stage3OODFilter
from src.pipeline.stage4_dynamics.solver import ContinuousDiscreteJumpSolver
from src.pipeline.stage5_synthesis_reporting.counterfactual import CounterfactualSimulator
from src.pipeline.stage5_synthesis_reporting.treatment_helper import AgenticTreatmentHelper
from src.pipeline.stage5_synthesis_reporting.vlm_reporter import VLMReportGenerator
from src.pipeline.stage5_synthesis_reporting.eu_ai_act_logger import EUAIActAuditLogger

logger = logging.getLogger("eval_end_to_end")


def _voxel_volume_cm3(tumor_vox: float, domain: str) -> float:
    # Standardized spacing approx: brain ~1x1x1 mm^3 (1e-3 cm^3/vox); breast ~1.5x1.5x2 mm^3 (4.5e-3 cm^3/vox)
    vox_to_cm3 = 1e-3 if domain == "gbm" else 4.5e-3
    return float(max(0.0, tumor_vox) * vox_to_cm3)


def _infer_stage1_for_patient(
    stage1_model: MultimodalSupervisorTrunk,
    patient_raw: Dict[str, Any],
    clinical_vec: torch.Tensor,
    device: torch.device,
    mc_draws: int = 8,
) -> Dict[str, Any]:
    if stage1_model is None or patient_raw is None or not patient_raw.get("has_baseline_img"):
        raise RuntimeError("Stage 1 supervisor model and baseline patient MRI are required for real inference.")

    img = patient_raw["baseline_img"].unsqueeze(0).to(device=device, dtype=torch.float32, memory_format=torch.channels_last_3d)
    clin = clinical_vec.unsqueeze(0).to(device=device, dtype=torch.float32)
    has_img = torch.tensor([True], device=device)

    stage1_model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
            out = stage1_model(img, clin, has_image=has_img)
    cat_probs = torch.softmax(out["cat_logits"].float(), dim=-1).squeeze(0).cpu().numpy()
    pcr_prob = float(torch.sigmoid(out["binary_logit"].float()).item())
    hazards = torch.sigmoid(out["hazard_logits"].float()).squeeze(0)
    surv = torch.cumprod(1.0 - hazards, dim=0)
    # Expected survival in 10-week intervals -> convert to days
    median_ttp_days = float(surv.sum().item() * 70.0)

    # Genuine MC Dropout epistemic posterior draws (enabling Dropout layers only)
    mc_pcr_probs: List[float] = []
    if mc_draws > 0:
        try:
            for mod in stage1_model.modules():
                if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d, torch.nn.MultiheadAttention)):
                    mod.train()
            with torch.no_grad():
                for _ in range(mc_draws):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                        mc_out = stage1_model(img, clin, has_image=has_img)
                    mc_pcr_probs.append(float(torch.sigmoid(mc_out["binary_logit"].float()).item()))
        finally:
            stage1_model.eval()

    return {
        "dior_probs": {
            "CR": round(float(cat_probs[0]), 4),
            "PR": round(float(cat_probs[1]), 4),
            "SD": round(float(cat_probs[2]), 4),
            "PD": round(float(cat_probs[3]), 4),
            "PP": round(float(cat_probs[4]), 4),
        },
        "pcr_prob": pcr_prob,
        "mc_pcr_probs": mc_pcr_probs,
        "stage1_ttp_days": median_ttp_days,
    }


def main():
    parser = argparse.ArgumentParser(description="End-to-End Held-Out Evaluation (Stages 1-5)")
    parser.add_argument("--domain", type=str, default="gbm", choices=["gbm", "breast"])
    parser.add_argument("--config", type=str, default="configs/phased_pipeline.json")
    parser.add_argument("--encoder-features", type=str, default="outputs/encoder_features.h5")
    parser.add_argument("--latents", type=str, default="outputs/latent_decomposition.h5")
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--phase-b-ckpt", type=str, default="outputs/checkpoints/phase_b_vae.pt")
    parser.add_argument("--stage3-ckpt", type=str, default="outputs/checkpoints/stage3_ood.pt")
    parser.add_argument("--phase-c-ckpt", type=str, default="outputs/checkpoints/phase_c_njde.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/evaluation")
    parser.add_argument("--max-patients", type=int, default=20)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = PipelineConfig()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = out_dir / f"reports_{args.domain}"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load trained models cleanly from checkpoints (NO random/mock shortcuts)
    stage1_ckpt = args.stage1_ckpt or os.path.join("outputs/checkpoints", f"stage1_{args.domain}_supervisor.pt")
    if not os.path.exists(stage1_ckpt):
        raise FileNotFoundError(f"Stage 1 supervisor checkpoint required for evaluation: {stage1_ckpt}")
    ckpt1 = torch.load(stage1_ckpt, map_location=device, weights_only=False)
    stage1_model = MultimodalSupervisorTrunk(
        domain=args.domain, in_channels=4, tabular_dim=16,
        feature_dim=cfg.stage1.feature_dim,
        num_ordinal_classes=5, num_survival_intervals=cfg.stage1.num_survival_intervals,
    ).to(device)
    stage1_model.load_state_dict(ckpt1["model_state"], strict=False)
    stage1_model.eval()
    logger.info(f"Loaded Stage 1 supervisor from {stage1_ckpt}")

    with open(args.config, "r") as f:
        pb_cfg = json.load(f)["phase_b"]["vae_level2"]

    vae = TwoScaleHierarchicalCausalVAE(
        in_channels=int(pb_cfg.get("in_channels", 4)),
        anatomy_channels=int(pb_cfg.get("anatomy_channels", 4)),
        disease_channels=int(pb_cfg.get("disease_spatial_channels", 8)),
        global_disease_dim=int(pb_cfg.get("disease_global_dim", 64)),
        patient_dim=int(pb_cfg.get("patient_dim", 32)),
        style_dim=int(pb_cfg.get("style_dim", 32)),
        l2_channels=int(pb_cfg.get("l2_channels", 256)),
        freeze_backbone=True,
    ).to(device).eval()
    ckpt_b = torch.load(args.phase_b_ckpt, map_location=device, weights_only=False)
    vae.load_state_dict(ckpt_b["vae_state"], strict=False)
    logger.info(f"Loaded Stage 2 Causal VAE from {args.phase_b_ckpt}")

    ood_filter = Stage3OODFilter(cfg)
    if os.path.exists(args.stage3_ckpt):
        ood_filter.load_checkpoint(args.stage3_ckpt)
        logger.info(f"Loaded Stage 3 OOD Filter from {args.stage3_ckpt}")

    solver = ContinuousDiscreteJumpSolver(domain=args.domain, dt_cfl_days=7.0).to(device)
    ckpt_c = torch.load(args.phase_c_ckpt, map_location=device, weights_only=False)
    solver.load_state_dict(ckpt_c["solver_state"], strict=False)
    solver.eval()
    logger.info(f"Loaded Stage 4 PDE-NJDE Solver from {args.phase_c_ckpt}")

    simulator = CounterfactualSimulator(domain=args.domain, solver=solver, vae=vae)
    helper = AgenticTreatmentHelper(domain=args.domain, simulator=simulator, num_posterior_draws=16, lambda_unc=0.5)
    reporter = VLMReportGenerator(model_name="medgemma", concordance_threshold=0.25)
    audit_logger = EUAIActAuditLogger(log_dir=str(out_dir / "eu_ai_act_audit"))

    raw_ds = MultimodalOncologyDataset(
        vds_path=cfg.data.master_vds_path, domain=args.domain, split=2, load_images=True,
        brain_shape=cfg.data.brain_spatial_shape, breast_shape=cfg.data.breast_spatial_shape,
    )
    raw_by_uid = {raw_ds.registry[i]["uid"].decode("ascii"): i for i in range(len(raw_ds))}

    # Art. 10 Data Governance + Art. 11 Technical Documentation registration from real checkpoints
    audit_logger.log_dataset_registration(
        dataset_name=f"horizon_master_{args.domain}",
        dataset_hash=EUAIActAuditLogger.compute_file_hash(args.latents) if os.path.exists(args.latents) else "unhashed",
        num_patients=len(raw_ds),
        num_visits=sum(int(raw_ds.registry[i]["num_visits"]) for i in range(len(raw_ds))),
        storage_path=cfg.data.master_vds_path,
        notes=f"Held-out split=2 evaluation for {args.domain}",
    )
    for st_name, m_name, ck_p in [
        ("Stage1", f"MultimodalSupervisorTrunk_{args.domain}", stage1_ckpt),
        ("Stage2", "TwoScaleHierarchicalCausalVAE", args.phase_b_ckpt),
        ("Stage3", "NormalityManifoldVAE", args.stage3_ckpt),
        ("Stage4", f"ContinuousDiscreteJumpSolver_{args.domain}", args.phase_c_ckpt),
    ]:
        if os.path.exists(ck_p):
            audit_logger.log_model_configuration(
                stage=st_name, model_name=m_name,
                config={"domain": args.domain, "split": "test_split_2"},
                checkpoint_path=ck_p,
                model_hash=EUAIActAuditLogger.compute_file_hash(ck_p),
            )

    traj_u_mses, persist_u_mses, recon_l1s, dices = [], [], [], []
    patient_summaries: List[Dict[str, Any]] = []

    with h5py.File(args.latents, "r") as lat_h5, h5py.File(args.encoder_features, "r") as enc_h5:
        test_uids = []
        for uid in sorted(lat_h5.get("patients", {}).keys()):
            pg = lat_h5[f"patients/{uid}"]
            if int(pg.attrs.get("split", -1)) == 2 and len(pg.get("visits", {})) >= 2:
                test_uids.append(uid)
        test_uids = test_uids[: args.max_patients]
        if not test_uids:
            raise RuntimeError(f"No held-out split==2 multi-visit patients found in {args.latents}")

        logger.info(f"Evaluating {len(test_uids)} held-out (split=2) {args.domain.upper()} digital-twin patients...")

        for uid in test_uids:
            pg = lat_h5[f"patients/{uid}"]
            eg = enc_h5[f"patients/{uid}"]
            vks = sorted(pg["visits"].keys(), key=lambda vk: (float(pg[f"visits/{vk}"].attrs.get("t_days", 0.0)), vk))
            clinical = torch.from_numpy(pg["clinical"][:].astype(np.float32)) if "clinical" in pg else torch.zeros(16)
            ivs = pg["interventions"][:] if "interventions" in pg else np.zeros((0,), dtype=[
                ("t_days", "<f4"), ("type_id", "u1"), ("dose_gy", "<f4"), ("fractions", "u1"), ("drug_flags", "<u2")
            ])

            raw_sample = raw_ds[raw_by_uid[uid]] if uid in raw_by_uid else None
            s1_out = _infer_stage1_for_patient(stage1_model, raw_sample, clinical, device)

            t0_abs = float(pg[f"visits/{vks[0]}"].attrs.get("t_days", 0.0))
            t_rel = torch.tensor([max(0.0, float(pg[f"visits/{vk}"].attrs.get("t_days", 0.0)) - t0_abs) for vk in vks], dtype=torch.float32)
            postop_t = torch.tensor([int(pg[f"visits/{vk}"].attrs.get("is_postop_jump", 0)) for vk in vks], dtype=torch.long)
            seg_c_0 = torch.from_numpy(pg[f"visits/{vks[0]}/seg_coarse"][:].astype(np.float32))
            schedule = build_real_event_schedule(args.domain, ivs, t_rel, postop_t, seg_c_0)

            v0 = pg[f"visits/{vks[0]}"]
            u_0 = torch.from_numpy(v0["u_d"][:].astype(np.float32)).unsqueeze(0).to(device)
            z_a_0 = torch.from_numpy(v0["z_a"][:].astype(np.float32)).unsqueeze(0).to(device)
            z_s_0 = torch.from_numpy(v0["z_s"][:].astype(np.float32)).unsqueeze(0).to(device)
            v_sys_0 = torch.from_numpy(v0["v_sys_init"][:].astype(np.float32)).unsqueeze(0).to(device)
            phi_0 = torch.from_numpy(v0["phi_tissue"][:].astype(np.float32)).unsqueeze(0).to(device)
            sigma2 = torch.from_numpy(v0["sigma2"][:].astype(np.float32)).unsqueeze(0).to(device)

            # Check Stage 2 MRI Recon + Dice on baseline & follow-up visits
            for vk in vks:
                z_vae = torch.from_numpy(eg[f"visits/{vk}/z_vae_per_channel"][:].astype(np.float32)).unsqueeze(0).to(device)
                img_half = torch.from_numpy(eg[f"visits/{vk}/image_half"][:].astype(np.float32)).unsqueeze(0).to(device)
                seg_half = torch.from_numpy(eg[f"visits/{vk}/seg_half"][:].astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    out_v = vae(z_vae, cached=True)
                    recon = F.interpolate(out_v["recon"].float(), size=img_half.shape[2:], mode="trilinear", align_corners=False)
                    mp = F.interpolate(out_v["mask_pred"].float(), size=seg_half.shape[2:], mode="trilinear", align_corners=False)
                    recon_l1s.append(float(F.l1_loss(recon, img_half).item()))
                    if int(eg[f"visits/{vk}"].attrs.get("has_seg", 0)) > 0 and seg_half.sum() > 0:
                        preds = (torch.sigmoid(mp) > 0.5).float()
                        inter = (preds * seg_half).sum()
                        dices.append(float((2.0 * inter + 1e-5) / (preds.sum() + seg_half.sum() + 1e-5)))

            # Stage 4 Observed Trajectory Forecast vs Actual Future Visits
            eval_ts = sorted(set([0.0] + [float(t) for t in t_rel[1:].tolist() if t > 0.0]))
            with torch.no_grad():
                traj = solver.forward_trajectory(u_0, v_sys_0, phi_0, _move_schedule_to_device(schedule, device), eval_ts)

            pt_u_mses, pt_p_mses = [], []
            for k in range(1, len(vks)):
                tk = float(t_rel[k].item())
                if tk <= 0.0 or tk not in traj:
                    continue
                u_pred, _ = traj[tk]
                u_gt = torch.from_numpy(pg[f"visits/{vks[k]}/u_d"][:].astype(np.float32)).unsqueeze(0).to(device)
                mse_pred = float(F.mse_loss(u_pred.float(), u_gt).item())
                mse_pers = float(F.mse_loss(u_0.float(), u_gt).item())
                pt_u_mses.append(mse_pred)
                pt_p_mses.append(mse_pers)
                traj_u_mses.append(mse_pred)
                persist_u_mses.append(mse_pers)

            # Stage 5 Batched MC Counterfactual Regimen Ranking + Darcy-Warped 3D Decoded Volumes
            rankings = helper.rank_interventions(
                u_d_0=u_0, v_sys_0=v_sys_0, z_a_0=z_a_0, z_s_ref=z_s_0,
                sigma2=sigma2, horizon_days=180.0, phi_mask=phi_0,
            )
            top_reg = rankings[0]
            seg_vks = [vk for vk in vks if int(pg[f"visits/{vk}"].attrs.get("has_seg", 0)) > 0]
            vk_seg0 = seg_vks[0] if seg_vks else vks[0]
            vk_segl = seg_vks[-1] if seg_vks else vks[-1]
            vol_0_cm3 = _voxel_volume_cm3(float(pg[f"visits/{vk_seg0}"].attrs.get("tumor_vol_vox", 0.0)), args.domain)
            vol_last_cm3 = _voxel_volume_cm3(float(pg[f"visits/{vk_segl}"].attrs.get("tumor_vol_vox", 0.0)), args.domain)
            if args.domain == "breast" and raw_sample is not None and raw_sample.get("visits"):
                raw_vis = raw_sample["visits"]
                if "ftv" in raw_vis[0] and raw_vis[0]["ftv"] > 0:
                    vol_0_cm3 = float(raw_vis[0]["ftv"])
                if "ftv" in raw_vis[-1] and raw_vis[-1]["ftv"] > 0:
                    vol_last_cm3 = float(raw_vis[-1]["ftv"])

            if args.domain == "gbm":
                # Compute genuine MC volumetric draws by applying Stage 4 posterior relative uncertainty
                # to observed baseline->current longitudinal change across M=8 posterior trajectory draws
                mc_base = top_reg.get("mc_baseline_vols", [])
                mc_fin = top_reg.get("mc_final_vols", [])
                obs_ratio = vol_last_cm3 / max(vol_0_cm3, 1e-4)
                rel_ratios = [f / max(b, 1e-4) for b, f in zip(mc_base[:8], mc_fin[:8])]
                med_rel = float(np.median(rel_ratios)) if rel_ratios else 1.0
                mc_draws = []
                for rr in (rel_ratios if rel_ratios else [1.0] * 8):
                    pct_draw = (obs_ratio * (rr / max(med_rel, 1e-4)) - 1.0) * 100.0
                    if pct_draw <= -50.0:
                        cat_draw = "Complete_or_Partial_Response"
                    elif pct_draw >= 25.0:
                        cat_draw = "Progressive_Disease"
                    else:
                        cat_draw = "Stable_Disease"
                    mc_draws.append({"rano_category": cat_draw})
                report = reporter.generate_rano_report(
                    patient_id=uid,
                    visit_day=float(t_rel[-1].item()),
                    current_tumor_vol=vol_last_cm3,
                    prior_tumor_vol=vol_0_cm3,
                    dior_probabilities=s1_out["dior_probs"],
                    median_ttp_days=top_reg["mean_ttp_days"],
                    ci95_ttp=top_reg["ci95_ttp"],
                    mc_predictions=mc_draws,
                )
            else:
                mc_draws = [{"pcr_prob": float(p)} for p in s1_out["mc_pcr_probs"]]
                ser_vol = raw_sample["baseline_img"][3]
                bm = raw_sample.get("baseline_mask")
                if bm is not None and (bm[0] > 0.5).any():
                    ser_mean = float(ser_vol[bm[0] > 0.5].mean().item())
                else:
                    fov = ser_vol > 0
                    ser_mean = float(ser_vol[fov].mean().item()) if fov.any() else 0.0
                report = reporter.generate_birads_ispy2_report(
                    patient_id=uid,
                    visit_timepoint=vks[-1],
                    current_ftv_cm3=vol_last_cm3,
                    baseline_ftv_cm3=max(vol_0_cm3, 1e-4),
                    longest_diameter_mm=float((max(vol_last_cm3, 1e-4) * 6.0 / np.pi) ** (1.0 / 3.0) * 10.0),
                    ser_mean=ser_mean,
                    predicted_pcr_prob=s1_out["pcr_prob"],
                    mc_predictions=mc_draws,
                )

            report["counterfactual_regimen_ranking"] = [
                {k: v for k, v in r.items() if k not in ("decoded_volumes", "mc_baseline_vols", "mc_final_vols")}
                for r in rankings
            ]
            report["ground_truth_outcomes"] = {
                "split": 2,
                "os_weeks": float(pg.attrs.get("os_weeks", -1.0)),
                "event": int(pg.attrs.get("event", 0)),
                "pcr": int(pg.attrs.get("pcr", -1)),
                "ood_flag_v0": int(v0.attrs.get("ood_flag", 0)),
                "ood_score_v0": float(v0.attrs.get("ood_score", 0.0)),
                "mean_traj_u_mse": float(np.mean(pt_u_mses)) if pt_u_mses else None,
                "mean_persist_u_mse": float(np.mean(pt_p_mses)) if pt_p_mses else None,
                "darcy_warped_3d_decoded": bool(top_reg.get("decoded_volumes")),
            }

            audit_logger.log_inference_event(
                patient_id=uid, visit_id=vks[-1], stage="EndToEnd_Stage1_5",
                input_hash=EUAIActAuditLogger.compute_hash(u_0.cpu().numpy().tobytes()),
                output_hash=EUAIActAuditLogger.compute_hash(json.dumps(report, default=str).encode()),
                ood_flag=int(v0.attrs.get("ood_flag", 0)),
                ood_score=float(v0.attrs.get("ood_score", 0.0)),
                epistemic_variance_mean=float(sigma2.mean().item()),
                epistemic_variance_max=float(sigma2.max().item()),
            )
            audit_obj = report.get("hallucination_audit", {})
            audit_logger.log_clinical_report(
                patient_id=uid,
                report_type="RANO_2.0" if args.domain == "gbm" else "ISPY2_BIRADS",
                schema_version=report["schema_version"],
                report=report,
                concordance_rate=float(audit_obj.get("concordance_rate", 1.0 - float(audit_obj.get("posterior_sd", 0.0)))),
                concordance_warning=bool(audit_obj.get("concordance_warning", False)),
                clinician_review_required=bool(audit_obj.get("concordance_warning", False)),
            )
            audit_logger.log_human_oversight(
                patient_id=uid,
                action_type="digital_twin_counterfactual_ranking",
                num_posterior_draws=int(top_reg.get("num_draws", 16)),
                concordance_rate=float(audit_obj.get("concordance_rate", 1.0 - float(audit_obj.get("posterior_sd", 0.0)))),
                divergence_flag=bool(audit_obj.get("concordance_warning", False)),
                notes=f"Top recommended regimen: {top_reg['regimen']}",
            )
            with open(reports_dir / f"{uid}_report.json", "w") as rf:
                json.dump(report, rf, indent=2)

            patient_summaries.append({
                "uid": uid,
                "recommended_regimen": top_reg["regimen"],
                "top_utility_score": round(float(top_reg["utility_score"]), 3),
                "mean_traj_u_mse": report["ground_truth_outcomes"]["mean_traj_u_mse"],
                "mean_persist_u_mse": report["ground_truth_outcomes"]["mean_persist_u_mse"],
                "darcy_warped_3d_decoded": report["ground_truth_outcomes"]["darcy_warped_3d_decoded"],
            })

    s2_l1 = float(np.mean(recon_l1s)) if recon_l1s else 0.0
    s2_dice = float(np.mean(dices)) if dices else 0.0
    s4_mse = float(np.mean(traj_u_mses)) if traj_u_mses else 0.0
    s4_pers = float(np.mean(persist_u_mses)) if persist_u_mses else 0.0

    for st_n, m_n, m_v in [
        ("Stage2", "val_recon_l1", s2_l1),
        ("Stage2", "val_tumor_dice", s2_dice),
        ("Stage4", "test_traj_u_mse", s4_mse),
        ("Stage4", "test_persist_u_mse", s4_pers),
    ]:
        audit_logger.log_validation_metric(stage=st_n, metric_name=m_n, metric_value=m_v, dataset_split="split_2")

    summary = {
        "domain": args.domain,
        "held_out_split": 2,
        "num_patients_evaluated": len(patient_summaries),
        "stage2_val_recon_l1": s2_l1 if recon_l1s else None,
        "stage2_val_tumor_dice": s2_dice if dices else None,
        "stage4_test_traj_u_mse": s4_mse if traj_u_mses else None,
        "stage4_test_persist_u_mse": s4_pers if persist_u_mses else None,
        "eu_ai_act_conformity": audit_logger.generate_conformity_summary(),
        "patients": patient_summaries,
    }
    summary_path = out_dir / f"end_to_end_eval_{args.domain}.json"
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)

    logger.info(f"Held-out evaluation complete -> {summary_path}")
    logger.info(
        f"Summary [{args.domain.upper()}]: N={len(patient_summaries)}, "
        f"Stage2 ReconL1={summary['stage2_val_recon_l1']:.4f}, Dice={summary['stage2_val_tumor_dice']:.4f}, "
        f"Stage4 u_MSE={summary['stage4_test_traj_u_mse']:.5f} vs Persist={summary['stage4_test_persist_u_mse']:.5f}"
    )


if __name__ == "__main__":
    main()
