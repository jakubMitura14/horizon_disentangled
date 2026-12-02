"""Real Stage 1 HDF5 Dataset & Held-Out Prognostic Metrics (Harrell's C-index, pCR AUROC, DIOR)."""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.pipeline.data.dataset import MultimodalOncologyDataset


class Stage1ImagingVisitDataset(Dataset):
    """Patient indexing wrapper returning standardized 3D baseline MRI + real clinical outcomes."""

    def __init__(
        self,
        vds_path: str,
        domain: str,
        split: Optional[int] = None,
        cohort: Optional[str] = None,
        max_patients: Optional[int] = None,
        brain_shape: Tuple[int, int, int] = (192, 224, 160),
        breast_shape: Tuple[int, int, int] = (256, 256, 64),
    ):
        self.base_ds = MultimodalOncologyDataset(
            vds_path=vds_path, split=split, domain=domain, cohort=cohort,
            load_images=False, brain_shape=brain_shape, breast_shape=breast_shape, max_patients=None,
        )
        self.img_ds = MultimodalOncologyDataset(
            vds_path=vds_path, split=split, domain=domain, cohort=cohort,
            load_images=True, brain_shape=brain_shape, breast_shape=breast_shape, max_patients=None,
        )
        self.patient_indices: List[int] = []
        h5 = self.base_ds._get_h5()
        for i in range(len(self.base_ds)):
            uid = self.base_ds.registry[i]["uid"].decode("ascii")
            visits = h5[f"patients/{uid}"].get("visits")
            if visits is None or len(visits) == 0:
                continue
            first_v = visits[sorted(visits.keys())[0]]
            if any(k in first_v for k in ("brain_mri", "ispy2_kinetic", "breast_mincrop")):
                self.patient_indices.append(i)
                if max_patients is not None and len(self.patient_indices) >= max_patients:
                    break
        self.base_ds.close()

    def __len__(self) -> int:
        return len(self.patient_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.img_ds[self.patient_indices[idx]]
        visits = [v for v in rec["visits"] if v.get("has_image") and v.get("image") is not None]
        v0 = visits[0]
        # First post-baseline evaluable RANO score (falls back to evaluable baseline if single/postop-only),
        # avoiding lifetime max() collapse to end-stage progression (91% PD).
        post_eval_rano = [int(v.get("rano_ordinal", -2)) for v in visits[1:] if int(v.get("rano_ordinal", -2)) >= 0]
        if post_eval_rano:
            rano_target = post_eval_rano[0]
        else:
            eval_rano = [int(v.get("rano_ordinal", -2)) for v in visits if int(v.get("rano_ordinal", -2)) >= 0]
            rano_target = eval_rano[0] if eval_rano else int(v0.get("rano_ordinal", -2))
        return {
            "uid": rec["uid"],
            "domain": rec["domain"],
            "cohort": rec["cohort"],
            "split": rec["split"],
            "clinical": rec["clinical"],
            "has_baseline_img": torch.tensor(True),
            "baseline_img": v0["image"],
            "os_weeks": torch.tensor(rec["os_weeks"], dtype=torch.float32),
            "event": torch.tensor(rec["event"], dtype=torch.long),
            "pcr": torch.tensor(rec["pcr"], dtype=torch.long),
            "rano_ordinal": torch.tensor(rano_target, dtype=torch.long),
        }


def harrell_c_index(risk_scores: np.ndarray, durations: np.ndarray, events: np.ndarray) -> float:
    """Compute exact Harrell's concordance index on valid survival pairs."""
    valid = np.isfinite(durations) & (durations > 0)
    r, t, e = risk_scores[valid], durations[valid], events[valid]
    concordant, permissible = 0.0, 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if t[j] > t[i]:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
    return float(concordant / permissible) if permissible > 0 else 0.5


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC for binary labels."""
    valid = labels >= 0
    s, y = scores[valid], labels[valid]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float((p > neg).sum()) + 0.5 * float((p == neg).sum()) for p in pos)
    return float(wins / (len(pos) * len(neg)))


@torch.no_grad()
def evaluate_stage1(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    raw_model = model.module if hasattr(model, "module") else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    raw_model.eval()

    pcr_probs, pcr_labels = [], []
    risk_scores, os_list, event_list = [], [], []
    ord_preds, ord_targets = [], []

    for batch in loader:
        img = batch["baseline_img"].to(device=device, dtype=torch.float32, memory_format=torch.channels_last_3d)
        clinical = batch["clinical"].to(device=device, dtype=torch.float32)
        has_img = batch["has_baseline_img"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
            out = raw_model(img, clinical, has_image=has_img)

        probs_pcr = torch.sigmoid(out["binary_logit"].float()).cpu().numpy()
        hazards = torch.sigmoid(out["hazard_logits"].float())
        surv = torch.cumprod(1.0 - hazards, dim=1)
        risk = (-surv.sum(dim=1)).cpu().numpy()
        ord_p = torch.softmax(out["cat_logits"].float(), dim=-1).argmax(dim=-1).cpu().numpy()

        pcr_probs.extend(probs_pcr.tolist())
        pcr_labels.extend(batch["pcr"].numpy().tolist())
        risk_scores.extend(risk.tolist())
        os_list.extend(batch["os_weeks"].numpy().tolist())
        event_list.extend(batch["event"].numpy().tolist())
        ord_preds.extend(ord_p.tolist())
        ord_targets.extend(batch["rano_ordinal"].numpy().tolist())

    pcr_probs_a = np.asarray(pcr_probs, dtype=np.float32)
    pcr_labels_a = np.asarray(pcr_labels, dtype=np.int64)
    metrics: Dict[str, Any] = {"n_eval": len(pcr_probs)}

    if (pcr_labels_a >= 0).any():
        mask = pcr_labels_a >= 0
        metrics["pcr_auroc"] = binary_auroc(pcr_probs_a, pcr_labels_a)
        preds_bin = (pcr_probs_a[mask] >= 0.5).astype(np.int64)
        metrics["pcr_acc"] = float((preds_bin == pcr_labels_a[mask]).mean())
        metrics["pcr_brier"] = float(np.mean((pcr_probs_a[mask] - pcr_labels_a[mask]) ** 2))

    risk_a = np.asarray(risk_scores, dtype=np.float32)
    os_a = np.asarray(os_list, dtype=np.float32)
    ev_a = np.asarray(event_list, dtype=np.int64)
    if (os_a > 0).sum() >= 3 and (ev_a == 1).any():
        metrics["c_index"] = harrell_c_index(risk_a, os_a, ev_a)

    ord_p_a = np.asarray(ord_preds, dtype=np.int64)
    ord_t_a = np.asarray(ord_targets, dtype=np.int64)
    valid_ord = ord_t_a >= 0
    if valid_ord.any():
        mapped_t = np.clip(ord_t_a[valid_ord] + 1, 0, 4)
        metrics["dior_acc"] = float((ord_p_a[valid_ord] == mapped_t).mean())
        metrics["dior_mae"] = float(np.mean(np.abs(ord_p_a[valid_ord] - mapped_t)))

    return metrics
