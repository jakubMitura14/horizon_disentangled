#!/usr/bin/env python3
"""Download HORIZON_CHECKPOINTS (XNAT resource 40121) into models/ directory.

Supports downloading either the core Phase A/B/C weights + fine-tuned stage
checkpoints (~12 GB: VoComni-H/L/B, BrainSegFounder, MedVAE 3D, SuPreM, VISTA3D,
stage1-4 checkpoints, and model_configs.tar.gz) or the full 163.5 GB archive.

Automatically reconstructs split `.partXX` files (e.g. `VoComni_H.pt`) and maps
files into the exact directory hierarchy expected by `SwinUNETREncoder`,
`VISTA3DEncoder`, and `MedVAEBackbone`.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_SERVER = "https://imaging-platform.diz-ag.med.ovgu.de"
DEFAULT_PROJECT = "temp"
DEFAULT_RESOURCE_ID = "40121"

# Exact subdirectory mapping matching src/pipeline/stage1_supervisors/models.py
# and experiments/checkpoints_manifest.json
FILE_TO_SUBDIR: Dict[str, str] = {
    # Stage 1-4 training checkpoints
    "stage1_breast_real.pt": "checkpoints",
    "stage1_gbm_real.pt": "checkpoints",
    "stage1_gbm_supervisor.pt": "checkpoints",
    "stage2_causal_vae.pt": "checkpoints",
    "stage2_vae_real.pt": "checkpoints",
    "stage3_ood_filter.pt": "checkpoints",
    "stage4_breast_real.pt": "checkpoints",
    "stage4_gbm_dynamics.pt": "checkpoints",
    "stage4_gbm_real.pt": "checkpoints",
    # BrainSegFounder
    "model_weights_ATLAS-finetune.pt": "BrainSegFounder",
    "model_weights_ATLAS-pretrain.pt": "BrainSegFounder",
    "model_weights_BRATS-finetune.pt": "BrainSegFounder",
    "model_weights_BRATS-pretrain.pt": "BrainSegFounder",
    "model_weights_UKB-pretrain.pt": "BrainSegFounder",
    # VoCo / VoComni
    "VoCo_B_SSL_head.pt": "VoCo",
    "VoCo_L_SSL_head.pt": "VoCo",
    "VoCo_H_SSL_head.pt.part00": "VoCo",
    "VoCo_H_SSL_head.pt.part01": "VoCo",
    "VoComni_H.pt.part00": "VoCo",
    "VoComni_H.pt.part01": "VoCo",
    "VoComni_L.pt": "VoCo",
    "VoComni_B.pt": "VoCo",
    "VoComni_nnunet.pt": "VoCo",
    # MedVAE 3D & 2D
    "vae_4x_1c_2D.ckpt": "MedVAE/model_weights",
    "vae_4x_1c_3D.ckpt": "MedVAE/model_weights",
    "vae_4x_3c_2D.ckpt": "MedVAE/model_weights",
    "vae_4x_4c_2D.ckpt": "MedVAE/model_weights",
    "vae_8x_1c_2D.ckpt": "MedVAE/model_weights",
    "vae_8x_1c_3D.ckpt": "MedVAE/model_weights",
    "vae_8x_4c_2D.ckpt": "MedVAE/model_weights",
    # SuPreM
    "supervised_suprem_swinunetr_2100.pth": "SuPreM",
    "supervised_suprem_unet_2100.pth": "SuPreM",
    "self_supervised_nv_swin_unetr_50000.pth": "SuPreM",
    "supervised_clip_driven_universal_swin_unetr_2100.pth": "SuPreM",
    # VISTA3D
    "model.pt": "VISTA3D-CTMR/vista3d_pretrained_model",
    "model.safetensors": "VISTA3D-CTMR/vista3d_pretrained_model",
    # Merlin
    "merlin_clip_epoch99.pt": "Merlin",
    "merlin_disease_prediction.pt": "Merlin",
    # Config bundle
    "model_configs.tar.gz": ".",
}

CORE_FILES = {
    "model_configs.tar.gz",
    "stage1_gbm_real.pt",
    "stage1_gbm_supervisor.pt",
    "stage1_breast_real.pt",
    "stage2_causal_vae.pt",
    "stage2_vae_real.pt",
    "stage3_ood_filter.pt",
    "stage4_gbm_dynamics.pt",
    "stage4_gbm_real.pt",
    "stage4_breast_real.pt",
    "model_weights_BRATS-pretrain.pt",
    "model_weights_BRATS-finetune.pt",
    "model_weights_UKB-pretrain.pt",
    "model_weights_ATLAS-pretrain.pt",
    "VoComni_H.pt.part00",
    "VoComni_H.pt.part01",
    "VoComni_L.pt",
    "VoComni_B.pt",
    "vae_4x_1c_3D.ckpt",
    "vae_8x_1c_3D.ckpt",
    "supervised_suprem_swinunetr_2100.pth",
    "self_supervised_nv_swin_unetr_50000.pth",
    "model.pt",
}


def load_credentials(cred_path: Path) -> Tuple[str, str, str]:
    """Read XNAT server, alias, and secret from credentials file or env vars."""
    alias = os.environ.get("XNAT_ALIAS", "")
    secret = os.environ.get("XNAT_SECRET", "")
    server = os.environ.get("XNAT_SERVER", DEFAULT_SERVER)
    if cred_path.exists():
        for line in cred_path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if k == "server" and v:
                    server = v
                elif k == "alias" and v and not alias:
                    alias = v
                elif k == "secret" and v and not secret:
                    secret = v
    if not alias or not secret:
        raise RuntimeError(f"Missing XNAT credentials in env or {cred_path}")
    return server, alias, secret


def download_one(
    server: str,
    auth: Tuple[str, str],
    file_info: dict,
    out_dir: Path,
) -> Tuple[str, int, float]:
    """Stream-download one file from XNAT into its mapped models/ subpath."""
    name = file_info["Name"]
    uri = file_info["URI"]
    expected_size = int(file_info.get("Size", 0))
    subdir = FILE_TO_SUBDIR.get(name, "other")
    dest = out_dir / subdir / name
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Also skip if reconstructed target already exists for .partXX files
    if ".part" in name:
        base_dest = dest.with_name(name.split(".part")[0])
        if base_dest.exists() and base_dest.stat().st_size > 0:
            return f"{subdir}/{name} (reconstructed exists)", 0, 0.0

    if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
        return f"{subdir}/{name} (cached)", expected_size, 0.0

    url = f"{server}{uri}"
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    t0 = time.time()
    with requests.get(url, auth=auth, stream=True, verify=False, timeout=180) as r:
        r.raise_for_status()
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_dest.rename(dest)
    dt = time.time() - t0
    return f"{subdir}/{name}", expected_size, dt


def reconstruct_parts(out_dir: Path) -> None:
    """Concatenate `.part00`, `.part01`, ... split archives and remove parts."""
    for part00 in sorted(out_dir.rglob("*.part00")):
        base_name = part00.name[:-7]  # strip .part00
        target = part00.parent / base_name
        parts = sorted(part00.parent.glob(f"{base_name}.part*"))
        print(f"Reconstructing {target} from {len(parts)} parts...")
        with open(target, "wb") as out_f:
            for p in parts:
                with open(p, "rb") as in_f:
                    while True:
                        buf = in_f.read(16 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
        for p in parts:
            p.unlink()
        print(f"  -> {target} ({target.stat().st_size / (1024**3):.2f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Download HORIZON_CHECKPOINTS from XNAT")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/e/project1/numedai-scale/mitura1/horizon_data/models"),
    )
    parser.add_argument(
        "--credentials",
        type=Path,
        default=Path("/e/project1/numedai-scale/mitura1/horizon_disentangled/scripts/xnat_credentials.txt"),
    )
    parser.add_argument("--group", choices=["core", "all"], default="core")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    server, alias, secret = load_credentials(args.credentials)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    list_url = f"{server}/data/projects/{DEFAULT_PROJECT}/resources/{DEFAULT_RESOURCE_ID}/files"
    resp = requests.get(list_url, auth=(alias, secret), params={"format": "json"}, verify=False, timeout=30)
    resp.raise_for_status()
    all_files: List[dict] = resp.json()["ResultSet"]["Result"]

    if args.group == "core":
        selected = [f for f in all_files if f["Name"] in CORE_FILES]
    else:
        selected = all_files

    total_mb = sum(int(f.get("Size", 0)) for f in selected) / (1024**2)
    print(f"Selected {len(selected)}/{len(all_files)} files ({total_mb:.1f} MB) -> {args.output_dir}")

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, server, (alias, secret), finfo, args.output_dir): finfo["Name"]
            for finfo in selected
        }
        for fut in as_completed(futures):
            fname = futures[fut]
            try:
                rel, sz, dt = fut.result()
                rate = (sz / (1024**2) / dt) if dt > 0 and sz > 0 else 0.0
                if dt > 0:
                    print(f"  [OK] {rel} ({sz/(1024**2):.1f} MB in {dt:.1f}s, {rate:.1f} MB/s)")
                else:
                    print(f"  [SKIP] {rel}")
            except Exception as e:
                print(f"  [ERR] {fname}: {e}", file=sys.stderr)
                raise

    reconstruct_parts(args.output_dir)

    cfg_tar = args.output_dir / "model_configs.tar.gz"
    cfg_dir = args.output_dir / "configs"
    if cfg_tar.exists() and not cfg_dir.exists():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(cfg_tar), "-C", str(cfg_dir)], check=True)
        print(f"Extracted configs to {cfg_dir}")

    print(f"All downloads complete in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
