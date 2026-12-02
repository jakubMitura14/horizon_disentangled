#!/bin/bash
#SBATCH --account=numedai-scale
#SBATCH --partition=booster
#SBATCH --job-name=horizon-e2e-real
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=01:30:00
#SBATCH --output=/e/scratch/numedai-scale/mitura1/horizon_logs/e2e_real_%j.out
#SBATCH --error=/e/scratch/numedai-scale/mitura1/horizon_logs/e2e_real_%j.err
# ═══════════════════════════════════════════════════════════════════════════════
# End-to-End Zero-Mock Oncology Training & Held-Out Digital-Twin Validation
# Runs:
#   Stage 1: Pretrained SwinUNETR/BrainSegFounder DIOR + Survival + pCR training
#   Phase A: Frozen SwinUNETR + MedVAE L1 extraction + real MRI/seg_tumor targets
#   Phase B: Level 2 Causal VAE + Tumor Seg + Stage 3 Normality Manifold OOD
#   Phase C: Biophysical PDE + Systemic NJDE with real interventions & phi mask
#   Stage 5: Held-Out Split==2 Counterfactual Ranking, Darcy Warp 3D Decode,
#            Audited RANO 2.0 / BI-RADS Clinical Reports & EU AI Act Logs
# ═══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

module purge 2>/dev/null || true
module load Stages/2026 2>/dev/null || true
module load GCCcore/14.3.0 2>/dev/null || true
module load Python 2>/dev/null || true

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/configs/phased_pipeline.json" ]; then
    REPO="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/repr/configs/phased_pipeline.json" ]; then
    REPO="${SLURM_SUBMIT_DIR}/repr"
else
    REPO="/e/project1/numedai-scale/mitura1/horizon_disentangled/repr"
fi
cd "$REPO"

if [ -f "/e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh" ]; then
    source /e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh
fi

export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=16
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=NVL
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HDF5_USE_FILE_LOCKING=FALSE

DOMAIN="${HORIZON_DOMAIN:-gbm}"
JOB_ID="${SLURM_JOB_ID:-manual_$(date +%s)}"
OUT_ROOT="${HORIZON_OUT_ROOT:-/e/scratch/numedai-scale/mitura1/horizon_e2e_${DOMAIN}_${JOB_ID}}"
CKPT_DIR="${OUT_ROOT}/checkpoints"
EVAL_DIR="${OUT_ROOT}/evaluation"
mkdir -p "$OUT_ROOT" "$CKPT_DIR" "$EVAL_DIR" "/e/scratch/numedai-scale/mitura1/horizon_logs"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
unset CUDA_VISIBLE_DEVICES
TORCHRUN="torchrun --nnodes=1 --nproc_per_node=4 --master_addr=${MASTER_ADDR} --rdzv_backend=c10d"

echo "=== HORIZON REAL E2E RUN: domain=${DOMAIN} out=${OUT_ROOT} ==="

echo ">>> [1/5] Stage 1 Supervisor (split=0 train -> split=1,2 held-out metrics)"
if [ -f "${CKPT_DIR}/stage1_${DOMAIN}_supervisor.pt" ] && [ "${FORCE_RETRAIN:-0}" = "0" ]; then
    echo "  Reusing existing Stage 1 checkpoint: ${CKPT_DIR}/stage1_${DOMAIN}_supervisor.pt"
else
    $TORCHRUN --master_port=29701 --rdzv_id="${JOB_ID}_s1" --rdzv_endpoint="${MASTER_ADDR}:29701" \
        scripts/training/train_stage1_real.py \
        --domain "${DOMAIN}" \
        --epochs "${S1_EPOCHS:-25}" \
        --batch-size 4 \
        --no-compile \
        --checkpoint-dir "${CKPT_DIR}"
fi

echo ">>> [2/5] Phase A: Frozen Feature & Ground-Truth Target Extraction"
if [ -f "${OUT_ROOT}/encoder_features.h5" ] && [ "${FORCE_RETRAIN:-0}" = "0" ]; then
    echo "  Reusing existing Phase A HDF5: ${OUT_ROOT}/encoder_features.h5"
else
    $TORCHRUN --master_port=29702 --rdzv_id="${JOB_ID}_pa" --rdzv_endpoint="${MASTER_ADDR}:29702" \
        -m src.pipeline.phase_a_encode \
        --config configs/phased_pipeline.json \
        --domain "${DOMAIN}" \
        --output "${OUT_ROOT}/encoder_features.h5"
fi

echo ">>> [3/5] Phase B: Causal VAE Level 2 + Tumor Dice + Stage 3 OOD Calibration"
if [ -f "${OUT_ROOT}/latent_decomposition.h5" ] && [ -f "${CKPT_DIR}/phase_b_vae.pt" ] && [ -f "${CKPT_DIR}/stage3_ood.pt" ] && [ "${FORCE_RETRAIN:-0}" = "0" ]; then
    echo "  Reusing existing Phase B + Stage 3 artifacts: ${OUT_ROOT}/latent_decomposition.h5"
else
    $TORCHRUN --master_port=29703 --rdzv_id="${JOB_ID}_pb" --rdzv_endpoint="${MASTER_ADDR}:29703" \
        -m src.pipeline.phase_b_latents \
        --config configs/phased_pipeline.json \
        --domain "${DOMAIN}" \
        --encoder-features "${OUT_ROOT}/encoder_features.h5" \
        --output "${OUT_ROOT}/latent_decomposition.h5" \
        --checkpoint-dir "${CKPT_DIR}" \
        --stage1-checkpoint "${CKPT_DIR}/stage1_${DOMAIN}_supervisor.pt" \
        --epochs "${PB_EPOCHS:-40}"
fi

echo ">>> [4/5] Phase C: Coupled PDE-NJDE Longitudinal Dynamics Training"
$TORCHRUN --master_port=29704 --rdzv_id="${JOB_ID}_pc" --rdzv_endpoint="${MASTER_ADDR}:29704" \
    -m src.pipeline.phase_c_dynamics \
    --config configs/phased_pipeline.json \
    --domain "${DOMAIN}" \
    --latent-features "${OUT_ROOT}/latent_decomposition.h5" \
    --decoder-checkpoint "${CKPT_DIR}/phase_b_vae.pt" \
    --output "${OUT_ROOT}/counterfactual_results.h5" \
    --checkpoint-dir "${CKPT_DIR}" \
    --epochs "${PC_EPOCHS:-40}"

echo ">>> [5/5] Stage 5 Held-Out Split==2 Digital-Twin Evaluation & Audited Reporting"
python3 -m scripts.evaluation.evaluate_end_to_end \
    --domain "${DOMAIN}" \
    --config configs/phased_pipeline.json \
    --encoder-features "${OUT_ROOT}/encoder_features.h5" \
    --latents "${OUT_ROOT}/latent_decomposition.h5" \
    --stage1-ckpt "${CKPT_DIR}/stage1_${DOMAIN}_supervisor.pt" \
    --phase-b-ckpt "${CKPT_DIR}/phase_b_vae.pt" \
    --stage3-ckpt "${CKPT_DIR}/stage3_ood.pt" \
    --phase-c-ckpt "${CKPT_DIR}/phase_c_njde.pt" \
    --output-dir "${EVAL_DIR}"

echo "=== ALL 5 REAL STAGES COMPLETE: summary=${EVAL_DIR}/end_to_end_eval_${DOMAIN}.json ==="
