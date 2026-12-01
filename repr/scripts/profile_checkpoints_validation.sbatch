#!/bin/bash
#SBATCH --account=numedai-scale
#SBATCH --partition=booster
#SBATCH --job-name=horizon-ckpt-val
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=00:30:00
#SBATCH --output=/e/scratch/numedai-scale/mitura1/horizon_logs/ckpt_val_%j.out
#SBATCH --error=/e/scratch/numedai-scale/mitura1/horizon_logs/ckpt_val_%j.err
# ═══════════════════════════════════════════════════════════════════════════════
# Milestone 2: XNAT Checkpoint Integration & Fine-Tuning Validation (4× GH200)
# ═══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

module purge 2>/dev/null || true
module load Stages/2026 2>/dev/null || true
module load GCCcore/14.3.0 2>/dev/null || true
module load Python 2>/dev/null || true

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/scripts/validate_checkpoints.py" ]; then
    REPO="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/repr/scripts/validate_checkpoints.py" ]; then
    REPO="${SLURM_SUBMIT_DIR}/repr"
else
    REPO="/e/project1/numedai-scale/mitura1/horizon_disentangled/repr"
fi
cd "$REPO"

if [ -f "/e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh" ]; then
    source /e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh
fi

export PYTORCH_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=16
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=NVL

JOB_ID="${SLURM_JOB_ID:-manual_$(date +%s)}"
OUT_JSON="/e/scratch/numedai-scale/mitura1/horizon_profiling/ckpt_val_${JOB_ID}/checkpoint_validation.json"
mkdir -p "$(dirname "$OUT_JSON")" "/e/scratch/numedai-scale/mitura1/horizon_logs"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
unset CUDA_VISIBLE_DEVICES

torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr="${MASTER_ADDR}" --master_port=29610 \
    --rdzv_backend=c10d --rdzv_id="${JOB_ID}_ckpt" --rdzv_endpoint="${MASTER_ADDR}:29610" \
    scripts/validate_checkpoints.py \
    --vds-path data/hdf5/horizon_master.vds.h5 \
    --output-json "$OUT_JSON"
