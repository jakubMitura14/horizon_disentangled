#!/bin/bash
#SBATCH --account=numedai-scale
#SBATCH --partition=booster
#SBATCH --job-name=horizon-multinode
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:15:00
#SBATCH --output=/e/scratch/numedai-scale/mitura1/horizon_logs/multinode_%j.out
#SBATCH --error=/e/scratch/numedai-scale/mitura1/horizon_logs/multinode_%j.err
# ═══════════════════════════════════════════════════════════════════════════════
# Milestone 3: Multi-Node Scaling Benchmark (2–4 Nodes / 8–16 GH200 GPUs)
#
# Launches one `torchrun` per node via `srun` across Slingshot-11 interconnect
# to measure inter-node FSDP FULL_SHARD + DDP weak/strong scaling for Phases A, B, C.
#
# Usage:
#   sbatch scripts/profile_multinode_jupiter.sbatch            # 2 nodes = 8 GPUs
#   sbatch --nodes=4 scripts/profile_multinode_jupiter.sbatch  # 4 nodes = 16 GPUs
# ═══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

module purge 2>/dev/null || true
module load Stages/2026 2>/dev/null || true
module load GCCcore/14.3.0 2>/dev/null || true
module load Python 2>/dev/null || true

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/scripts/profile_scaling_benchmark.py" ]; then
    REPO="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/repr/scripts/profile_scaling_benchmark.py" ]; then
    REPO="${SLURM_SUBMIT_DIR}/repr"
else
    REPO="/e/project1/numedai-scale/mitura1/horizon_disentangled/repr"
fi
cd "$REPO"

if [ -f "/e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh" ]; then
    source /e/project1/numedai-scale/mitura1/venvs/activate_lymph.sh
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=16
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=NVL
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

JOB_ID="${SLURM_JOB_ID:-manual_$(date +%s)}"
NNODES="${SLURM_JOB_NUM_NODES:-2}"
NGPUS=$((NNODES * 4))
OUTPUT_BASE="/e/scratch/numedai-scale/mitura1/horizon_profiling/multinode_${NNODES}n_${NGPUS}g_${JOB_ID}"
mkdir -p "$OUTPUT_BASE" "/e/scratch/numedai-scale/mitura1/horizon_logs"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
unset CUDA_VISIBLE_DEVICES

echo "════════════════════════════════════════════════════════════════"
echo "Horizon — Multi-Node Scaling Benchmark (Slingshot-11)"
echo "Job ID:       $JOB_ID"
echo "Nodes:        $NNODES ($(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '))"
echo "Total GPUs:   $NGPUS"
echo "Master:       $MASTER_ADDR"
echo "Output:       $OUTPUT_BASE"
echo "════════════════════════════════════════════════════════════════"

BENCH="scripts/profile_scaling_benchmark.py"

# Run apples-to-apples scaling config matching Job 3114093 (1-GPU & 4-GPU baseline)
echo ">>> Apples-to-apples Multi-Node Scaling (Phases A, B, C sequentially for total FSDP throughput)"
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
    torchrun \
        --nnodes="$NNODES" \
        --nproc_per_node=4 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:29700" \
        --rdzv_id="${JOB_ID}_scale" \
        "$BENCH" \
        --ngpus "$NGPUS" --phases A,B,C \
        --batch-a 8 --batch-b 32 --pde-shape 48,56,40 --dx-mm 4.0 --batch-c 56 \
        --grad-accum-b 2 --max-steps 10 \
        --use-fsdp --use-spectral \
        --output-dir "$OUTPUT_BASE" --run-label "${NGPUS}gpu_scaling"

# Zero-cropping native 3D VoComni-H FSDP multi-node across Slingshot-11
# (--use-compile fuses Swin3D window-attention so batch=2/gpu fits in ~50 GB instead of eager OOM)
echo ">>> Zero-Cropping VoComni-H 998.9M FSDP+compile across ${NNODES} nodes (${NGPUS} GPUs)"
set +e
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
    torchrun \
        --nnodes="$NNODES" \
        --nproc_per_node=4 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:29701" \
        --rdzv_id="${JOB_ID}_native_a" \
        "$BENCH" \
        --ngpus "$NGPUS" --phases A \
        --feature-size 192 --vol-shape 4,256,256,192 --batch-a 2 \
        --max-steps 8 --use-fsdp --use-compile --pretrained-a vocomni_h \
        --output-dir "$OUTPUT_BASE" --run-label "${NGPUS}gpu_vocomni_native"

# Zero-cropping native 3D CausalVAE FSDP multi-node across Slingshot-11
echo ">>> Zero-Cropping CausalVAE FSDP across ${NNODES} nodes (${NGPUS} GPUs)"
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
    torchrun \
        --nnodes="$NNODES" \
        --nproc_per_node=4 \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:29702" \
        --rdzv_id="${JOB_ID}_native_b" \
        "$BENCH" \
        --ngpus "$NGPUS" --phases B \
        --latent-input-shape 16,64,64,48 --l2-channels 256 --batch-b 4 --grad-accum-b 4 \
        --max-steps 8 --use-fsdp --no-compile-b \
        --output-dir "$OUTPUT_BASE" --run-label "${NGPUS}gpu_vae_native"
set -euo pipefail

echo "✓ Multi-node (${NNODES} nodes, ${NGPUS} GPUs) benchmark complete!"
for f in "$OUTPUT_BASE"/*/scaling_results.json; do
    echo "--- $(dirname "$f" | xargs basename) ---"
    cat "$f"
    echo ""
done
