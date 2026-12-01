#!/bin/bash
#SBATCH --account=numedai-scale
#SBATCH --partition=booster
#SBATCH --job-name=horizon-real-hdf5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=00:15:00
#SBATCH --output=/e/scratch/numedai-scale/mitura1/horizon_logs/real_hdf5_%j.out
#SBATCH --error=/e/scratch/numedai-scale/mitura1/horizon_logs/real_hdf5_%j.err
# ═══════════════════════════════════════════════════════════════════════════════
# Milestone 1: Real HDF5 DataLoader Integration & I/O-vs-Compute Overlap Benchmark
#
# Reads real 3D medical volumes from data/hdf5/horizon_master.vds.h5
# (backed by gbm_lumiere.h5 and breast_ispy2_s00..s07.h5):
#   1. Phase A LUMIERE (4,256,256,192), num_workers=0 (un-overlapped sync I/O)
#   2. Phase A LUMIERE (4,256,256,192), num_workers=8, prefetch=2 (pipelined I/O)
#   3. Phase A I-SPY2 Breast (4,256,256,128), num_workers=8
#   4. Phase B End-to-End Real LUMIERE + stage2_causal_vae checkpoint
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
OUTPUT_BASE="/e/scratch/numedai-scale/mitura1/horizon_profiling/real_hdf5_${JOB_ID}"
mkdir -p "$OUTPUT_BASE" "/e/scratch/numedai-scale/mitura1/horizon_logs"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
unset CUDA_VISIBLE_DEVICES

TORCHRUN="torchrun --nnodes=1 --nproc_per_node=4 --master_addr=${MASTER_ADDR} --rdzv_backend=c10d"
BENCH="scripts/profile_scaling_benchmark.py"

echo ">>> 1. Phase A Real HDF5 (LUMIERE 256x256x192) - Sync I/O (num_workers=0)"
$TORCHRUN --master_port=29601 --rdzv_id="${JOB_ID}_sync" --rdzv_endpoint="${MASTER_ADDR}:29601" \
    $BENCH --ngpus 4 --phases A \
    --data-mode hdf5 --vds-path data/hdf5/horizon_master.vds.h5 --hdf5-cohorts lumiere \
    --num-workers 0 \
    --feature-size 192 --vol-shape 4,256,256,192 --batch-a 2 \
    --max-steps 8 --use-fsdp --use-compile --pretrained-a vocomni_h \
    --output-dir "$OUTPUT_BASE" --run-label "hdf5_lumiere_sync_w0"

echo ">>> 2. Phase A Real HDF5 (LUMIERE 256x256x192) - Async Prefetch (num_workers=8)"
$TORCHRUN --master_port=29602 --rdzv_id="${JOB_ID}_async" --rdzv_endpoint="${MASTER_ADDR}:29602" \
    $BENCH --ngpus 4 --phases A \
    --data-mode hdf5 --vds-path data/hdf5/horizon_master.vds.h5 --hdf5-cohorts lumiere \
    --num-workers 8 --prefetch-factor 2 \
    --feature-size 192 --vol-shape 4,256,256,192 --batch-a 2 \
    --max-steps 8 --use-fsdp --use-compile --pretrained-a vocomni_h \
    --output-dir "$OUTPUT_BASE" --run-label "hdf5_lumiere_async_w8"

echo ">>> 3. Phase A Real HDF5 (I-SPY2 Breast 256x256x128) - Async Prefetch (num_workers=8)"
$TORCHRUN --master_port=29603 --rdzv_id="${JOB_ID}_ispy2" --rdzv_endpoint="${MASTER_ADDR}:29603" \
    $BENCH --ngpus 4 --phases A \
    --data-mode hdf5 --vds-path data/hdf5/horizon_master.vds.h5 --hdf5-cohorts ispy2_ispy2,ispy2_acrin_6698 \
    --num-workers 8 --prefetch-factor 2 \
    --feature-size 48 --vol-shape 4,256,256,128 --batch-a 4 \
    --max-steps 8 \
    --output-dir "$OUTPUT_BASE" --run-label "hdf5_ispy2_async_w8"

echo ">>> 4. Phase B Real HDF5 End-to-End (LUMIERE 256x256x128) + stage2_causal_vae"
set +e
$TORCHRUN --master_port=29604 --rdzv_id="${JOB_ID}_phaseb" --rdzv_endpoint="${MASTER_ADDR}:29604" \
    $BENCH --ngpus 4 --phases B \
    --data-mode hdf5 --vds-path data/hdf5/horizon_master.vds.h5 --hdf5-cohorts lumiere \
    --num-workers 8 --prefetch-factor 2 \
    --vol-shape-b 256,256,128 --l2-channels 256 --batch-b 1 --grad-accum-b 4 \
    --max-steps 8 --use-fsdp --no-compile-b --pretrained-b stage2_causal_vae \
    --output-dir "$OUTPUT_BASE" --run-label "hdf5_phaseb_lumiere"
set -euo pipefail

python3 - << PYEOF
import json, os, glob

out_base = "$OUTPUT_BASE"
print("\n" + "=" * 92)
print("REAL HDF5 DATALOADER I/O-VS-COMPUTE OVERLAP SUMMARY")
print("=" * 92)
print(f"{'Run':<28} {'Phase':<6} {'Thrpt':<12} {'VRAM':<10} {'Exposed I/O':<13} {'Compute':<12} {'Stall%':<8} {'Overlap%'}")
print("-" * 92)
for p in sorted(glob.glob(f"{out_base}/*/scaling_results.json")):
    d = json.load(open(p))
    lbl = d["run_label"]
    for ph, r in d["phases"].items():
        io = r.get("io_profile", {})
        print(
            f"{lbl:<28} {ph:<6} {r['throughput_vol_s']:>6.2f} vol/s "
            f"{r['peak_vram_gb']:>6.2f} GB "
            f"{io.get('io_wait_ms_avg', 0):>7.1f} ms/st "
            f"{io.get('compute_ms_avg', 0):>7.1f} ms  "
            f"{io.get('io_stall_pct', 0):>5.1f}%  "
            f"{io.get('overlap_efficiency_pct', 0):>6.1f}%"
        )
print("=" * 92)
PYEOF
