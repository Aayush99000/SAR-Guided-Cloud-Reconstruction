#!/bin/bash
# =============================================================================
# 10_eval_uncrtaints.slurm — Score the pretrained UnCRtainTS / U-TAE models on
# our SEN12MS-CR-TS test samples (scripts/eval_uncrtaints.py)
# =============================================================================
# CPU job: their models are small, and the gpu QOS is kept for training.
# Needs the UnCRtainTS repo in external/UnCRtainTS and its checkpoints in
# external/uncrtaints_ckpt/<name>/ (conf.json + model.pth.tar).
#   sbatch scripts/slurm/10_eval_uncrtaints.slurm <ckpt name> <ours|uncrtaints> [extra args]
#   sbatch scripts/slurm/10_eval_uncrtaints.slurm diagonal_1 uncrtaints --limit 200 --dates bt
# Results: outputs/eval/uncrtaints_<ckpt>/<protocol>/test_metrics<TAG>.csv
# =============================================================================
#SBATCH --job-name=eval_unc
#SBATCH --partition=short
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/eval_unc_%j.out
#SBATCH --error=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/eval_unc_%j.err

set -euo pipefail

SCRATCH="/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction"
CKPT_NAME="${1:?checkpoint name, e.g. diagonal_1}"
PROTOCOL="${2:?ours | uncrtaints}"
shift 2
case "${PROTOCOL}" in
    ours)       PROTO_ARGS="data.ts.exclude_target_from_inputs=true" ;;
    uncrtaints) PROTO_ARGS="data.ts.exclude_target_from_inputs=false" ;;
    *)          echo "[ERROR] unknown protocol '${PROTOCOL}' (expected ours | uncrtaints)"; exit 1 ;;
esac
TAG="${TAG:-}"
OUT="${SCRATCH}/outputs/eval/uncrtaints_${CKPT_NAME}/${PROTOCOL}/test_metrics${TAG:+_${TAG}}.csv"
BACKUP_ROOT="/home/katoch.aa/SAR-Diffusion-Bridge/results/eval_uncrtaints_${CKPT_NAME}/${PROTOCOL}"

CONDA_BASE="/shared/EL9/explorer/anaconda3/2024.06"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate cloud-env
export TORCH_HOME="/scratch/katoch.aa/.cache/torch"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
cd "${SCRATCH}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  UnCRtainTS baseline — checkpoint: ${CKPT_NAME}  protocol: ${PROTOCOL}"
echo "  Job ID : ${SLURM_JOB_ID}   Node: ${SLURMD_NODENAME}   Extra: $*"
echo "  Out    : ${OUT}"
echo "  Start  : $(date)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

PYTHONPATH="${SCRATCH}" python scripts/eval_uncrtaints.py \
    --repo external/UnCRtainTS \
    --ckpt-dir "external/uncrtaints_ckpt/${CKPT_NAME}" \
    --config configs/sen12mscrts.yaml ${PROTO_ARGS} \
    --num-workers 8 --lpips \
    --out "${OUT}" "$@"

mkdir -p "${BACKUP_ROOT}"
cp "${OUT}" "${BACKUP_ROOT}/" \
    && echo "[INFO] Backed up to ${BACKUP_ROOT}" \
    || echo "[WARN] Backup to home failed — results remain in ${OUT}"
echo "[INFO] Done: $(date)"
