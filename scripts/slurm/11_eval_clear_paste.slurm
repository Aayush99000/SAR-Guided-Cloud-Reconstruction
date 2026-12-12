#!/bin/bash
# =============================================================================
# 11_eval_clear_paste.slurm — date-gated clear-pixel paste-back (no retraining)
# =============================================================================
# Runs scripts/eval_clear_paste.py on val and test, both protocols, NFE 3:
#   sbatch scripts/slurm/11_eval_clear_paste.slurm <exp> <run dir> <tag> [extra args]
#   sbatch scripts/slurm/11_eval_clear_paste.slurm temporal_a08 bridge_ts_temporal_a08_official_s1 a08_s1_e100
# CKPT=<file name in the run dir> picks the checkpoint (default latest.ckpt).
# Results: outputs/eval/paste_<tag>/paste_<split>_<protocol>.csv (+ home backup).
# =============================================================================
#SBATCH --job-name=paste
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/paste_%j.out
#SBATCH --error=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/paste_%j.err

set -euo pipefail

SCRATCH="/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction"
EXP="${1:?experiment (v1 | temporal_a08 | ...)}"
RUN_DIR="${2:?run directory under outputs/checkpoints}"
TAG="${3:?tag for the output directory}"
shift 3
case "${EXP}" in
    v1)           EXTRA_CONFIGS="configs/sen12mscrts.yaml" ;;
    temporal_a08) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml" ;;
    *)            echo "[ERROR] unknown experiment '${EXP}' (expected v1 | temporal_a08)"; exit 1 ;;
esac
CKPT="${SCRATCH}/outputs/checkpoints/${RUN_DIR}/${CKPT:-latest.ckpt}"
OUT_DIR="${SCRATCH}/outputs/eval/paste_${TAG}"
BACKUP="/home/katoch.aa/SAR-Diffusion-Bridge/results/eval_paste_${TAG}"

CONDA_BASE="/shared/EL9/explorer/anaconda3/2024.06"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate cloud-env
export TORCH_HOME="/scratch/katoch.aa/.cache/torch"
cd "${SCRATCH}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Clear-pixel paste-back — ${EXP}  ckpt: ${CKPT}"
echo "  Job ID : ${SLURM_JOB_ID}   Node: ${SLURMD_NODENAME}   Extra: $*"
echo "  Out    : ${OUT_DIR}"
echo "  Start  : $(date)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
[[ -f "${CKPT}" ]] || { echo "[ERROR] Checkpoint not found: ${CKPT}"; exit 1; }

PYTHONPATH="${SCRATCH}" python scripts/eval_clear_paste.py \
    --ckpt "${CKPT}" --config ${EXTRA_CONFIGS} \
    --splits val test --protocols ours uncrtaints \
    --nfe 3 --lpips --num-workers 10 --out-dir "${OUT_DIR}" "$@"

mkdir -p "${BACKUP}"
rsync -a "${OUT_DIR}/" "${BACKUP}/" && echo "[INFO] Backed up to ${BACKUP}" || echo "[WARN] backup failed"
echo "[INFO] Done: $(date)"
