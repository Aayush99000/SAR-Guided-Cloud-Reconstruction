#!/bin/bash
# =============================================================================
# 03_eval_ts.slurm — Evaluate the SEN12MS-CR-TS bridge on the official test split
# =============================================================================
# Array task 0 = "ours":       target excluded from the inputs (default config)
# Array task 1 = "uncrtaints": target may be one of the inputs, reproducing the
#                              UnCRtainTS fixed_sampler with min_cov=0 / max_cov=1
# Both use eval_target_policy=least_cloudy, eval_input_policy=first.
#
# First argument picks the experiment (v1 | tsar | ..., see 02_train_ts.slurm):
#   sbatch scripts/slurm/03_eval_ts.slurm tsar
# Optional second argument official (default) | legacy, as in 02_train_ts.slurm;
# legacy evaluates the pre-Nov-2026 checkpoints (bridge_ts_<exp>, results ts_<exp>).
# Override checkpoint:
#   sbatch --export=ALL,CKPT=/path/to/epoch_0100.ckpt scripts/slurm/03_eval_ts.slurm v1
# Variant run (extra overrides, results under ts_<exp>_<tag>):
#   TAG=composite EXTRA_ARGS=data.composite_output=true NFE_LIST="1 3" \
#       sbatch --array=0 scripts/slurm/03_eval_ts.slurm v1
# =============================================================================
#SBATCH --job-name=eval_ts
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/eval_ts_%A_%a.out
#SBATCH --error=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/eval_ts_%A_%a.err

set -euo pipefail

SCRATCH="/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction"
EXP="${1:-v1}"
case "${EXP}" in
    v1)   EXTRA_CONFIGS="configs/sen12mscrts.yaml" ;;
    tsar) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_tsar.yaml" ;;
    # loss / temporal were trained with the uniform loss (alpha 0.5): keep it
    loss) EXTRA_CONFIGS="configs/sen12mscrts.yaml loss.alpha=0.5" ;;
    mask) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_mask.yaml" ;;
    tsar_mask) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_tsar.yaml configs/sen12mscrts_mask.yaml" ;;
    temporal) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml loss.alpha=0.5" ;;
    temporal_a08) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml" ;;
    temporal_concat) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_temporal_concat.yaml" ;;
    # ablation: temporal_a08 without the target day-of-year conditioning
    temporal_nodoy) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml model.date_conditioning=false" ;;
    tsar_temporal) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_tsar.yaml configs/sen12mscrts_temporal.yaml" ;;
    tsar_temporal_change) EXTRA_CONFIGS="configs/sen12mscrts.yaml configs/sen12mscrts_tsar.yaml configs/sen12mscrts_temporal.yaml configs/sen12mscrts_sar_change.yaml" ;;
    *)    echo "[ERROR] unknown experiment '${EXP}' (expected v1 | tsar | loss | mask | tsar_mask | temporal | temporal_a08 | temporal_concat | temporal_nodoy | tsar_temporal | tsar_temporal_change)"; exit 1 ;;
esac
# Second argument: official (default; UnCRtainTS split, runs named *_official) or
# legacy (the pre-Nov-2026 split that trained on copies of three test tiles).
SPLIT="${2:-official}"
case "${SPLIT}" in
    official) RUN_SUFFIX="_official" ;;
    legacy)   RUN_SUFFIX=""; EXTRA_CONFIGS="${EXTRA_CONFIGS} data.ts.split_protocol=legacy" ;;
    *)        echo "[ERROR] unknown split '${SPLIT}' (expected official | legacy)"; exit 1 ;;
esac
# Optional third argument: the training seed, as in 02_train_ts.slurm (default 42);
# other seeds read bridge_ts_<exp><split suffix>_s<seed> and write ts_<exp>..._s<seed>.
SEED="${3:-42}"
if [[ "${SEED}" != "42" ]]; then RUN_SUFFIX="${RUN_SUFFIX}_s${SEED}"; fi
CKPT="${CKPT:-${SCRATCH}/outputs/checkpoints/bridge_ts_${EXP}${RUN_SUFFIX}/best.ckpt}"
TAG="${TAG:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
NFE_LIST="${NFE_LIST:-1 3 5 10}"
RUN="ts_${EXP}${RUN_SUFFIX}${TAG:+_${TAG}}"
BACKUP_ROOT="/home/katoch.aa/SAR-Diffusion-Bridge/results/eval_${RUN}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) PROTOCOL="ours";       PROTO_ARGS="data.ts.exclude_target_from_inputs=true" ;;
    1) PROTOCOL="uncrtaints"; PROTO_ARGS="data.ts.exclude_target_from_inputs=false" ;;
    *) echo "[ERROR] unknown array task ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac
OUT_DIR="${SCRATCH}/outputs/eval/${RUN}/${PROTOCOL}"

CONDA_BASE="/shared/EL9/explorer/anaconda3/2024.06"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate cloud-env
export TORCH_HOME="/scratch/katoch.aa/.cache/torch"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${SCRATCH}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  SEN12MS-CR-TS test evaluation — experiment: ${EXP}  protocol: ${PROTOCOL}"
echo "  Job ID : ${SLURM_JOB_ID}   Node: ${SLURMD_NODENAME}"
echo "  Ckpt   : ${CKPT}"
echo "  Out    : ${OUT_DIR}"
echo "  Extra  : ${EXTRA_ARGS:-none}   NFE: ${NFE_LIST}"
echo "  Start  : $(date)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python -c "import torch; print(f'[INFO] PyTorch {torch.__version__} | {torch.cuda.get_device_name(0)}')"

if [[ ! -f "${CKPT}" ]]; then
    echo "[ERROR] Checkpoint not found: ${CKPT}"
    exit 1
fi

PYTHONPATH="${SCRATCH}" python train/evaluate.py \
    --config ${EXTRA_CONFIGS} \
    --ckpt "${CKPT}" \
    --nfe ${NFE_LIST} \
    --viz-every 50 \
    --lpips \
    --out-dir "${OUT_DIR}" \
    training.num_workers=12 \
    ${PROTO_ARGS} ${EXTRA_ARGS}

# Scratch can be purged; back up the small result files (not the PNG strips).
mkdir -p "${BACKUP_ROOT}/${PROTOCOL}"
rsync -a --exclude='visualizations/' "${OUT_DIR}/" "${BACKUP_ROOT}/${PROTOCOL}/" \
    && echo "[INFO] Metrics backed up to ${BACKUP_ROOT}/${PROTOCOL}" \
    || echo "[WARN] Backup to home failed (quota?) — results remain in ${OUT_DIR}"

echo "[INFO] Done: $(date)"
