#!/bin/bash
# =============================================================================
# 12_protocol_manifest.slurm — Per-patch manifest of the test protocol (dates,
# gaps, target-in-inputs, never-clear fraction) and the trivial baselines
# (composite, least-cloudy input, nearest-in-time clear pixel); see scripts/protocol_manifest.py
# =============================================================================
#   sbatch scripts/slurm/12_protocol_manifest.slurm --baselines [names] [--limit 20]
# Results: outputs/eval/protocol/test_manifest.csv,
#          outputs/eval/trivial_<name>/<protocol>/test_metrics.csv
# =============================================================================
#SBATCH --job-name=protocol
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/protocol_%j.out

set -euo pipefail
SCRATCH="/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction"
CONDA_BASE="/shared/EL9/explorer/anaconda3/2024.06"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate cloud-env
export TORCH_HOME="/scratch/katoch.aa/.cache/torch"
export OMP_NUM_THREADS=2
cd "${SCRATCH}"
PYTHONPATH="${SCRATCH}" python scripts/protocol_manifest.py --config configs/sen12mscrts.yaml \
    --out-dir "${OUT_DIR:-outputs/eval}" --workers 6 "$@"
echo "[INFO] Done: $(date)"
