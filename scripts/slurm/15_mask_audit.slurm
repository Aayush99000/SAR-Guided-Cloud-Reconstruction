#!/bin/bash
# =============================================================================
# 15_mask_audit.slurm — Opacity of the input dates the cloud mask marks fully
# cloudy (scripts/mask_audit.py), our protocol, test split, CPU.
# =============================================================================
#   sbatch scripts/slurm/15_mask_audit.slurm [--limit 30 --n-show 8]
# Results: outputs/eval/mask_audit/{dates.csv,sample.csv,grid.png}
# =============================================================================
#SBATCH --job-name=mask_audit
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/mask_audit_%j.out
set -euo pipefail
source /shared/EL9/explorer/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate cloud-env
export TORCH_HOME=/scratch/katoch.aa/.cache/torch OMP_NUM_THREADS=2
cd /scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction
PYTHONPATH=$PWD python scripts/mask_audit.py --config configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml \
  data.ts.exclude_target_from_inputs=true --out-dir "${OUT_DIR:-outputs/eval/mask_audit}" "$@"
