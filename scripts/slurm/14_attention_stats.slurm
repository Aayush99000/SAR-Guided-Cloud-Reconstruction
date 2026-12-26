#!/bin/bash
# =============================================================================
# 14_attention_stats.slurm — Where the temporal attention of the seed-42 model
# puts its weight (scripts/attention_stats.py), our protocol, one step, sharded.
# =============================================================================
#   sbatch --array=0-3 scripts/slurm/14_attention_stats.slurm
# Results: outputs/eval/attn_stats/full/shard<K>.csv
# =============================================================================
#SBATCH --job-name=attn_stats
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/attn_%A_%a.out
set -euo pipefail
source /shared/EL9/explorer/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate cloud-env
export TORCH_HOME=/scratch/katoch.aa/.cache/torch OMP_NUM_THREADS=6
cd /scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction
N=${NSHARD:-4}; K=${SLURM_ARRAY_TASK_ID:-0}
PYTHONPATH=$PWD python scripts/attention_stats.py --config configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml \
  data.ts.exclude_target_from_inputs=true training.num_workers=2 \
  --ckpt outputs/checkpoints/bridge_ts_temporal_a08_official/best.ckpt \
  --out outputs/eval/attn_stats/${TAG:-full}/shard$K.csv --shard $K/$N ${LIMIT:+--limit $LIMIT}
