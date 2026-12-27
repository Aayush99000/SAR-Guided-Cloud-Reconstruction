#!/bin/bash
# =============================================================================
# 13_probes_cpu.slurm — Test-time probes of the seed-42 temporal model on CPU,
# sharded (train/evaluate.py --shard K/N --probe P), our protocol, NFE 3.
# =============================================================================
#   sbatch --array=0-39%12 scripts/slurm/13_probes_cpu.slurm
#   array index = probe * 8 + shard, probes: none sar_mean no_bias no_null masked_mean
# Results: outputs/eval/probe_cpu/<probe>/shard<K>/metrics/test_metrics_nfe3.csv
# =============================================================================
#SBATCH --job-name=probe_cpu
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction/logs/slurm/probe_cpu_%A_%a.out
set -euo pipefail
source /shared/EL9/explorer/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate cloud-env
export TORCH_HOME=/scratch/katoch.aa/.cache/torch OMP_NUM_THREADS=6
cd /scratch/katoch.aa/SAR-Guided-Cloud-Reconstruction
PROBES=(none sar_mean no_bias no_null masked_mean); N=8
P=${PROBES[$((SLURM_ARRAY_TASK_ID / N))]}; K=$((SLURM_ARRAY_TASK_ID % N))
CK=outputs/checkpoints/bridge_ts_temporal_a08_official/best.ckpt
PYTHONPATH=$PWD python train/evaluate.py --config configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml \
  data.ts.exclude_target_from_inputs=true training.num_workers=2 --ckpt $CK --nfe 3 --batch-size 4 \
  --shard $K/$N $( [ "$P" = none ] || echo --probe $P ) --out-dir outputs/eval/probe_cpu/$P/shard$K
