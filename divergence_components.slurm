#!/bin/bash
#SBATCH --job-name=cbft-components
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-1
#SBATCH --output=components-%A-%a.log

set -eo pipefail
module load Python/3.11.5-GCCcore-13.2.0
source "$HOME/csds_423_project/.venv/bin/activate"
set -u
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
root="/scratch/markov3/users/$USER/csds_423_project"
cd "$SLURM_SUBMIT_DIR"
modes=(cue shuffle)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
out="$root/runs/diagnostics/$SLURM_ARRAY_JOB_ID/$mode-seed1"
data="$root/datasets/cifar10"
export MPLCONFIGDIR="$out/mpl-cache"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
python replication_split.py --seed 1 --output "$out/split.npz" --data-dir "$data"
python pretrain_split.py --replication --author-component "$mode" --split-file "$out/split.npz" \
    --data-dir "$data" --output-dir "$out/pretrain" --seed 1 --n-epochs 5 --num-workers 3
cat "$out/pretrain/history.jsonl"
