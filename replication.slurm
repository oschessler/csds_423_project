#!/bin/bash
#SBATCH --job-name=cbft-rep
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0
#SBATCH --output=replication-%A-%a.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate
set -u
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
seed="${SLURM_ARRAY_TASK_ID}"
base="runs/replication/seed$seed"
split="$base/split.npz"
checkpoint="$base/pretrain/final.pth"
common=(--replication --seed "$seed" --split-file "$split" --num-workers 3)

srun python -c 'import torch; assert torch.cuda.is_available(), "Missing CUDA"; print(torch.cuda.get_device_name(0))'
srun python replication_split.py --seed "$seed" --output "$split"
if [[ ! -s "$checkpoint" ]]; then
    srun python pretrain_split.py "${common[@]}" --output-dir "$base/pretrain" --cue-proportion 0.9 --n-epochs 100
fi

for method in naive_ft CBFT; do
    for rate in 0.001 0.01 0.1; do
        trial="$base/$method/n2500/lr$rate"
        if [[ -s "$trial/summary.json" && -s "$trial/final.pth" ]]; then
            continue
        fi
        srun python finetune_split.py "${common[@]}" --checkpoint "$checkpoint" \
            --method "$method" --lr "$rate" --n-clean 2500 --n-epochs 20 --output-dir "$trial"
    done
done

if [[ ! -s "$base/test/all_metrics.json" ]]; then
    srun python evaluate_trials.py --replication --root "$base" --output-dir "$base/test" \
        --cue-proportion 0.9 --condition-seed 0 --num-workers 3
fi
