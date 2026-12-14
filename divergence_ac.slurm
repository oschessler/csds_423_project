#!/bin/bash
#SBATCH --job-name=cbft-diag
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=diag-%A-%a.log

set -eo pipefail
repo="$HOME/csds_423_project"
module load Python/3.11.5-GCCcore-13.2.0
source "$repo/.venv/bin/activate"
set -u
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
data="/scratch/markov3/users/$USER/csds_423_project/datasets"
test -s "$data/cifar10/cifar-10-batches-py/data_batch_1"
variants=(A C A C)
seeds=(1 1 3 3)
variant=${variants[$SLURM_ARRAY_TASK_ID]}
seed=${seeds[$SLURM_ARRAY_TASK_ID]}
run="/scratch/markov3/users/$USER/csds_423_project/runs/diagnostics/$SLURM_ARRAY_JOB_ID/$variant-seed$seed"
mkdir -p "$(dirname "$run")"
mkdir "$run"
cd "$run"
ln -s "$data" datasets
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
echo "Diagnostic $variant seed $seed in $run"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
if [[ $variant == A ]]; then
    python "$repo/trainer.py" --seed "$seed" --model res18 --base_dataset CIFAR10 \
        --cue_type box --cue_proportion 0.9 --start_lr 0.1 --batch_size 256 --n_epochs 5
else
    python "$repo/replication_split.py" --seed "$seed" --output split.npz
    python "$SLURM_SUBMIT_DIR/pretrain_split.py" --replication --author-loader \
        --seed "$seed" --split-file split.npz --output-dir pretrain --num-workers 4 --n-epochs 5
fi
