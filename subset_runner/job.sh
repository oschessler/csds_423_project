#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate
set -u
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
srun python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
if [[ "$1" == pretrain ]]; then
    split=splits/cifar10_split_seed1.npz
    srun python "$SUBSET_CODE/make_splits.py" --seed 1 --output "$split"
    srun python "$SUBSET_CODE/pretrain_split.py" --seed 1 --condition-seed 0 --split-file "$split" --output-dir runs/split1/pretrain/seed1 --cue-proportion 0.9
    srun python "$SUBSET_CODE/draw_grid.py" prepare
else
    letters=ABCDEFGHIJ
    draw=${letters:SLURM_ARRAY_TASK_ID:1}
    srun python "$SUBSET_CODE/draw_grid.py" train --draw "$draw"
    srun python "$SUBSET_CODE/draw_grid.py" evaluate --draw "$draw"
fi
