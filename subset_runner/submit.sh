#!/bin/bash
# Run from the HPC repository root. Keep the working branch untouched.
set -eo pipefail
module load git
set -u
export SUBSET_SEED=1
base="runs/split1"
mkdir -p "$base"
# Snapshot Owen's code once so subsequent git switches cannot change queued jobs.
work=$(mktemp -d "$base/runner.XXXXXX")
git archive 4b6f58b -- '*.py' | tar -xf - -C "$work"
cp subset_runner/draw_grid.py "$work/"
export SUBSET_CODE="$work"
test -f "$work/finetune_draws.py"
test -f .venv/bin/python
test -f datasets/cifar10/cifar-10-batches-py/data_batch_1
if [[ -e "$base/draws_seed1" || -e "$base/pretrain/seed1" || -e splits/cifar10_split_seed1.npz ]]; then
    echo "Existing seed 1 data detected. Inspect before resuming."
    exit 1
fi
options=(-A "${1:?Supply Slurm account}" -p markov_gpu --gres=gpu:1 -c 4 --mem=16G --time=08:00:00 --parsable)
pre=$(sbatch "${options[@]}" -J sub1-pre -o "$base/pre-%j.log" subset_runner/job.sh pretrain)
echo "Pretraining job: $pre"
draws=$(sbatch "${options[@]}" -J sub1-draw --dependency="afterok:${pre%%;*}" --kill-on-invalid-dep=yes --array=0-9%2 -o "$base/draw-%A-%a.log" subset_runner/job.sh draw)
echo "Draw array: $draws"
