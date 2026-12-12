#!/usr/bin/env bash
set -euo pipefail

checkpoint="runs/split0/pretrain/seed0/final.pth"

if [[ ! -f "$checkpoint" ]]; then
    echo "Missing checkpoint: $checkpoint"
    echo "Run this script from the MMC directory."
    exit 1
fi

for method in naive_ft CBFT; do
    learning_rates=(0.001 0.01 0.1)

    for budget in 2500 5000 10000 20000; do
        for lr in "${learning_rates[@]}"; do
            output="runs/split0/seed0/${method}/n${budget}/lr${lr}"

            # Preserve completed runs, including the two already finished.
            if [[ -f "$output/summary.json" && -f "$output/best.pth" ]]; then
                echo "Skipping completed run: $output"
                continue
            fi

            echo "Starting: $method | clean=$budget | lr=$lr"

            python finetune_split.py \
                --method "$method" \
                --checkpoint "$checkpoint" \
                --split-file splits/cifar10_split_seed0.npz \
                --output-dir "$output" \
                --n-clean "$budget" \
                --lr "$lr" \
                --n-epochs 20 \
                --num-workers 4 \
                --seed 0 \
                --condition-seed 0 \
                --eval-cue-proportion 0.9
        done
    done
done

echo "Seed 0 trial grid completed."