#!/bin/bash -l
#SBATCH --job-name=mmc-eval0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu2080
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/pioneer/users/ops10/MMC/mmc-eval-%j.log

set -eo pipefail

# Remove potentially conflicting inherited library paths.
unset LD_LIBRARY_PATH
unset LD_PRELOAD

cd "$SLURM_SUBMIT_DIR"

echo "Checking Apptainer installation..."
/usr/bin/apptainer --version
ldd /usr/bin/apptainer | grep seccomp || true

image=/mnt/vstor/CSE_MSE_RXF131/sdle-ondemand/build_link/apt_gpu-pt.sif

# Locate the container runtime on the compute node.
if ! command -v apptainer && ! command -v singularity; then
    module load singularity
fi

runtime=$(command -v apptainer || command -v singularity)

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

echo "Host GPU information:"
nvidia-smi

echo "Launching container..."

# Launch the same container used by OnDemand.
packages=/mnt/vstor/CSE_MSE_RXF131/sdle-ondemand/ubuntu2204/python310

"$runtime" exec --nv \
    -B /mnt,/scratch \
    -B "$packages:/usr/local/lib/python3.10/dist-packages:ro" \
    --pwd "$PWD" \
    "$image" /bin/bash -c '
        export LD_LIBRARY_PATH="/.singularity.d/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "Container GPU information:"
        nvidia-smi
        exec /usr/bin/python -u -
    ' <<'PY'
import os
import sys
import tempfile
from pathlib import Path

import torch
import torchvision

# Verify GPU availability.
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Stopping before training.")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

# Verify scratch links and write permissions.
root = Path("runs/split0/draws_seed0")
scratch = Path("/scratch/pioneer/users/ops10/MMC/draws_seed0")

for name in [
    "D/CBFT/n250/lr0.1",
    "D/CBFT/n500",
    "D/CBFT/n1000",
    *"EFGHIJ",
]:
    path = root / name

    if (
        not path.is_symlink()
        or not path.is_dir()
        or not path.samefile(scratch / name)
    ):
        raise SystemExit(f"Check scratch link: {path}")

    with tempfile.NamedTemporaryFile(dir=path) as f:
        f.write(b"test")

    print(f"PASS: {path}")

print("All nine scratch links passed. Starting seed 0.")

# Resume the existing training grid.
os.environ["PYTHONUNBUFFERED"] = "1"

os.execv(
    sys.executable,
    [sys.executable, "-u", "draw_grid.py", "evaluate"]
)
PY

echo "Evaluation finished at $(date)"