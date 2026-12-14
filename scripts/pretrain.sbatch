#!/usr/bin/env bash
#SBATCH --job-name=mouse-get
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=mouse-get-%j.log
set -euo pipefail

# Submit from the checkout after activating the GPU environment. Each rank must
# see the node's full allocation so Lightning can select its local CUDA device.
cd "$SLURM_SUBMIT_DIR"
: "${MOUSE_GET_STORE:?Export the absolute path to mm10-reference}"
: "${MOUSE_GET_OUTPUT:?Export the absolute output directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --kill-on-bad-exit=1 python -m mouse_get.reference_run \
  --stage pretrain --store "$MOUSE_GET_STORE" --collapsed-aging --loader shared \
  --devices "$SLURM_NTASKS" --workers 2 --batch-size 16 \
  --output "$MOUSE_GET_OUTPUT" --name mouse-265 --fit "$@"
