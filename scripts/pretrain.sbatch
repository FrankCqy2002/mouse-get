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
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
srun --kill-on-bad-exit=1 --gpu-bind=none python scripts/check_ddp_devices.py
if [[ ${1:-} == --* ]]; then
  # Preserve flag-based submissions made with earlier versions of the template.
  exec srun --kill-on-bad-exit=1 --gpu-bind=none python -m mouse_get.reference_run \
    --stage pretrain --store "$MOUSE_GET_STORE" --loader shared \
    --devices "$SLURM_NTASKS" --workers 2 --batch-size 16 \
    --output "$MOUSE_GET_OUTPUT" --name mouse-265 --fit "$@"
fi
exec srun --kill-on-bad-exit=1 --gpu-bind=none python -m mouse_get.experiment \
  experiment=pretrain machine=distributed "machine.devices=$SLURM_NTASKS" \
  data.loader=shared action=fit "$@"
