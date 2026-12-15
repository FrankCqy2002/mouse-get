#!/usr/bin/env bash
#SBATCH --job-name=mouse-get-diagnose
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --qos=h168
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=mouse-get-diagnose-%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit via sbatch from the project root}"
if [[ -x .venv/bin/python ]]; then
    export PATH="$PWD/.venv/bin:$PATH"
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -c 'import torch; print(torch.cuda.get_device_name())'
python -m mouse_get.diagnose --store "${MOUSE_GET_STORE:-$PWD/data/genome-265-ac05/mm10-reference}" \
    --output "diagnose-${SLURM_JOB_ID}.json" "$@"
