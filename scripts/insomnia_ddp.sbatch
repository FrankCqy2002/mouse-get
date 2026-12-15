#!/usr/bin/env bash
#SBATCH --job-name=mouse-get-ddp
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --qos=h168
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=02:00:00
#SBATCH --output=mouse-get-ddp-%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit via sbatch from the project root}"
if [[ -x .venv/bin/python ]]; then
    export PATH="$PWD/.venv/bin:$PATH"
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MOUSE_GET_OUTPUT="${MOUSE_GET_OUTPUT:-$PWD/runs}"
export MOUSE_GET_STORE="${MOUSE_GET_STORE:-$PWD/data/genome-265-ac05/mm10-reference}"
name="mouse-265-ddp-${SLURM_JOB_ID}"
run="$MOUSE_GET_OUTPUT/mouse-get/$name"
if [[ $# != 1 || $1 != --fit-and-score || $SLURM_NTASKS -lt 2 ]]; then
    echo "Use sbatch scripts/insomnia_ddp.sbatch --fit-and-score with at least two GPUs" >&2
    exit 2
fi
if [[ -e $run ]]; then
    echo "A run already exists at $run" >&2
    exit 2
fi
args=(experiment=pilot machine=distributed "machine.devices=$SLURM_NTASKS" "name=$name")
launch=(srun --kill-on-bad-exit=1 --gpu-bind=none python -m mouse_get.experiment)
srun --kill-on-bad-exit=1 --gpu-bind=none python scripts/check_ddp_devices.py
echo "Starting distributed training at $(date -Is)"
"${launch[@]}" "${args[@]}" action=fit
echo "Finished fit at $(date -Is)"
test -s "$run/distributed.json"
test -s "$run/checkpoints/last.ckpt"
test -s "$run/checkpoints/best.ckpt"
python scripts/pilot_loss.py "$run" --save
"${launch[@]}" "${args[@]}" action=score_splits "checkpoint=$run/checkpoints/best.ckpt"
test -s "$run/split-scores.json"
echo "Finished frozen checkpoint scoring at $(date -Is)"
