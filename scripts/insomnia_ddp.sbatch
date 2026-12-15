#!/usr/bin/env bash
#SBATCH --job-name=mouse-get-ddp
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --qos=h168
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=02:00:00
#SBATCH --output=mouse-get-ddp-%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit via sbatch from the project root}"
export MOUSE_GET_OUTPUT="${MOUSE_GET_OUTPUT:-$PWD/runs}"
export MOUSE_GET_STORE="${MOUSE_GET_STORE:-$PWD/data/genome-265-ac05/mm10-reference}"
name="mouse-265-ddp-${SLURM_JOB_ID}"
run="$MOUSE_GET_OUTPUT/mouse-get/$name"
if [[ $# != 1 || $1 != --fit-and-score ]]; then
    echo "Use sbatch scripts/insomnia_ddp.sbatch --fit-and-score with at least two GPUs" >&2
    exit 2
fi
if [[ -e $run ]]; then
    echo "A run already exists at $run" >&2
    exit 2
fi
source scripts/ddp_env.sh
args=(experiment=pilot machine=distributed "machine.devices=$devices" "name=$name")
launch=("${launcher[@]}" --module mouse_get.experiment)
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
