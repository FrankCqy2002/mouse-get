#!/usr/bin/env bash
#SBATCH --job-name=mouse-get
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --output=mouse-get-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
: "${MOUSE_GET_STORE:?Export the absolute path to mm10-reference}"
: "${MOUSE_GET_OUTPUT:?Export the absolute output directory}"
source scripts/ddp_env.sh
if [[ ${1:-} == --* ]]; then
  # Preserve flag-based submissions made with earlier versions of the template.
  exec "${launcher[@]}" --module mouse_get.reference_run \
    --stage pretrain --store "$MOUSE_GET_STORE" --loader shared \
    --devices "$devices" --workers 2 --batch-size 16 \
    --output "$MOUSE_GET_OUTPUT" --name mouse-265 --fit "$@"
fi
exec "${launcher[@]}" --module mouse_get.experiment \
  experiment=pretrain machine=distributed "machine.devices=$devices" \
  data.loader=shared action=fit "$@"
