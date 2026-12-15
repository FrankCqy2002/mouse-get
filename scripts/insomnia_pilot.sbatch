#!/usr/bin/env bash
#SBATCH --job-name=mouse-get-pilot
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --qos=h168
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=mouse-get-pilot-%j.log
set -euo pipefail

# Run from the checkout with the pinned GET environment activated. The CPU
# check uses exactly the same dataset and model settings as the GPU pilot.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -x .venv/bin/python ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MOUSE_GET_STORE=${MOUSE_GET_STORE:-"$PWD/data/genome-265-ac05/mm10-reference"}
export MOUSE_GET_OUTPUT=${MOUSE_GET_OUTPUT:-"$PWD/runs"}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
args=(experiment=single_pilot machine=single data.loader=shared)

case "${1:-}" in
  --check) [[ $# == 1 ]] || exit 2 ;;
  --fit)
    : "${SLURM_JOB_ID:?Submit the pilot through Slurm on Insomnia}"
    if (( $# != 1 )) && [[ $# != 3 || ${2:-} != --resume || ! -f ${3:-} ]]; then
      echo "Use --fit or --fit --resume /path/to/last.ckpt" >&2
      exit 2
    fi ;;
  *) echo "Choose --check for CPU inspection or --fit for the Insomnia GPU pilot" >&2
     exit 2 ;;
esac

python - "$MOUSE_GET_STORE" <<'PY'
import json
from pathlib import Path
import sys

store = Path(sys.argv[1])
meta = json.loads((store / "provenance.json").read_text())
manifest = json.loads((store / "shared" / "manifest.json").read_text())
if meta["n_peaks"] != 1493934 or len(manifest["keys"]) != 265:
    raise SystemExit("Expected the integrated 265-profile, 1,493,934-peak atlas")
PY

if [[ $1 == --check ]]; then
  python -m mouse_get.experiment "${args[@]}"
  exec python -m mouse_get.experiment "${args[@]}" action=forward
fi

run="$MOUSE_GET_OUTPUT/mouse-get/mouse-265-standardized-pilot"
python scripts/pilot_loss.py "$run" --watch &
monitor=$!
finish_monitor() {
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  python scripts/pilot_loss.py "$run" --save || echo "Check pilot loss logs" >&2
}
trap finish_monitor EXIT
if [[ $# == 3 ]]; then
  args+=("resume=$3")
fi
srun --kill-on-bad-exit=1 python -m mouse_get.experiment "${args[@]}" action=fit
