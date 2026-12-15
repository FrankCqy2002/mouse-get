# Source from a single-node Slurm batch script with one task and several GPUs.
# Keep Slurm's device mask intact. Torchrun supplies LOCAL_RANK and WORLD_SIZE.
if [[ ${SLURM_NTASKS:-1} != 1 || ${SLURM_NNODES:-1} != 1 ]]; then
    echo "Use one Slurm task on one node. Torchrun launches the GPU ranks." >&2
    exit 2
fi
devices=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}
devices=${devices##*:}
if [[ ! $devices =~ ^[0-9]+$ || $devices -lt 2 ]]; then
    echo "Expected at least two allocated GPUs per node" >&2
    exit 2
fi
if [[ -x .venv/bin/python ]]; then
    export PATH="$PWD/.venv/bin:$PATH"
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Requested $devices GPUs on $(hostname), batch-visible devices ${CUDA_VISIBLE_DEVICES:-unspecified}"
launcher=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$devices")
"${launcher[@]}" scripts/check_ddp_devices.py
