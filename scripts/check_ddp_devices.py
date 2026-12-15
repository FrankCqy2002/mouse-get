"""Fail before importing the model if a Slurm task cannot see its local GPU."""
import os
import socket

import torch


def main():
    expected = int(os.environ["SLURM_NTASKS"])
    rank = int(os.environ["SLURM_LOCALID"])
    count = torch.cuda.device_count()
    print(f"{socket.gethostname()} local_rank={rank} requested={expected} visible={count} "
          f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}", flush=True)
    if expected != count or not 0 <= rank < count:
        raise RuntimeError("Expected one task per allocated GPU with all devices visible on this node")
    torch.cuda.set_device(rank)
    torch.ones(1, device="cuda").sum().item()
    print(f"Rank {rank} ready on {torch.cuda.get_device_name(rank)}", flush=True)


if __name__ == "__main__":
    main()
