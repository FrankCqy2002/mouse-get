"""Verify one rank per local GPU and NCCL communication before loading GET."""
from datetime import timedelta
import os
import socket

import torch
import torch.distributed as dist


def main():
    expected = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["LOCAL_RANK"])
    count = torch.cuda.device_count()
    print(f"{socket.gethostname()} local_rank={rank} requested={expected} visible={count} "
          f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}", flush=True)
    if expected != count or not 0 <= rank < count:
        raise RuntimeError("Expected all allocated GPUs to be visible on this node")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        value = torch.tensor([rank + 1], device="cuda")
        dist.all_reduce(value)
        if value.item() != expected * (expected + 1) // 2:
            raise RuntimeError("NCCL rank sum differs from the allocation")
        print(f"Rank {rank} NCCL ready on {torch.cuda.get_device_name(rank)}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
