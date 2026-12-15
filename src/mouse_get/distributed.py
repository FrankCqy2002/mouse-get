"""Verify distributed training and score a frozen GET model without sampler padding."""
import hashlib
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .io import write_json


def verify_training(module, cfg, train_windows):
    """Require synchronized parameters and the planned optimizer count on every rank."""
    from .reference_data import microbatches_per_rank

    world = dist.get_world_size()
    batches = microbatches_per_rank(train_windows, cfg)
    accumulate = cfg.training.accumulate_grad_batches
    expected = cfg.training.epochs * ((batches + accumulate - 1) // accumulate)
    digest = hashlib.sha256()
    for p in module.model.parameters():
        digest.update(p.detach().cpu().contiguous().numpy().data)
    local = dict(rank=dist.get_rank(), device=torch.cuda.current_device(),
                 gpu=torch.cuda.get_device_name(), steps=module.global_step,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), sha256=digest.hexdigest())
    ranks = [None] * world
    dist.all_gather_object(ranks, local)
    if world != cfg.machine.num_devices or len({r["device"] for r in ranks}) != world:
        raise RuntimeError("Expected one process per visible GPU on a single node")
    if len({r["sha256"] for r in ranks}) != 1 or any(r["steps"] != expected for r in ranks):
        raise RuntimeError("Rank parameter checksums or optimizer step counts differ from the plan")
    if module.trainer.is_global_zero:
        dest = Path(cfg.machine.output_dir) / cfg.run.project_name / cfg.run.run_name
        write_json(dest / "distributed.json", dict(backend=dist.get_backend(), world_size=world,
                   steps=expected, train_windows=train_windows, batches_per_rank=batches,
                   windows_per_epoch=batches * world * cfg.machine.batch_size, ranks=ranks))
        print(f"Verified {expected} updates and identical final parameters across {world} ranks", flush=True)


def shard(size, rank, world):
    return range(rank, size, world)


def score_dataset(model, ds, device, batch_size, workers, rank, world, mean=None):
    """Sum errors over masked elements and count each real window exactly once."""
    # Each rank can have a different number of batches. No collectives until all local work is done.
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, sampler=shard(len(ds), rank, world),
                                         num_workers=workers, drop_last=False)
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    feature_sums = torch.zeros(283, device=device, dtype=torch.float64)
    masked_sums = torch.zeros_like(feature_sums)
    with torch.no_grad():
        for batch in loader:
            n = len(batch["mask"])
            # GET squeezes away the batch dimension for a singleton. Discard all
            # predictions from the duplicate before computing any statistic.
            inputs = {k: batch[k].to(device) for k in ("region_motif", "mask")}
            if n == 1:
                inputs = {k: x.repeat_interleave(2, dim=0) for k, x in inputs.items()}
            result = model(**model.get_input(inputs))
            pred, obs = model.before_loss(result, inputs)
            rows = len(obs["masked"]) // (2 if n == 1 else 1)
            x, y = pred["masked"][:rows], obs["masked"][:rows]
            values = inputs["region_motif"][:n]
            totals[0] += n
            totals[1] += rows
            totals[2] += (x - y).square().sum(dtype=torch.float64)
            totals[3] += y.square().sum(dtype=torch.float64)
            totals[4] += n * values.size(1)
            masked_sums += y.sum(dim=0, dtype=torch.float64)
            if mean is None:
                # Fit the constant predictor in the same units as the reconstruction targets.
                if hasattr(model, "target_values"):
                    values = model.target_values(values)
                feature_sums += values.sum(dim=(0, 1), dtype=torch.float64)
    if world > 1:
        for tensor in (totals, masked_sums, feature_sums):
            dist.all_reduce(tensor)
    n, rows, error, squares, positions = totals.tolist()
    if n != len(ds) or not rows or not torch.isfinite(totals).all():
        raise ValueError("Incomplete or non-finite split score")
    if mean is None:
        mean = feature_sums / positions
    baseline = squares - 2 * mean.dot(masked_sums) + rows * mean.dot(mean)
    count = int(rows) * mean.numel()
    return dict(windows=int(n), masked_regions=int(rows), mse=error / count,
                mean_predictor_mse=baseline.item() / count), mean


def score_splits(model, args, cfg, checkpoint):
    """Separate single-node srun or torchrun phase, after validation selection."""
    from .reference_data import get_dataset

    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    if world != cfg.machine.num_devices or local != rank:
        raise ValueError("Launch exactly one task per configured GPU on one host")
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(16000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 30000))
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", rank=rank, world_size=world)
    try:
        model.to(device).eval()
        metrics, mean = {}, None
        for split in ("train", "val", "test"):
            ds = get_dataset(args, cfg, split)
            metrics[split], mean = score_dataset(model, ds, device, cfg.machine.batch_size,
                                                  cfg.machine.num_workers, rank, world, mean)
            metrics[split]["profiles"] = len({key for key, _, _ in ds.sample_indices})
            if rank == 0:
                print(split, metrics[split], flush=True)
            del ds
        if rank == 0:
            dest = args.output / cfg.run.project_name / args.name
            dest.mkdir(parents=True, exist_ok=True)
            write_json(dest / "split-scores.json", dict(checkpoint=checkpoint, source=str(args.evaluate_checkpoint),
                       world_size=world, seed=args.seed, splits=metrics))
    finally:
        if world > 1:
            dist.destroy_process_group()
