"""Measure the standardized objective's scale and shared-prediction bound on chr10."""
import json

import torch
from torch.utils.data import DataLoader

from mouse_get.configuration import compose_experiment, options, reference_config
from mouse_get.historical import StandardizedRegionPretrain
from mouse_get.reference_data import get_dataset, resolve_inputs


def main():
    args = options(compose_experiment(["experiment=pilot", "machine=distributed"]))
    keys, _ = resolve_inputs(args)
    cfg = reference_config(args, keys)
    if not cfg.training.normalize_target or cfg.training.mask_sampling != "fixed_count":
        raise ValueError("This check requires the historical GET objective")
    ds = get_dataset(args, cfg, "val")
    count = int(cfg.dataset.mask_ratio * cfg.dataset.num_region_per_sample)
    elements = 0
    squares = mean_squares = 0.
    for batch in DataLoader(ds, batch_size=32):
        mask = batch["mask"].bool()
        if not (mask.sum(1) == count).all():
            raise ValueError("Unexpected number of masked regions")
        targets = StandardizedRegionPretrain.target_values(batch["region_motif"])
        y = targets[mask].reshape(len(mask), count, -1).double()
        if not torch.isfinite(y).all() or torch.count_nonzero(y[:, :, -1]):
            raise ValueError("Expected finite targets and zero standardized binary ATAC")
        squares += y.square().sum().item()
        mean_squares += count * y.mean(dim=1).square().sum().item()
        elements += y.numel()
    print(json.dumps(dict(chromosome=args.val_chrom, seed=args.seed, windows=len(ds),
                          masked_regions=len(ds) * count, features_scored=elements,
                          zero_mse=squares / elements,
                          shared_prediction_floor=(squares - mean_squares) / elements), indent=2))


if __name__ == "__main__":
    main()
