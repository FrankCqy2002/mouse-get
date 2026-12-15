"""Reproduce the original scaled-target pilot's nearest-neighbor diagnostic."""
import argparse
from pathlib import Path

import numpy as np

from .io import ATLAS_PEAK_WIDTH, MM10_CHROMS, write_json


def neighbor_moments(starts, features, mask):
    """Inner products for a zero-mean, nearest-visible-peak correction in each window."""
    count = mask.sum(axis=1)
    if np.any((count == 0) | (count == mask.shape[1])):
        raise ValueError("Each window needs visible and hidden peaks")
    if np.any(np.diff(starts, axis=1) <= 0):
        raise ValueError("Peak starts must be sorted within windows")
    index = np.arange(mask.shape[1])
    left = np.maximum.accumulate(np.where(mask, -1, index), axis=1)
    right = np.minimum.accumulate(np.where(mask, len(index), index)[:, ::-1], axis=1)[:, ::-1]
    i, j = np.nonzero(mask)
    lo, hi = left[i, j], right[i, j]
    # All intervals have the same width. Distances between starts equal center distances.
    dl = starts[i, j] - starts[i, lo]
    dr = starts[i, hi.clip(max=len(index) - 1)] - starts[i, j]
    nearest = np.where((lo < 0) | ((hi < len(index)) & (dr < dl)), hi, lo)
    z = features[i, nearest].astype(np.float64)
    begin = count.cumsum() - count
    z -= (np.add.reduceat(z, begin, axis=0) / count[:, None])[i]
    # z sums to zero over hidden positions per window, making it orthogonal to any
    # prediction shared across those rows. Hidden values enter only the cross-product.
    return np.einsum("ij,ij->j", z, z), np.einsum("ij,ij->j", z, features[i, j])


def audit(ds, expected):
    seen = np.zeros(len(ds.coords), dtype=bool)
    profiles = set()
    squares, cross = np.zeros((2, ds.motifs.shape[1]))
    masked = nonzero = 0
    for start in range(0, len(ds), 64):
        rows, samples = [], []
        for offset, (key, lo, hi) in enumerate(ds.sample_indices[start:start + 64]):
            profiles.add(key)
            base = ds.offsets[ds.position[key]]
            rows.append(ds.rows[base + lo:base + hi])
            samples.append(ds[start + offset])
        ids = np.stack(rows)
        seen[ids] = True
        coords = ds.coords[ids]
        if (np.any(coords[:, :, 0] != coords[:, :1, 0])
                or np.any(coords[:, :, 2] - coords[:, :, 1] != ATLAS_PEAK_WIDTH)):
            raise ValueError("Mixed chromosomes or inconsistent peak lengths")
        x = np.stack([s["region_motif"] for s in samples])
        if not np.isfinite(x).all() or not np.all(x[:, :, -1] == 1):
            raise ValueError("Expected finite, binary-ATAC pilot inputs")
        mask = np.stack([s["mask"] for s in samples]).astype(bool)
        nonzero += np.count_nonzero(x[:, :, :-1])
        masked += int(mask.sum())
        zz, zy = neighbor_moments(coords[:, :, 1], x[:, :, :-1], mask)
        squares += zz
        cross += zy
    chromosomes = [MM10_CHROMS[i] for i in np.unique(ds.coords[seen, 0])]
    if set(chromosomes) != expected:
        raise ValueError("Chromosome assignment differs from the pilot")
    positions = len(ds) * ds.num_region_per_sample
    stats = dict(windows=len(ds), profiles=len(profiles), unique_peaks=int(seen.sum()),
                 chromosomes=chromosomes, masked=masked,
                 nonzero_motif_fraction=nonzero / (positions * len(squares)))
    return stats, seen, squares, cross


def main():
    from .configuration import compose_experiment, options, reference_config
    from .reference_data import get_dataset, resolve_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    args = options(compose_experiment(["experiment=pilot", "machine=distributed",
                                       "experiment.normalize_target=false", "experiment.mask_sampling=bernoulli",
                                       f"data.store={cli.store}"]))
    # Request exactly the fixed training masks used in frozen checkpoint scoring.
    args.score_splits = True
    keys, _ = resolve_inputs(args)
    cfg = reference_config(args, keys)
    out = {}
    assigned = dict(train=set(MM10_CHROMS) - {args.val_chrom, args.test_chrom}, val={args.val_chrom})
    for split, expected in assigned.items():
        stats, seen, zz, zy = audit(get_dataset(args, cfg, split), expected)
        if split == "train":
            train_peaks = seen
            slope = np.divide(zy, zz, out=np.zeros_like(zy), where=zz > 0)
        else:
            out["overlap"] = int(np.count_nonzero(train_peaks & seen))
            if out["overlap"]:
                raise ValueError("Training and validation share peaks")
        # Positive numbers are reductions in MSE. The constant ATAC feature receives no correction.
        gain = (2 * slope * zy - slope ** 2 * zz) / stats["masked"]
        stats.update(mse_reduction=float(gain.sum() / (len(gain) + 1)),
                     motif_mse_reduction=float(gain.mean()), motifs_improved=int((gain > 0).sum()))
        out[split] = stats
        print(split, stats, flush=True)
    write_json(cli.output, out)


if __name__ == "__main__":
    main()
