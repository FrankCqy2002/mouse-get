"""Audit the complete mm10 cache against Zarr, the joint BED and optional external checks."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import zarr

from mouse_get.io import MM10_CHROMS, read_tsv, write_tsv
from mouse_get.reference import UNION_BED, read_peaks, write_scores
from mouse_get.reference_run import get_dataset, inspect, reference_config


def check_pilot(store, ds):
    pilot = zarr.open_group(str(store / "regions.zarr"), mode="r")
    names = pilot["peak_names"][:].tolist()
    np.testing.assert_array_equal(ds.motif_names, pilot["motif_names"][:])
    # Use a unique integer key for each chromosome and start without building a string index.
    offsets = ds.coords[:, 0].astype(np.int64) << 32
    full = offsets + ds.coords[:, 1]
    sought = []
    for name in names:
        chrom, span = name.split(":")
        start, end = map(int, span.split("-"))
        if end - start != 501:
            raise ValueError(f"Unexpected pilot interval {name}")
        sought.append((MM10_CHROMS.index(chrom) << 32) + start)
    ix = np.searchsorted(full, sought)
    np.testing.assert_array_equal(full[ix], sought)
    np.testing.assert_array_equal(ds.motifs[ix], pilot["data"][:])
    keys = list(pilot["atpm"].array_keys())
    for key in keys:
        i = ds.position[key]
        subset = slice(ds.offsets[i], ds.offsets[i + 1])
        vector = np.zeros(len(full), dtype=np.float32)
        vector[ds.rows[subset]] = ds.atpm[subset]
        np.testing.assert_array_equal(vector[ix], pilot["atpm"][key][:])
    print(f"Matched {len(names):,} pilot motif rows and {len(keys)} accessibility vectors")


def check_arrays(ds, store, peaks, track):
    source = zarr.open_group(str(store / "regions.zarr"), mode="r")
    np.testing.assert_array_equal(source["motif_names"][:], ds.motif_names)
    np.testing.assert_array_equal(ds.coords[:, 1:], peaks[["start", "end"]].to_numpy())
    fragments = []
    for rank, chrom in enumerate(MM10_CHROMS):
        positions = np.flatnonzero(peaks.chrom.to_numpy() == chrom)
        np.testing.assert_array_equal(ds.coords[positions, 0], rank)
        mid = len(positions) // 2
        fragments.append(positions[mid:mid + 128])
    if track:
        subset = np.concatenate(fragments)
        expected = np.empty((len(subset), len(ds.motif_names)), dtype=np.float32)
        write_scores(track, peaks.iloc[subset].reset_index(drop=True), ds.motif_names, expected)
        np.testing.assert_array_equal(ds.motifs[subset], expected)
        print(f"Rescored {len(subset):,} regions on {len(fragments)} chromosomes with the serial scorer")
    for start in range(0, len(peaks), 32768):
        part = slice(start, start + 32768)
        np.testing.assert_array_equal(source["data"][part], ds.motifs[part])
    for key, i in ds.position.items():
        subset = slice(ds.offsets[i], ds.offsets[i+1])
        data = source["atpm"][key][:]
        ix = np.flatnonzero(data)
        np.testing.assert_array_equal(ds.rows[subset], ix)
        np.testing.assert_array_equal(ds.atpm[subset], data[ix])
        maxima = ds.motifs[ix].max(axis=0)
        np.testing.assert_array_equal(ds.scale[i], np.where(maxima == 0, 1, maxima))
    accessible = np.count_nonzero(np.bincount(ds.rows, minlength=len(peaks)))
    print(f"Checked {len(peaks):,} joint peaks and motif rows. {accessible:,} peaks pass in at least "
          f"one profile, with {len(ds.rows):,} positive ATAC entries in total.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Per-context window counts, TSV")
    parser.add_argument("--track", type=Path, help="Optional full indexed mm10 motif track")
    parser.add_argument("--pilot", type=Path, help="Optional subset export for input parity")
    args = parser.parse_args()
    profiles = read_tsv(args.store / "contexts.tsv").set_index("zarr_key", verify_integrity=True)
    report = profiles[["cohort", "label", "accessible_peaks"]].rename(columns={"accessible_peaks": "passing"})
    run = SimpleNamespace(stage="pretrain", store=args.store, loader="shared", seed=None, devices=1,
                          name="audit", output=args.output.parent, batch_size=8, workers=2, quantitative=False,
                          fp16=False, epochs=None, val_chrom="chr10", test_chrom="chr11")
    cfg = reference_config(run, sorted(report.index))
    for split in ("train", "val", "test"):
        ds = get_dataset(run, cfg, split)
        counts = inspect(ds, run.stage)
        report[split] = [counts[key] for key in report.index]
        print(f"{split} has {len(ds):,} windows from {len(counts)} contexts")
        if split == "train":
            if set(ds.position) != set(report.index):
                raise ValueError("Context keys disagree")
            check_arrays(ds, args.store, read_peaks(UNION_BED, "mm10"), args.track)
            if args.pilot:
                check_pilot(args.pilot, ds)
    write_tsv(report.reset_index(), args.output)


if __name__ == "__main__":
    main()
