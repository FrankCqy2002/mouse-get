"""Build a common mm10 BED for both atlases and audit the widths and source intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mouse_get.io import MM10_CHROMS, staged_directory, write_json
from mouse_get.prepare import file_hash

BED = ["chrom", "start", "end"]


def read_native(path, source, sizes):
    peaks = pd.read_csv(path, sep="\t", usecols=[0, 1, 2], header=None, names=BED,
                        dtype={"chrom": "category", "start": np.int64, "end": np.int64})
    keep = peaks.chrom.isin(MM10_CHROMS)
    dropped = int((~keep).sum())
    peaks = peaks.loc[keep].copy()
    if peaks.empty or peaks.duplicated().any():
        raise ValueError(f"Expected unique native peaks on primary chromosomes in {path}")
    chrom = pd.Categorical(peaks.chrom, categories=MM10_CHROMS, ordered=True)
    if ((peaks.start < 0) | (peaks.end <= peaks.start) |
        (peaks.end.to_numpy() > sizes.loc[list(MM10_CHROMS)].to_numpy()[chrom.codes])).any():
        raise ValueError(f"Peak exceeds mm10 bounds in {path}")
    peaks["chrom"] = chrom
    peaks["source"] = pd.Categorical([source] * len(peaks), categories=["development", "aging"])
    return peaks, dropped


def width_stats(table):
    width = table.end - table.start
    q = width.quantile([.25, .5, .75, .95, .99])
    return {"regions": len(table), "min": int(width.min()), "p25": float(q[.25]),
            "median": float(q[.5]), "p75": float(q[.75]), "p95": float(q[.95]),
            "p99": float(q[.99]), "max": int(width.max()), "over_5000_bp": int((width > 5000).sum())}


def union_peaks(members, sizes):
    members = members.rename(columns={"start": "native_start", "end": "native_end"}).copy()
    # BED is half-open. A peak ending on a tile boundary does not touch the next tile.
    first = members.native_start.to_numpy() // 500
    last = (members.native_end.to_numpy() - 1) // 500
    native_bases = members.native_end.to_numpy() - members.native_start.to_numpy()
    ntiles = last - first + 1
    owners = np.repeat(np.arange(len(members)), ntiles)
    offsets = np.arange(len(owners)) - np.repeat(np.cumsum(ntiles) - ntiles, ntiles)
    members = members.iloc[owners].reset_index(drop=True)
    members["start"] = (first[owners] + offsets) * 500
    members["end"] = members.start + 500
    limit = sizes.loc[list(MM10_CHROMS)].to_numpy()[members.chrom.cat.codes]
    if (members.end > limit).any():
        raise ValueError("A called base lies in a chromosome-end remainder shorter than a 500-bp tile")
    members = members.sort_values(BED + ["source", "native_start", "native_end"], ignore_index=True)
    members["union_row"] = (~members.duplicated(BED)).cumsum() - 1
    union = members.drop_duplicates(BED).set_index("union_row")[BED]
    support = members.groupby(["union_row", "source"], observed=True).size().unstack(fill_value=0)
    support.columns = support.columns.astype(str)
    overlap_bp = np.minimum(members.native_end, members.end) - np.maximum(members.native_start, members.start)
    if (overlap_bp <= 0).any() or int(overlap_bp.sum()) != int(native_bases.sum()):
        raise ValueError("Tile membership does not cover the native calls")
    return union, support, members


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["development", "aging", "chrom-sizes", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    sizes = pd.read_csv(a.chrom_sizes, sep="\t", names=["chrom", "size"]).set_index("chrom")["size"]
    tables, sources = [], {}
    for name, path in [("development", a.development), ("aging", a.aging)]:
        table, omitted = read_native(path, name, sizes)
        tables.append(table)
        sources[name] = {"file": path.name, "sha256": file_hash(path), "excluded_nonprimary": omitted,
                         "width_bp": width_stats(table)}
    union, support, members = union_peaks(pd.concat(tables, ignore_index=True), sizes)
    both = support.development.gt(0) & support.aging.gt(0)
    category = np.select([both, support.development.gt(0)], ["both", "development_only"], default="aging_only")
    with staged_directory(a.out) as out:
        bed = out / "joint-peaks.bed"
        union.to_csv(bed, sep="\t", index=False, header=False)
        members.to_csv(out / "native-members.tsv.gz", index=False, sep="\t", compression="gzip")
        union.join(support).assign(origin=category).to_csv(out / "regions.tsv.gz", sep="\t")
        report = {"assembly": "mm10", "coordinate_system": "zero-based half-open",
                  "method": "Non-overlapping mm10 grid tiles [500*k, 500*(k+1)) with at least one called base in either atlas",
                  "joint_bed_sha256": file_hash(bed), "sources": sources, "union_width_bp": width_stats(union),
                  "origin_counts": pd.Series(category).value_counts().to_dict(),
                  "tile_bases": int(len(union) * 500)}
        write_json(out / "summary.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    main()
