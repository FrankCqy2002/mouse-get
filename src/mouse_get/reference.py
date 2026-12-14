"""Export native peaks and Vierstra archetype score sums for GET's RegionMotifDataset."""
import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from .io import ATLAS_PEAK_WIDTH, MM10_CHROMS, read_tsv, staged_directory, write_json, write_tsv
from .aging_labels import LABEL_FIELDS, export_roster
from .prepare import COORDS, file_hash

ORDER_SHA256 = "1bdeb91ec6b12aabcc3258eb237bb01f23175a02d64957c9927fad7f594225b9"


UNION_BED = Path(__file__).with_name("resources") / "mm10-development-aging.bed.gz"
UNION_SUMMARY = UNION_BED.with_name("mm10-development-aging.json")
ATAC_CUTOFF = 0.05
ATLAS_ACCESSIBILITY = {
    "score": "log10(1 + 100000 * pooled_insertions / total_union_insertions)",
    "cutoff": ATAC_CUTOFF,
    "operator": ">",
    "scaling": "divide by full-union maximum after filtering",
}


def validate_union_subset(peaks, union):
    if not (peaks.end - peaks.start).eq(ATLAS_PEAK_WIDTH).all():
        raise ValueError(f"Mouse atlas exports require {ATLAS_PEAK_WIDTH}-bp windows on the joint atlas coordinates")
    indices = np.empty(len(peaks), dtype=np.int64)
    for chrom, group in peaks.groupby("chrom", sort=False):
        starts = union.loc[union.chrom.eq(chrom), "start"]
        positions = pd.Index(starts).get_indexer(group.start)
        if (positions < 0).any():
            raise ValueError(f"Peaks outside the development–aging union on {chrom}")
        indices[group.index] = starts.index.to_numpy()[positions]
    return indices


def atlas_accessibility(counts):
    """Filter pooled counts on the complete atlas before max scaling or panel selection."""
    total = counts.sum(dtype=np.int64)
    if total <= 0 or np.any(counts < 0):
        raise ValueError("Expected nonnegative counts and a positive full-atlas insertion total")
    scores = np.log10(1 + 1e5 * counts / total)
    scores[scores <= ATAC_CUTOFF] = 0
    if not scores.any():
        raise ValueError(f"No atlas peaks exceed the accessibility cutoff of {ATAC_CUTOFF}")
    return (scores / scores.max()).astype(np.float32)


def block_totals(values, starts, ends):
    """Sum half-open intervals relative to the start of a BPCells query."""
    if (ends[:-1] > starts[1:]).any():
        # Custom BEDs may overlap. Count each interval independently.
        prefix = np.empty(len(values) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(values, dtype=np.int64, out=prefix[1:])
        return prefix[ends] - prefix[starts]
    # Alternate peak and gap sums. The last peak ends at the query boundary.
    edges = np.column_stack([starts, ends]).ravel()
    return np.add.reduceat(values, edges[:-1], dtype=np.int64)[::2]


def read_peaks(path, assembly):
    chroms = MM10_CHROMS if assembly == "mm10" else [f"chr{i}" for i in range(1, 23)] + ["chrX"]
    peaks = pd.read_csv(path, sep="\t", usecols=[0, 1, 2], header=None, names=COORDS, comment="#",
                        dtype={"chrom": str, "start": np.int64, "end": np.int64})
    if peaks.empty or not peaks.chrom.isin(chroms).all() or peaks.duplicated().any():
        raise ValueError("Supply unique BED3+ peaks on autosomes and chrX")
    if (peaks.start < 0).any() or (peaks.end <= peaks.start).any():
        raise ValueError("BED intervals must be 0-based, half-open and nonempty")
    rank = {c: i for i, c in enumerate(chroms)}
    return (peaks.assign(rank=peaks.chrom.map(rank)).sort_values(["rank", "start", "end"])
            .drop(columns="rank").reset_index(drop=True))


def write_scores(track, peaks, names, data):
    import pysam

    column = {name: i for i, name in enumerate(names)}
    with pysam.TabixFile(str(track)) as db:
        for chrom, part in peaks.groupby("chrom", sort=False):
            if chrom not in db.contigs:
                raise ValueError(f"Indexed track is missing {chrom}")
            starts, ends = part.start.to_numpy(), part.end.to_numpy()
            first = 0
            while first < len(part):
                # Separate distant queries and bound the size of each accumulation buffer.
                last = min(first + 1024, bisect_right(starts, starts[first] + 1_000_000))
                left, right = starts[first:last], ends[first:last]
                furthest = np.maximum.accumulate(right)
                scores = np.zeros((len(left), len(names)), dtype=np.float64)
                for line in db.fetch(chrom, int(left[0]), int(furthest[-1])):
                    fields = line.split("\t")
                    if len(fields) != 8 or fields[3] not in column:
                        raise ValueError(f"Expected a v1.0 archetype BED8 record, found {fields[:4]}")
                    start, end, value = int(fields[1]), int(fields[2]), float(fields[4])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite archetype score at {chrom}:{start}")
                    lo, hi = bisect_right(furthest, start), bisect_left(left, end)
                    for i in range(lo, hi):
                        if right[i] > start:
                            scores[i, column[fields[3]]] += value
                offset = int(part.index[0])
                data[offset + first:offset + last] = scores.astype(np.float32)
                first = last


def insertion_counts(path, peaks):
    """Count ordered mm10 peaks in bounded genomic blocks."""
    from bpcells.experimental.fragments import PrecalculatedInsertionMatrix

    path = Path(path)
    if json.loads((path / "attrs.json").read_text()).get("assembly") != "mm10":
        raise ValueError(f"Expected an mm10 store at {path}")
    matrix = PrecalculatedInsertionMatrix(str(path))
    if matrix.shape[0] != 1:
        raise ValueError(f"Expected a single pseudobulk at {path}")
    offsets = json.loads((path / "chrom_offsets.json").read_text())
    order = sorted(offsets, key=offsets.get)
    bounds = [offsets[c] for c in order] + [int(matrix.shape[1])]
    sizes = dict(zip(order, np.diff(bounds)))
    result = np.zeros(len(peaks), dtype=np.int64)
    for chrom, part in peaks.groupby("chrom", sort=False):
        if chrom not in sizes or part.end.max() > sizes[chrom]:
            raise ValueError(f"Peak exceeds bounds in {path} for {chrom}")
        starts, ends = part.start.to_numpy(), part.end.to_numpy()
        boundaries = starts.searchsorted(np.arange(starts[0], ends[-1], 20_000_000))
        for lo, hi in zip(boundaries, np.r_[boundaries[1:], len(part)]):
            if lo == hi:
                continue
            origin = starts[lo]
            query = pd.DataFrame({"chrom": [chrom], "start": [origin], "end": [ends[lo:hi].max()]})
            values = matrix.get_counts(query)[0, 0]
            result[part.index[lo:hi]] = block_totals(values, starts[lo:hi] - origin, ends[lo:hi] - origin)
    return result


def main():
    import zarr

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", choices=["mm10", "hg38"], required=True)
    parser.add_argument("--peaks", type=Path, help="Defaults to the full mm10 development–aging union")
    for key in ["track", "cluster-order", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--contexts", type=Path, help="Optional mouse-get catalog TSV for mm10 ATAC")
    parser.add_argument("--aging-parents", type=Path, help="Same 386-parent roster used for the production catalog")
    args = parser.parse_args()
    if hashlib.sha256(args.cluster_order.read_bytes()).hexdigest() != ORDER_SHA256:
        parser.error("Use tutorials/human_motif_cluster_id from upstream revision fb05735")
    if args.contexts and args.assembly != "mm10":
        parser.error("The BPCells adapter reads mm10 stores")
    names = args.cluster_order.read_text().splitlines()
    if args.peaks is None and args.assembly != "mm10":
        parser.error("Specify --peaks for hg38")
    peak_path = args.peaks or UNION_BED
    peaks = read_peaks(peak_path, args.assembly)
    manifest = read_tsv(args.contexts) if args.contexts else None
    roster_info = export_roster(manifest, args.aging_parents)
    atlas_contexts = manifest is not None and bool({"development", "aging"} & set(manifest.cohort))
    canonical = peak_path.resolve() == UNION_BED.resolve()
    universe, selected = peaks, slice(None)
    if atlas_contexts and not canonical:
        universe = read_peaks(UNION_BED, "mm10")
        selected = validate_union_subset(peaks, universe)
    union_hash = json.loads(UNION_SUMMARY.read_text())["joint_bed_sha256"] if atlas_contexts or canonical else None
    with staged_directory(args.out) as stage:
        root = zarr.open_group(str(stage / "regions.zarr"), mode="w", zarr_format=2)
        matrix = root.create_array("data", shape=(len(peaks), len(names)), dtype="float32",
                                   chunks=(min(1024, len(peaks)), len(names)))
        keys = peaks.chrom + ":" + peaks.start.astype(str) + "-" + peaks.end.astype(str)
        root.create_array("peak_names", data=np.asarray(keys, dtype=str))
        root.create_array("motif_names", data=np.asarray(names, dtype=str))
        write_scores(args.track, peaks, names, matrix)
        if manifest is not None:
            if manifest.empty or manifest.store.duplicated().any() or manifest.context_id.eq("").any():
                raise ValueError("Provide distinct BPCells store paths and valid context IDs")
            atac = root.create_group("atpm")
            rows = []
            for context, stores in manifest.groupby("context_id").store:
                counts = np.zeros(len(universe), dtype=np.int64)
                for path in stores:
                    counts += insertion_counts(path, universe)
                if atlas_contexts:
                    values = atlas_accessibility(counts)[selected]
                else:
                    if not counts.any():
                        raise ValueError(f"No insertions for {context} on these peaks")
                    scores = np.log10(1 + 1e5 * counts / counts.sum())
                    values = (scores / scores.max()).astype(np.float32)
                if not values.any():
                    raise ValueError(f"No peaks pass the {ATAC_CUTOFF} cutoff for {context} on this panel")
                name = quote(context, safe="")
                atac.create_array(name, data=values)
                rows.append((name, context, len(stores), int(counts[selected].sum()),
                             int(np.count_nonzero(values)), int(counts.sum())))
            summary = pd.DataFrame(rows, columns=["zarr_key", "context_id", "stores", "peak_insertions",
                                                  "accessible_peaks", "total_union_insertions"])
            fields = ["context_id"] + [c for c in ["cohort", "tissue", "label", "level"] + LABEL_FIELDS
                                       if c in manifest]
            summary = summary.merge(manifest[fields].drop_duplicates(), on="context_id", validate="one_to_one")
            if "observed_cells" in manifest:
                summary["observed_nuclei"] = summary.context_id.map(manifest.groupby("context_id").observed_cells.sum())
            write_tsv(summary, stage / "contexts.tsv")
            if args.aging_parents:
                write_tsv(read_tsv(args.aging_parents).sort_values("paper_id"), stage / "aging-parents.tsv")
        write_json(stage / "provenance.json", {
            **roster_info, "assembly": args.assembly, "n_peaks": len(peaks), "n_archetypes": len(names),
            "cluster_order_sha256": ORDER_SHA256, "peaks_sha256": file_hash(peak_path),
            "atlas_union_sha256": union_hash,
            "track_file": args.track.name, "track_sha256": file_hash(args.track),
            "contexts_sha256": file_hash(args.contexts) if args.contexts else None,
            "accessibility": ATLAS_ACCESSIBILITY if atlas_contexts else (
                "pooled BPCells insertions, PBMC transform over input peak set" if manifest is not None else None),
        })


if __name__ == "__main__":
    main()
