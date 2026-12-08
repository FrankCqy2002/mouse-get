"""Export transcript-TSS, strand-specific expression labels for a reference mm10 store."""
import argparse
import json
import shutil
from bisect import bisect_left, bisect_right
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pandas as pd
import zarr

from .aging_labels import LABEL_FIELDS
from .io import open_text, read_tsv, staged_directory, write_json, write_tsv
from .prepare import CONTEXT_FIELDS, file_hash
from .rna import aging_targets, development_targets


def promoter_overlaps(keys, gff, flank):
    rows = pd.Series(keys).str.extract(r"^([^:]+):(\d+)-(\d+)$")
    chroms = {}
    for chrom, group in rows.groupby(0, sort=False):
        starts = group[1].to_numpy(dtype=np.int64)
        ends = group[2].to_numpy(dtype=np.int64)
        chroms[chrom] = (group.index.to_numpy(), starts, ends, np.maximum.accumulate(ends))
    genes = {}
    matches = []
    with open_text(gff) as annotation:
        correct_assembly = False
        for line in annotation:
            if line.startswith("#description:"):
                correct_assembly = "GRCm38" in line and "version M25 " in line
            if line.startswith("#") or not line.strip():
                continue
            if not correct_assembly:
                raise ValueError("Expected a GENCODE M25 GRCm38 GFF3 description header")
            chrom, _, kind, start, end, _, strand, _, attrs = line.rstrip().split("\t")
            if kind != "transcript" or chrom not in chroms:
                continue
            info = dict(s.split("=", 1) for s in attrs.split(";") if "=" in s)
            gene = info["gene_id"].split(".")[0]
            genes[gene] = info["gene_name"]
            tss = int(start) - 1 if strand == "+" else int(end) - 1
            left, right = max(0, tss - flank), tss + flank + 1
            index, starts, ends, envelope = chroms[chrom]
            for i in range(bisect_right(envelope, left), bisect_left(starts, right)):
                if ends[i] > left:
                    matches.append((index[i], gene, strand))
    table = pd.DataFrame(matches, columns=["peak", "gene_id", "strand"])
    if table.empty:
        raise ValueError("No transcript promoters overlap the requested peaks")
    genes = pd.DataFrame(genes.items(), columns=["gene_id", "symbol"])
    return genes, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "contexts", "gff", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--development-expression", type=Path)
    parser.add_argument("--development-mapping", type=Path)
    parser.add_argument("--aging-pairs", type=Path)
    parser.add_argument("--rna-min-cells", type=int, default=25)
    parser.add_argument("--rna-chunk-rows", type=int, default=2048)
    parser.add_argument("--reduction", choices=["mean", "sum"], default="mean")
    args = parser.parse_args()
    if bool(args.development_expression) != bool(args.development_mapping):
        parser.error("Supply both developmental RNA inputs")
    if min(args.rna_min_cells, args.rna_chunk_rows) <= 0:
        parser.error("RNA cell thresholds and chunk sizes must be positive")
    meta = json.loads((args.reference / "provenance.json").read_text())
    if meta["assembly"] != "mm10" or meta["contexts_sha256"] != file_hash(args.contexts):
        parser.error("Supply the same mm10 catalog used to write the reference store")
    source = zarr.open_group(str(args.reference / "regions.zarr"), mode="r")
    genes, overlaps = promoter_overlaps(source["peak_names"][:], args.gff, flank=300)
    manifest = read_tsv(args.contexts)
    descriptors = [c for c in LABEL_FIELDS if c in manifest]
    contexts = manifest[CONTEXT_FIELDS + descriptors].drop_duplicates().reset_index(drop=True)
    bundle = SimpleNamespace(contexts=contexts, genes=genes)
    expr = np.full((len(contexts), len(genes)), np.nan, dtype=np.float32)
    reports = {}
    if args.development_expression:
        development_targets(args, bundle, expr, reports)
    if args.aging_pairs:
        aging_targets(args, bundle, expr, reports)
    if not reports:
        parser.error("No matched RNA contexts")
    if args.reduction == "sum":
        overlaps = overlaps.drop_duplicates()  # Count each gene once per peak and strand.
    gi = pd.Index(genes.gene_id).get_indexer(overlaps.gene_id)
    peaks = overlaps.peak.to_numpy()
    strands = overlaps.strand.eq("-").to_numpy(dtype=np.int64)
    n = source["peak_names"].shape[0]
    with staged_directory(args.out) as stage:
        shutil.copytree(args.reference / "regions.zarr", stage / "regions.zarr")
        root = zarr.open_group(str(stage / "regions.zarr"), mode="a")
        matched = {contexts.context_id.iat[i]: i for i in reports}
        summary = []
        for key in list(root["atpm"].array_keys()):
            context = unquote(key)
            if context not in matched:
                del root["atpm"][key]
                continue
            i = matched[context]
            values = expr[i, gi].astype(np.float64) / np.log(10)
            observed = np.isfinite(values)
            unresolved = np.unique(peaks[~observed])
            atpm = root["atpm"][key][:]
            atpm[unresolved] = 0  # GET drops these rows before constructing supervised windows.
            root["atpm"][key][:] = atpm
            sums = np.zeros((n, 2), dtype=np.float64)
            counts = np.zeros((n, 2), dtype=np.int64)
            pair = (peaks[observed], strands[observed])
            np.add.at(sums, pair, values[observed])
            np.add.at(counts, pair, 1)
            if args.reduction == "mean":
                sums /= np.maximum(1, counts)
            eligible = (counts > 0) & (atpm[:, None] > 0)
            if not eligible.any():
                del root["atpm"][key]
                continue
            for col, group in enumerate(["expression_positive", "expression_negative"]):
                root.require_group(group).create_array(key, data=sums[:, col].astype(np.float32))
            root.require_group("tss").create_array(key, data=(counts > 0).astype(np.int8))
            summary.append((key, context, reports[i][0], len(unresolved), int(eligible.sum())))
        if not summary:
            raise ValueError("No accessible promoters with observed expression")
        index = overlaps.drop_duplicates().merge(genes, on="gene_id", validate="many_to_one")
        for name, values in [("index", index.peak.to_numpy(dtype=np.int64)),
                             ("name", index.symbol.to_numpy(dtype=str)),
                             ("strand", index.strand.to_numpy(dtype=str))]:
            root.create_array("gene_idx_info_" + name, data=values)
        write_tsv(index, stage / "peak_gene_strand.tsv")
        counts = pd.DataFrame(summary, columns=["zarr_key", "context_id", "rna_label",
                                                "peaks_with_missing_rna", "observed_accessible_strands"])
        counts = counts.merge(contexts[["context_id"] + descriptors], on="context_id", validate="one_to_one")
        reference_contexts = read_tsv(args.reference / "contexts.tsv")
        if "observed_nuclei" in reference_contexts:
            counts = counts.merge(reference_contexts[["context_id", "observed_nuclei"]], on="context_id",
                                  validate="one_to_one")
        write_tsv(counts, stage / "contexts.tsv")
        if meta.get("aging_parents_sha256"):
            shutil.copyfile(args.reference / "aging-parents.tsv", stage / "aging-parents.tsv")
        write_json(stage / "provenance.json", {**meta, "gff_sha256": file_hash(args.gff),
                   "strand_reduction": args.reduction, "promoter_flank_bp": 300,
                   "rna_min_cells": args.rna_min_cells,
                   "development_scale": "log10(1 + cell-weighted author mean)",
                   "aging_scale": "log10(1 + raw pseudobulk CPM)"})


if __name__ == "__main__":
    main()
