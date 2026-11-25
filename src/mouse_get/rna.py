"""Generate expression targets for explicit ATAC context and RNA matches."""
import uuid

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .io import Bundle, read_tsv, staged_directory, write_json, write_tsv


def unique_join(source, target):
    src = pd.Index(source)
    dst = pd.Index(target)
    good = ~src.duplicated(keep=False)
    locations = pd.Series(np.flatnonzero(good), index=src[good])
    aligned = locations.reindex(dst)
    valid = aligned.notna().to_numpy() & ~dst.duplicated(keep=False)
    return valid, aligned[valid].to_numpy(dtype=np.int64)


def development_targets(args, bundle, expression, report):
    mapping = read_tsv(args.development_mapping)
    mapping = mapping[
        mapping.mapping_status.eq("matched") & mapping.Comments.str.strip().eq("one-to-one match")
    ]
    valid_mapping = mapping[
        ~mapping.ATAC_seq_L3.duplicated(keep=False) & ~mapping.rna_summary_key.duplicated(keep=False)
    ].set_index("ATAC_seq_L3").rna_summary_key
    with h5py.File(args.development_expression) as data:
        rna_types = pd.Index(data["cell_types"].asstr()[:])
        valid, src = unique_join(data["genes"].asstr()[:], bundle.genes.symbol)
        for i, ctx in bundle.contexts[bundle.contexts.cohort.eq("development")].iterrows():
            label = valid_mapping.get(ctx.label)
            if ctx.level != "L3" or label not in rna_types:
                continue
            rna_index = rna_types.get_loc(label)
            cells = data["cell_count_approx"][rna_index]
            keep = cells > 0
            if cells[keep].sum() < args.rna_min_cells:
                continue
            values = data["expression"][rna_index, keep, :][:, src]
            expression[i, valid] = np.log1p(np.average(values, axis=0, weights=cells[keep]))
            report[i] = (label, float(cells[keep].sum()), "log1p(author mean normalized expression)")


def label_codes(group, label):
    categories = group["categories"].asstr()[:]
    matches = np.flatnonzero(categories == label)
    if matches.size != 1:
        raise ValueError(f"{group.name} has no unique category {label!r}")
    return group["codes"][:] == matches[0]


def aging_targets(args, bundle, expression, report):
    pairs = read_tsv(args.aging_pairs)
    if pairs.context_id.duplicated().any():
        raise ValueError("Aging RNA pairs must have one row per context_id")
    context_rows = {value: i for i, value in enumerate(bundle.contexts.context_id)}
    if not set(pairs.context_id) <= set(context_rows):
        raise ValueError("Aging pairs reference context IDs absent from the ATAC bundle")
    for relative, group in pairs.groupby("h5ad", sort=False):
        path = args.aging_pairs.parent / relative
        with h5py.File(path) as data:
            ids = [value.split(".")[0] for value in data["var/gene_id"].asstr()[:]]
            valid, src = unique_join(ids, bundle.genes.gene_id)
            raw = data["layers/raw_counts"]
            encoding = raw.attrs["encoding-type"]
            if encoding != "csr_matrix":
                raise ValueError(f"{path} needs CSR layers/raw_counts, found {encoding}")
            n_cells, n_genes = raw.attrs["shape"]
            if n_genes != len(ids):
                raise ValueError(f"RNA feature IDs disagree with raw counts in {path}")
            targets = np.full(n_cells, -1, dtype=np.int32)
            totals = np.zeros((len(group), n_genes), dtype=np.float64)
            members = []
            for j, pair in enumerate(group.itertuples(index=False)):
                i = context_rows[pair.context_id]
                ctx = bundle.contexts.iloc[i]
                if ctx.cohort != "aging" or ctx.level != "main":
                    raise ValueError(f"Aging RNA requires tissue and main-type ATAC pooling: {ctx.context_id}")
                tissue = getattr(ctx, "geo_tissue", "") or ctx.tissue
                selected = label_codes(data["obs/Organ_name"], tissue) & label_codes(
                    data["obs/Main_cell_type"], pair.rna_main_type
                )
                cells = int(selected.sum())
                if cells < args.rna_min_cells or (targets[selected] >= 0).any():
                    raise ValueError(f"Too few or overlapping RNA cells for {ctx.context_id}: {cells}")
                targets[selected] = j
                members.append((i, pair.rna_main_type, cells))
            for first in range(0, n_cells, args.rna_chunk_rows):
                last = min(first + args.rna_chunk_rows, n_cells)
                selected = targets[first:last]
                active = np.unique(selected[selected >= 0])
                if active.size == 0:
                    continue
                pointers = raw["indptr"][first:last + 1]
                begin, end = int(pointers[0]), int(pointers[-1])
                chunk = csr_matrix(
                    (raw["data"][begin:end], raw["indices"][begin:end], pointers - begin),
                    shape=(last - first, n_genes),
                )
                for j in active:
                    totals[j] += np.asarray(chunk[selected == j].sum(axis=0, dtype=np.float64)).ravel()
            for j, (i, label, cells) in enumerate(members):
                if totals[j].sum() <= 0:
                    raise ValueError(f"Empty raw RNA library for {label} in {path}")
                expression[i, valid] = np.log1p(totals[j, src] * (1e6 / totals[j].sum()))
                report[i] = (label, cells, "log1p(raw RNA counts per million)")


def prepare_rna(args):
    if bool(args.development_expression) != bool(args.development_mapping):
        raise ValueError("Provide both the developmental expression H5 and the mapping TSV")
    if not (args.development_expression or args.aging_pairs):
        raise ValueError("Provide a developmental RNA source or an aging RNA pairs TSV")
    bundle = Bundle(args.bundle)
    expression = np.full((len(bundle.contexts), len(bundle.genes)), np.nan, dtype=np.float32)
    report = {}
    if args.development_expression:
        development_targets(args, bundle, expression, report)
    if args.aging_pairs:
        aging_targets(args, bundle, expression, report)
    if np.isinf(expression).any() or np.any(expression[np.isfinite(expression)] < 0):
        raise ValueError("Expression targets must be finite and nonnegative where observed")
    pairs = bundle.contexts[["context_id", "cohort", "label"]].copy()
    pairs["rna_label"] = [report.get(i, ("", 0, ""))[0] for i in pairs.index]
    pairs["rna_cells"] = [report.get(i, ("", 0, ""))[1] for i in pairs.index]
    pairs["target_scale"] = [report.get(i, ("", 0, ""))[2] for i in pairs.index]
    pairs["valid_genes"] = np.isfinite(expression).sum(axis=1)
    if not pairs["valid_genes"].any():
        raise ValueError("No expression targets aligned to the prepared contexts and genes")
    with staged_directory(args.output) as stage:
        np.save(stage / "expression.npy", expression, allow_pickle=False)
        write_tsv(pairs, stage / "pairs.tsv")
        write_json(stage / "rna.json", {
            "bundle_id": bundle.meta["bundle_id"], "rna_id": str(uuid.uuid4()),
            "rna_min_cells": args.rna_min_cells,
            "development_expression": args.development_expression.name if args.development_expression else None,
            "development_mapping": args.development_mapping.name if args.development_mapping else None,
            "aging_pairs": args.aging_pairs.name if args.aging_pairs else None,
        })
    paired = pairs[pairs.valid_genes > 0]
    print(paired.groupby("cohort").context_id.nunique().to_string())
