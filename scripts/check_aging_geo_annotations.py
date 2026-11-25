"""Compare the aging atlas peak-count and gene-activity annotations by cell barcode."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import pandas as pd

from prepare_metadata import decode
from remote_h5 import RemoteH5


FIELDS = ["Main_cell_type", "Subcluster_id", "Subcluster_name", "Tissue"]


def compare(receipt_path):
    tissue = receipt_path.name.removesuffix(".obs.source.json")
    receipt = json.loads(receipt_path.read_text())
    parquet = receipt_path.with_name(tissue + ".obs.parquet")
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Gene-activity annotation checksum mismatch for {tissue}")
    gene = pd.read_parquet(parquet, columns=["barcode"] + FIELDS).set_index("barcode")
    if not receipt["url"].endswith("_gene_count.h5ad"):
        raise ValueError(f"Unexpected GEO source for {tissue}")
    url = receipt["url"].removesuffix("_gene_count.h5ad") + "_peak_count.h5ad"
    with RemoteH5(url, budget=125 * 1024**2, block_size=262144) as remote, h5py.File(remote, "r") as h5:
        obs = h5["obs"]
        peak_index = pd.Index(decode(obs[obs.attrs["_index"]]))
        if not (peak_index.is_unique and gene.index.is_unique):
            raise ValueError(f"Duplicate cell barcode in {tissue}")
        shared = gene.index.intersection(peak_index)
        counts = dict(tissue=tissue, gene_cells=len(gene), peak_cells=len(peak_index), shared_barcodes=len(shared))
        for field in FIELDS:
            peak = pd.Series(decode(obs[field]), index=peak_index)
            counts[field] = int(peak.loc[shared].astype(str).ne(gene.loc[shared, field].astype(str)).sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aging-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.aging_root / "raw/annotations"
    receipts = sorted(p for p in root.glob("*.obs.source.json") if "." not in p.name.removesuffix(".obs.source.json"))
    if len(receipts) != 21:
        raise ValueError(f"Expected 21 GEO tissue source receipts, found {len(receipts)}")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        report = pd.DataFrame(pool.map(compare, receipts))
    report.to_csv(args.output, sep="\t", index=False)
    if ((report.gene_cells != report.shared_barcodes) | (report.peak_cells != report.shared_barcodes)
            | report[FIELDS].ne(0).any(axis=1)).any():
        raise ValueError(f"GEO annotations differ between assays. See {args.output}")


if __name__ == "__main__":
    main()
