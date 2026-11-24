"""Locate the strongest 200-bp insertion signal inside each published development peak."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mouse_get.io import MM10_CHROMS, write_json, staged_directory
from mouse_get.prepare import file_hash

BLOCK = 512


def strongest_center(values):
    width = min(200, len(values))
    sums = np.r_[0, values].cumsum(dtype=np.int64)
    scores = sums[width:] - sums[:-width]
    best = scores.max()
    offsets = np.flatnonzero(scores == best)
    # Ties go to the window nearest the native midpoint, then to the left.
    offset = offsets[np.argmin(abs(2*offsets + width - len(values)))]
    return int(offset + width//2), int(best)


def chromosome(task):
    from bpcells.experimental.fragments import PrecalculatedInsertionMatrix

    chrom, size, peaks, stores, output = task
    matrices = [PrecalculatedInsertionMatrix(str(p)) for p in stores]
    rows = []
    for first in range(0, len(peaks), 2048):
        batch = peaks[first:first+2048]
        # Read each touched block once per store. Mask overhangs when scoring each native call.
        starts = np.unique(np.concatenate([np.arange(s//BLOCK, (e-1)//BLOCK+1) for s,e in batch])) * BLOCK
        origins = np.minimum(starts, size - BLOCK)
        query = pd.DataFrame(dict(chrom=chrom, start=origins, end=origins+BLOCK))
        counts = np.zeros((len(starts), BLOCK), dtype=np.int64)
        for matrix in matrices:
            counts += matrix.get_counts(query)[:, 0, :]
        for s, e in batch:
            lo, hi = np.searchsorted(starts, [s//BLOCK*BLOCK, (e-1)//BLOCK*BLOCK])
            values = np.concatenate([counts[k, max(s,starts[k])-origins[k]:min(e,starts[k]+BLOCK)-origins[k]]
                                     for k in range(lo,hi+1)])
            if len(values) != e-s:
                raise ValueError("Native interval reconstruction failed")
            offset, score = strongest_center(values)
            rows.append((chrom,s,e,s+offset,score))
    path = output / f"{chrom}.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, header=False)
    print(chrom, len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    raw = a.development / "raw/metadata/df_peak_by_L3_cell_type.csv"
    data = pd.read_csv(raw, usecols=["chr", "start", "end"])
    sizes = pd.read_csv(a.development / "raw/reference/mm10.chrom.sizes", sep="\t", header=None).set_index(0)[1]
    catalog = pd.read_csv(a.development / "processed/metadata/level3_catalog.tsv", sep="\t")
    stores = sorted(a.development / "processed/bpcells" / uid for uid in catalog.subtype_uid)
    if len(stores) != len(set(stores)) or not stores:
        raise ValueError("Expected distinct L3 stores")
    receipts = {}
    for path in stores:
        meta = json.loads((path / "attrs.json").read_text())
        if meta["assembly"] != "mm10" or meta["celltypes"] != [path.name]:
            raise ValueError(f"Unexpected store at {path}")
        receipts[path.name] = file_hash(path/"completion.json")
    with staged_directory(a.out) as out:
        tasks = [(c, int(sizes[c]), data.loc[data.chr.eq(c), ["start","end"]].sort_values(["start","end"]).to_numpy(),
                  stores, out) for c in MM10_CHROMS]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(chromosome, tasks))
        write_json(out / "sources.json", dict(source=raw.name, source_sha256=file_hash(raw), stores=receipts,
                                              smoothing_bp=200, chromosomes=list(MM10_CHROMS)))


if __name__ == "__main__":
    main()
