"""Export the universal GSE288730 peak axis from a peak-count H5AD, without reading counts."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="Local H5AD or HTTPS GEO peak-count URL")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with ExitStack() as stack:
        source = args.source
        if source.startswith("https://"):
            from remote_h5 import RemoteH5  # Available in the mouse_aging preprocessing checkout.
            source = stack.enter_context(RemoteH5(source, block_size=1024**2, budget=128 * 1024**2))
        h = stack.enter_context(h5py.File(source, "r"))
        var = h["var"]
        axis = var["chr"]
        if isinstance(axis, h5py.Group):
            codes = axis["codes"][:]
            if (codes < 0).any():
                raise ValueError("Missing chromosome in H5AD")
            chrom = pd.Categorical.from_codes(codes, axis["categories"].asstr()[:])
        else:
            chrom = var["chr"].asstr()[:]
        start, end = var["start"][:], var["end"][:]
        if len(start) != 1341077 or not all(np.issubdtype(v.dtype, np.integer) for v in [start, end]):
            raise ValueError("Expected the published GSE288730 universal integer peak axis")
        if (end <= start).any() or (start < 0).any():
            raise ValueError("Malformed peak interval")
        table = pd.DataFrame(dict(chrom=chrom, start=start, end=end))
        if table.duplicated().any():
            raise ValueError("Duplicate peak coordinates")
        # Canonical order independent of the H5AD's categorical encoding or row order.
        table["chrom"] = table.chrom.astype(str)
        table = table.sort_values(["chrom", "start", "end"])
        table.to_csv(args.output, mode="x", sep="\t", header=False, index=False)
        print(len(table), "unique aging peaks", flush=True)


if __name__ == "__main__":
    main()
