"""Compare both axes and peak scores with the pinned GET bedtools helper on a small fixture."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import zarr

from mouse_get.reference import read_peaks

p = argparse.ArgumentParser(description=__doc__)
for field in ["get-source", "store", "peaks", "track"]:
    p.add_argument("--" + field, type=Path, required=True)
p.add_argument("--assembly", choices=["mm10", "hg38"], required=True)
a = p.parse_args()
source, track = a.get_source.resolve(), a.track.resolve()
sys.path.insert(0, str(source / "tutorials"))
from preprocess_utils import query_motif, get_motif

bed = read_peaks(a.peaks, a.assembly)
z = zarr.open_group(str(a.store.resolve() / "regions.zarr"), mode="r")
rows = (bed.chrom + ":" + bed.start.astype(str) + "-" + bed.end.astype(str)).to_numpy()
columns = (source / "tutorials/human_motif_cluster_id").read_text().splitlines()
np.testing.assert_array_equal(z["motif_names"][:], columns)
np.testing.assert_array_equal(z["peak_names"][:], rows)
with tempfile.TemporaryDirectory() as work:
    previous = os.getcwd()
    try:
        os.chdir(work)
        bed.assign(score=1).to_csv("ordered.bed", sep="\t", index=False, header=False)
        with open("union.bed", "w") as out:
            subprocess.run(["bedtools", "merge", "-i", "ordered.bed"], check=True, stdout=out)
        result = get_motif("ordered.bed", query_motif("union.bed", str(track)), a.assembly)
        scores = pd.read_csv(result, sep="\t", names=["chrom", "start", "end", "motif", "score"])
    finally:
        os.chdir(previous)
scores["peak"] = scores.chrom + ":" + scores.start.astype(str) + "-" + scores.end.astype(str)
expected = scores.pivot(index="peak", columns="motif", values="score").reindex(index=rows, columns=columns).fillna(0)
actual = z["data"][:]
np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5)
print(a.assembly, actual.shape, "max_abs_delta", np.abs(actual - expected.to_numpy()).max(),
      "nonzero", np.count_nonzero(actual))
