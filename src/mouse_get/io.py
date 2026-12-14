import gzip
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

MM10_CHROMS = tuple(f"chr{i}" for i in range(1, 20)) + ("chrX",)
ATLAS_PEAK_WIDTH = 400


def read_tsv(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def write_tsv(table, path):
    table.to_csv(path, sep="\t", index=False)


def open_text(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, encoding="utf-8")


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=Path(path).parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def staged_directory(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a new output directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        yield staging
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class Bundle:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "bundle.json").read_text())
        if self.meta["schema"] != 1 or self.meta["assembly"] != "mm10":
            raise ValueError("Expected a version 1 mm10 bundle")
        self.regions = read_tsv(self.path / "regions.tsv")
        self.contexts = read_tsv(self.path / "contexts.tsv")
        self.motifs = read_tsv(self.path / "motifs.tsv")["motif_id"].tolist()
        self.genes = read_tsv(self.path / "genes.tsv")
        self.motif_counts = np.load(self.path / "motif_counts.npy", mmap_mode="r")
        self.atac = np.load(self.path / "atac_logcpm.npy", mmap_mode="r")
        if self.motif_counts.shape != (len(self.regions), len(self.motifs)):
            raise ValueError("Motif array and index tables disagree")
        if self.atac.shape != (len(self.contexts), len(self.regions)):
            raise ValueError("ATAC array and index tables disagree")

    def rna(self, path):
        path = Path(path)
        meta = json.loads((path / "rna.json").read_text())
        if meta["bundle_id"] != self.meta["bundle_id"]:
            raise ValueError("RNA targets were prepared for a different ATAC bundle")
        expr = np.load(path / "expression.npy", mmap_mode="r")
        if expr.shape != (len(self.contexts), len(self.genes)):
            raise ValueError("Expression array and index tables disagree")
        return expr, meta
