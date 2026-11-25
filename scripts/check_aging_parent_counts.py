"""Check alternative counting units against the published aging subtype analysis."""
import argparse
from pathlib import Path

import pandas as pd


PARENT = ["source_tissue", "Main_cell_type"]
CHILD = PARENT + ["Subcluster_id"]
MUSCLE_TYPES = ["Type IIA_IIX myonuclei", "Type IIB myonuclei"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aging-root", required=True, type=Path)
    root = parser.parse_args().aging_root
    catalog = pd.read_csv(root / "processed/metadata/subtype_catalog.tsv", sep="\t")
    per_tissue = []
    for tissue in catalog.source_tissue.unique():
        fields = ["Main_cell_type", "Subcluster_id", "Tissue", "Gender", "Sample"]
        cells = pd.read_parquet(root / f"raw/annotations/{tissue}.obs.parquet", columns=fields)
        if tissue == "Muscle":
            fibers = cells.loc[cells.Main_cell_type.isin(MUSCLE_TYPES)]
            parts = fibers.Subcluster_id.astype(str).str.extract(
                r"^(?P<parent>Type IIA_IIX myonuclei|Type IIB myonuclei)"
                r"(?: - (?P<sex>Male|Female))? - (?P<site>Quadriceps|Gastrocnemius) - \d+$")
            expected_site = "Muscle(" + parts.site.str.lower() + ")"
            sex_scoped = fibers.Main_cell_type.eq("Type IIB myonuclei")
            if (not parts.parent.eq(fibers.Main_cell_type.astype(str)).all()
                    or not expected_site.eq(fibers.Tissue.astype(str)).all()
                    or not parts.sex.notna().eq(sex_scoped).all()
                    or not parts.loc[sex_scoped, "sex"].eq(fibers.loc[sex_scoped, "Gender"].astype(str)).all()):
                raise ValueError("Subtype ID and cell-level muscle annotations disagree")
        summary = cells.groupby(["Main_cell_type", "Subcluster_id"], observed=True).agg(
            geo_cells=("Sample", "size"), samples=("Sample", "nunique"))
        per_tissue.append(summary.reset_index().assign(source_tissue=tissue))

    rows = catalog.merge(pd.concat(per_tissue), on=CHILD, validate="one_to_one", how="outer")
    if not rows.geo_cells.eq(rows.cells).all():
        raise ValueError("Released GEO cell counts and local subtype catalog disagree")
    multi = rows.groupby(PARENT).Subcluster_id.transform("size").gt(1)
    selected = rows.loc[multi].copy()
    qc = pd.read_csv(root / "processed/reports/subtype_qc.tsv", sep="\t")
    selected = selected.merge(qc.loc[qc.verified, ["subtype_uid", "n_cells"]], on="subtype_uid",
                              how="left", validate="one_to_one")
    if selected.n_cells.isna().any():
        raise ValueError("A selected subtype lacks a verified insertion-store count")
    fibers = selected.source_tissue.eq("Muscle") & selected.Main_cell_type.isin(MUSCLE_TYPES)
    selected["candidate_parent"] = selected.Main_cell_type.where(
        ~fibers, selected.Subcluster_id.str.replace(r" - \d+$", "", regex=True))
    print(selected.loc[fibers].groupby("candidate_parent").agg(
        subtypes=("Subcluster_id", "size"), annotated_cells=("geo_cells", "sum"),
        fragment_positive_cells=("n_cells", "sum")).to_string())
    for label in ["Main_cell_type", "candidate_parent"]:
        counts = selected.groupby(["source_tissue", label]).n_cells.sum()
        print(f"{label}: {len(counts)} parents, {counts.gt(600).sum()} with >600 observed ATAC cells")
    print(f"Selected subtype rows: {len(selected)} of {len(rows)}")
    print(f"Median annotated cells per selected subtype: {selected.geo_cells.median():g}")
    print(f"Upper bound on the median for any 1,828 intact rows: {rows.geo_cells.nlargest(1828).median():g}")
    print(f"Selected subtypes with >10 distinct GEO Sample values: {selected.samples.gt(10).sum()}")


if __name__ == "__main__":
    main()
