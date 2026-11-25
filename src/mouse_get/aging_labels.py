"""Article labels for the Lu aging atlas and membership in the requested parent cohort."""
import hashlib
from pathlib import Path

from .io import read_tsv


LABELS = Path(__file__).with_name("resources") / "aging-paper-labels.tsv"
LABEL_FIELDS = ["paper_id", "collapsed_label", "geo_tissue", "geo_label"]


def read_parents(path, labels):
    """Read a source-file-resolution roster using the exact tissue-level identifiers in S2."""
    table = read_tsv(path)
    if list(table.columns) != ["paper_id"]:
        raise ValueError("Supply the author roster as one paper_id column of complete Table S2 IDs. "
                         "A roster with anatomical or sex strata needs a separate store mapping.")
    ids = table.paper_id
    if len(ids) != 386 or not ids.is_unique or ids.eq("").any():
        raise ValueError("Expected 386 distinct, nonempty Table S2 paper_id values before depth filtering")
    unknown = set(ids) - set(labels.paper_id)
    missing = set(labels.loc[labels.s4_rows.gt(0), "paper_id"]) - set(ids)
    if unknown or missing:
        raise ValueError(f"Roster has {len(unknown)} unknown S2 IDs and omits {len(missing)} parents seen in S4")
    return sorted(ids)


def roster_digest(ids):
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def label_parents(source, labels):
    joined = source.merge(labels[["geo_tissue", "geo_label", "paper_id", "paper_tissue",
                                  "paper_label", "collapsed_label"]],
                          left_on=["source_tissue", "Main_cell_type"], right_on=["geo_tissue", "geo_label"],
                          how="left", validate="many_to_one")
    if joined.paper_id.isna().any():
        missing = joined.loc[joined.paper_id.isna(), ["source_tissue", "Main_cell_type"]].drop_duplicates()
        raise ValueError(f"Aging labels lack a Table S2 mapping: {missing.to_dict(orient='records')}")
    return joined


def export_roster(manifest, path):
    aging = manifest.loc[manifest.cohort.eq("aging")] if manifest is not None else None
    if path is None:
        if aging is not None and "aging_parents_sha256" in aging and aging.aging_parents_sha256.ne("").any():
            raise ValueError("Pass the same --aging-parents file used to select the starting cohort")
        return {}
    if aging is None or aging.empty:
        raise ValueError("An aging parent roster requires aging contexts")
    labels = read_tsv(LABELS)
    parents = read_parents(path, labels)
    digest = roster_digest(parents)
    required = {"paper_id", "aging_parents_sha256", "context_id", "label", "tissue", "level"}
    if not required <= set(aging) or not aging.aging_parents_sha256.eq(digest).all():
        raise ValueError("Export the catalog built with this same 386-parent starting cohort")
    lookup = labels.set_index("paper_id")
    for row in aging[list(sorted(required))].drop_duplicates().itertuples(index=False):
        if row.paper_id not in parents:
            raise ValueError(f"Context outside the starting cohort: {row.context_id}")
        parent = lookup.loc[row.paper_id]
        expected = "aging/" + parent.geo_tissue + "/" + parent.paper_label
        if (row.context_id, row.label, row.tissue, row.level) != (expected, parent.paper_label, parent.paper_tissue, "main"):
            raise ValueError(f"Catalog disagrees with Table S2 for {row.paper_id}")
    return {"aging_parent_count": len(parents), "aging_parents_sha256": digest,
            "aging_parent_roster_file": path.name}
