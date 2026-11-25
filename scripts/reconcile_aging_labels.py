"""Rebuild the Lu et al. S2/S4 crosswalk from the journal workbooks and GEO annotation catalog."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd


DIGESTS = {"s2": "5404e9e1fbf797f6467d47cb799a1b6876ceeb043ecc3a15b0ca42c560114e8a",
           "s4": "eba82df4d0cd770072f42d38818ea8c95cdb9f0a869e3f8be6d0a73f07cb21f9"}
# These are the only two S2 tissue-level names that differ after removing the organ prefix.
SKIN_NAMES = {"Skin.Inner bulge cells": "Inner bulge cells Krt6a+", "Skin.Upper HF": "Upper HF cells"}
# Spellings in S4 differ from the GEO main labels for these three tissue/label pairs.
S4_NAMES = {("Thymus", "Lymphoid cells_T cells gammadeltaT type 17 Il23r+"): "Lymphoid cells_T cells γδT type 17 Il23r+",
            ("iWAT", "Lymphoid cells_T cells gammadeltaT"): "Lymphoid cells_T cells γδT",
            ("Muscle", "Fibro_adipogenic progenitors"): "Fibro–adipogenic progenitors"}
S4_TISSUES = {"Ovary/Uterus": "Ovary", "Muscle(quadriceps)": "Muscle", "Muscle(gastrocnemius)": "Muscle"}


def workbook(path, key):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[key]:
        raise ValueError(f"{path} differs from the published {key.upper()} attachment")
    return pd.read_excel(path, header=1, keep_default_na=False).dropna(how="all")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("s2", "s4", "geo-catalog", "crosswalk", "subtype-audit"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    s2 = workbook(args.s2, "s2").iloc[:, :3].copy()
    s2.columns = ["paper_tissue", "paper_id", "collapsed_label"]
    s2[["geo_tissue", "paper_label"]] = s2.paper_id.str.split(".", n=1, expand=True)
    s2["geo_label"] = [SKIN_NAMES.get(key, label) for key, label in zip(s2.paper_id, s2.paper_label)]
    geo = pd.read_csv(args.geo_catalog, sep="\t", keep_default_na=False).rename(
        columns={"source_tissue": "geo_tissue", "Main_cell_type": "geo_label"})
    geo_key = ["geo_tissue", "geo_label"]
    by_parent = geo.groupby(geo_key, as_index=False).agg(geo_subclusters=("Subcluster_id", "nunique"),
                                                       geo_cells=("cells", "sum"))
    parents = s2.merge(by_parent, on=geo_key, how="outer", validate="one_to_one", indicator=True)
    if not (parents._merge.eq("both").all() and len(parents) == 536 and parents.paper_id.is_unique
            and parents.collapsed_label.nunique() == 144):
        raise ValueError("The S2 and GEO parent inventories disagree")
    parents = parents.drop(columns="_merge")

    sub = workbook(args.s4, "s4")[["Tissue", "Main_cell_type", "Subcluster_id", "Subcluster_annotations"]].copy()
    sub.columns = ["s4_analysis_tissue", "s4_parent", "s4_subtype", "s4_annotation"]
    sub["geo_tissue"] = sub.s4_analysis_tissue.replace(S4_TISSUES)
    sub["geo_label"] = [S4_NAMES.get((t, label), label) for t, label in zip(sub.geo_tissue, sub.s4_parent)]
    # Match spelling differences seen in S4 IDs without changing either source's displayed label.
    def id_key(value):
        return " ".join(value.replace("gammadelta", "γδ").replace("Fibro_adipogenic", "Fibro–adipogenic").split())
    sub["subtype_match_key"] = sub.s4_subtype.map(id_key)
    # Same parent, subtype number and Ank+/Nfact1+ markers in both annotations.
    bulge = (sub.geo_tissue.eq("Skin") & sub.geo_label.eq("Bulge stem cells")
             & sub.s4_subtype.eq("Bulge stem cells - 3"))
    sub.loc[bulge, "subtype_match_key"] = "Bulge stem cells Cd34+ - 3"
    geo["subtype_match_key"] = geo.Subcluster_id.map(id_key)
    joined = sub.merge(geo[geo_key + ["subtype_match_key", "Subcluster_id", "Subcluster_name"]],
                       on=geo_key + ["subtype_match_key"], how="left", validate="many_to_one", indicator=True)
    if len(sub) != 499 or not joined._merge.eq("both").all():
        raise ValueError("S4 subtype IDs did not all resolve uniquely in the GEO catalog")
    joined = joined.merge(parents[geo_key + ["paper_id"]], on=geo_key, validate="many_to_one")
    counts = joined.groupby("paper_id", as_index=False).agg(
        s4_analysis_tissues=("s4_analysis_tissue", lambda t: "|".join(sorted(set(t)))),
        s4_rows=("s4_subtype", "size"))
    parents = parents.merge(counts, on="paper_id", how="left", validate="one_to_one")
    parents["s4_rows"] = parents.s4_rows.fillna(0).astype(int)
    parents["s4_analysis_tissues"] = parents.s4_analysis_tissues.fillna("")
    parents.to_csv(args.crosswalk, sep="\t", index=False)
    joined.drop(columns=["subtype_match_key", "_merge"]).to_csv(args.subtype_audit, sep="\t", index=False)


if __name__ == "__main__":
    main()
