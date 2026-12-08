from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd

from mouse_get.io import read_tsv, write_tsv
from mouse_get.aging_labels import LABELS, export_roster
from mouse_get.prepare import catalog


class AgingCatalogTest(unittest.TestCase):
    def test_collapsed_stores_use_observed_inclusive_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "processed"
            sources = proc / "metadata/main_celltypes"
            reports = proc / "reports/main_celltypes"
            sources.mkdir(parents=True)
            reports.mkdir(parents=True)
            labels = ["Hepatocytes", "Adipocytes"]
            source = pd.DataFrame({"celltype_uid": ["a", "b"], "Main cell type (collapsed)": labels,
                                   "expected_cells": [1100, 1100]})
            write_tsv(source, sources / "catalog.tsv")
            qc = source.rename(columns={"Main cell type (collapsed)": "collapsed_label"})
            write_tsv(qc.assign(n_cells=[1000, 999], passed=True), reports / "main_celltype_qc.tsv")
            for uid in source.celltype_uid:
                (proc / "bpcells" / uid).mkdir(parents=True)
            out = root / "selected.tsv"
            catalog(SimpleNamespace(aging_root=root, development_root=None, aging_tissue=None,
                                    aging_level=None, min_cells=1000, max_contexts_per_cohort=None, output=out))
            selected = read_tsv(out)
            self.assertEqual(selected.context_id.tolist(), ["aging/collapsed/a"])
            self.assertEqual(selected.label.tolist(), ["Hepatocytes"])
            self.assertEqual(read_tsv(out.with_suffix(".coverage.tsv")).included.sum(), 1)

    def test_pool_observed_cells_within_tissue_before_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            (processed / "metadata").mkdir(parents=True)
            (processed / "reports").mkdir()
            rows = [
                ("a", "Liver", "Mesothelial cells", "a", 400, 300),
                ("b", "Liver", "Mesothelial cells", "b", 400, 301),
                ("c", "Lung", "Mesothelial cells", "c", 700, 600),
                ("d", "Lung", "Adipocytes", "d", 800, None),
            ]
            columns = ["subtype_uid", "source_tissue", "Main_cell_type", "Subcluster_id",
                       "cells", "observed"]
            source = pd.DataFrame(rows, columns=columns)
            write_tsv(source.drop(columns="observed"), processed / "metadata/subtype_catalog.tsv")
            qc = source.dropna().rename(columns={"observed": "n_cells", "cells": "expected_cells"})
            write_tsv(qc.assign(verified=True), processed / "reports/subtype_qc.tsv")
            for uid in qc.subtype_uid:
                (processed / "bpcells" / uid).mkdir(parents=True)
            out = root / "catalog.tsv"
            catalog(SimpleNamespace(aging_root=root, development_root=None, aging_tissue=None,
                                    aging_level="L2", min_cells=601, max_contexts_per_cohort=None, output=out))
            manifest = read_tsv(out)
            self.assertEqual(manifest.context_id.tolist(), ["aging/Liver/Mesothelial cells"] * 2)
            self.assertEqual(manifest.observed_cells.tolist(), [300, 301])
            report = read_tsv(root / "catalog.coverage.tsv").set_index("context_id")
            self.assertEqual(report.loc["aging/Lung/Adipocytes", "available_stores"], 0)
            self.assertFalse(report.loc["aging/Lung/Mesothelial cells", "included"])
            self.assertEqual(report.loc["aging/Liver/Mesothelial cells", "observed_cells"], 601)

    def test_select_roster_before_context_cap(self):
        labels = read_tsv(LABELS)
        # Use all S4-supported parents plus arbitrary unconfirmed rows only as a test fixture.
        members = labels.sort_values("s4_rows", ascending=False).head(386).paper_id
        chosen = members.iloc[0]
        outside = labels.loc[~labels.paper_id.isin(members), "paper_id"].iloc[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "processed"
            (proc / "metadata").mkdir(parents=True)
            (proc / "reports").mkdir()
            roster = root / "synthetic.tsv"
            write_tsv(members.to_frame(), roster)
            source = pd.DataFrame(dict(subtype_uid="sub_" + labels.index.astype(str), source_tissue=labels.geo_tissue,
                                       Main_cell_type=labels.geo_label, Subcluster_id=labels.geo_label,
                                       cells=labels.paper_id.map({chosen: 601, outside: 900}).fillna(100).astype(int)))
            write_tsv(source, proc / "metadata/subtype_catalog.tsv")
            qc = source.loc[source.cells.ge(601), ["subtype_uid", "cells"]].rename(columns={"cells": "expected_cells"})
            write_tsv(qc.assign(n_cells=qc.expected_cells, verified=True), proc / "reports/subtype_qc.tsv")
            for uid in qc.subtype_uid:
                (proc / "bpcells" / uid).mkdir(parents=True)
            out = root / "catalog.tsv"
            catalog(SimpleNamespace(aging_root=root, development_root=None, aging_tissue=None, aging_parents=roster,
                                    aging_level="main", min_cells=601, max_contexts_per_cohort=1, output=out))
            report = read_tsv(root / "catalog.coverage.tsv").set_index("paper_id")
            self.assertEqual(report.in_starting_cohort.sum(), 386)
            self.assertFalse(report.loc[outside, "included"])
            selected = read_tsv(out)
            self.assertEqual(selected.paper_id.tolist(), [chosen])
            self.assertEqual(export_roster(selected, roster)["aging_parent_count"], 386)
