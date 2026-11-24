from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd

from mouse_get.io import read_tsv, write_tsv
from mouse_get.prepare import catalog


class AgingCatalogTest(unittest.TestCase):
    def test_pool_observed_cells_within_tissue_before_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            (processed / "metadata").mkdir(parents=True)
            (processed / "reports").mkdir()
            rows = [
                ("a", "Liver", "Type", "a", 400, 300),
                ("b", "Liver", "Type", "b", 400, 301),
                ("c", "Lung", "Type", "c", 700, 600),
                ("d", "Lung", "Other", "d", 800, None),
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
            self.assertEqual(manifest.context_id.tolist(), ["aging/Liver/Type"] * 2)
            self.assertEqual(manifest.observed_cells.tolist(), [300, 301])
            report = read_tsv(root / "catalog.coverage.tsv").set_index("context_id")
            self.assertEqual(report.loc["aging/Lung/Other", "available_stores"], 0)
            self.assertFalse(report.loc["aging/Lung/Type", "included"])
            self.assertEqual(report.loc["aging/Liver/Type", "observed_cells"], 601)
