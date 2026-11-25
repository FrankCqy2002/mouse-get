import tempfile
import unittest
from pathlib import Path

import pandas as pd

from mouse_get.aging_labels import LABELS, export_roster, label_parents, read_parents, roster_digest
from mouse_get.io import read_tsv, write_tsv


class AgingLabelsTest(unittest.TestCase):
    def test_article_labels_and_subtype_evidence(self):
        labels = read_tsv(LABELS)
        self.assertEqual(len(labels), 536)
        self.assertEqual(labels.collapsed_label.nunique(), 144)
        self.assertEqual(labels.s4_rows.sum(), 499)
        self.assertEqual(labels.s4_rows.gt(0).sum(), 225)
        source = pd.DataFrame({"source_tissue": ["Ovary", "Skin"], "Main_cell_type":
                               ["Granulosa cells", "Inner bulge cells Krt6a+"]})
        labeled = label_parents(source, labels)
        self.assertEqual(labeled.paper_tissue.tolist(), ["Ovary/Uterus", "Skin"])
        self.assertEqual(labeled.paper_id.tolist(), ["Ovary.Granulosa cells", "Skin.Inner bulge cells"])

    def test_roster_checks_precede_export(self):
        # A synthetic index checks cohort mechanics independently of the missing author roster.
        labels = read_tsv(LABELS)
        test_ids = labels.sort_values("s4_rows", ascending=False).head(386).paper_id
        with tempfile.TemporaryDirectory() as tmp:
            roster = Path(tmp) / "synthetic.tsv"
            write_tsv(test_ids.to_frame(), roster)
            ids = read_parents(roster, labels)
            parent = labels.set_index("paper_id").loc[ids[0]]
            context = "aging/" + parent.geo_tissue + "/" + parent.paper_label
            manifest = pd.DataFrame([dict(cohort="aging", paper_id=ids[0], label=parent.paper_label,
                                          tissue=parent.paper_tissue, context_id=context, level="main",
                                          aging_parents_sha256=roster_digest(ids))])
            self.assertEqual(export_roster(manifest, roster)["aging_parent_count"], 386)
            with self.assertRaises(ValueError):
                export_roster(manifest, None)
            with self.assertRaises(ValueError):
                export_roster(manifest.assign(label="mismatch"), roster)
            with self.assertRaises(ValueError):
                export_roster(manifest.assign(paper_id="outside"), roster)
            write_tsv(test_ids.iloc[1:].to_frame(), roster)
            with self.assertRaisesRegex(ValueError, "386"):
                read_parents(roster, labels)
