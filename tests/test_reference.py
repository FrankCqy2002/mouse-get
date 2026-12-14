import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pysam

from mouse_get import reference
from mouse_get.reference import (ATAC_CUTOFF, atlas_accessibility, block_totals, read_peaks,
                                 validate_union_subset, write_scores)
from mouse_get.reference_rna import promoter_overlaps


class ReferenceFeaturesTest(unittest.TestCase):
    def test_panel_export_pools_stores_before_filtering_and_records_denominator(self):
        import zarr

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            axis = work / "union.bed"
            axis.write_text("chr1\t0\t501\nchr1\t501\t1002\nchr2\t0\t501\n")
            panel = work / "panel.bed"
            panel.write_text("chr1\t0\t501\nchr1\t501\t1002\n")
            order = work / "order"
            order.write_text("K\n")
            manifest = work / "contexts.tsv"
            manifest.write_text("context_id\tcohort\tstore\naging/A\taging\ta\naging/A\taging\tb\n")
            track = work / "track.bed"
            track.write_text("chr1\t0\t3\tK\t5\t+\tPWM1\t1\n")
            path = pysam.tabix_index(str(track), preset="bed")
            dest = work / "export"
            argv = ["reference", "--assembly", "mm10", "--contexts", str(manifest), "--peaks", str(panel),
                    "--cluster-order", str(order), "--track", path, "--out", str(dest)]
            stores = {"a": np.array([1, 1, 499998]), "b": np.array([0, 1, 499999])}

            def read_counts(store, peaks):
                pd.testing.assert_frame_equal(peaks, read_peaks(axis, "mm10"))
                return stores[store]

            with (patch("sys.argv", argv), patch.object(reference, "UNION_BED", axis),
                  patch.object(reference, "ORDER_SHA256", hashlib.sha256(order.read_bytes()).hexdigest()),
                  patch.object(reference, "insertion_counts", read_counts)):
                reference.main()
            row = pd.read_csv(dest / "contexts.tsv", sep="\t").iloc[0]
            self.assertEqual((row.stores, row.peak_insertions, row.total_union_insertions, row.accessible_peaks),
                             (2, 3, 1000000, 1))
            root = zarr.open_group(str(dest / "regions.zarr"), mode="r")
            np.testing.assert_allclose(root["atpm"][row.zarr_key][:], [0, np.log10(1.2) / np.log10(100000.7)])
            meta = json.loads((dest / "provenance.json").read_text())
            self.assertEqual(meta["accessibility"], reference.ATLAS_ACCESSIBILITY)

    def test_full_union_cutoff_precedes_scaling_and_subsetting(self):
        union = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chr2"],
                              "start": [0, 501, 0, 501], "end": [501, 1002, 501, 1002]})
        panel = union.iloc[[1, 2]].reset_index(drop=True)
        selected = validate_union_subset(panel, union)
        np.testing.assert_array_equal(selected, [1, 2])
        counts = np.array([0, 1, 2, 999997])
        scaled = atlas_accessibility(counts)
        # One insertion per million fails. Two pass even when scaling brings
        # that score below 0.05 and the maximum is outside the exported panel.
        self.assertEqual(ATAC_CUTOFF, 0.05)
        np.testing.assert_allclose(scaled[selected], [0, np.log10(1.2) / np.log10(100000.7)])
        self.assertLess(scaled[2], ATAC_CUTOFF)
        self.assertEqual(scaled[3], 1)
        with self.assertRaises(ValueError):
            validate_union_subset(panel.assign(start=1, end=502), union)

    def test_invalid_insertions_are_rejected(self):
        for values in ([0, 0], [-1, 7]):
            with self.assertRaises(ValueError):
                atlas_accessibility(np.array(values))

    def test_insertion_totals_preserve_adjacent_gapped_and_overlapping_intervals(self):
        signal = np.array([2, 3, 7, 11, 13, 17, 19])
        for starts, ends in [([0, 2, 5], [2, 3, 7]), ([0, 2, 3], [7, 4, 6]), ([0], [7])]:
            actual = block_totals(signal, np.array(starts), np.array(ends))
            np.testing.assert_array_equal(actual, [sum(signal[i:j]) for i, j in zip(starts, ends)])

    def test_cluster_score_sum_and_boundary_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "peaks.bed").write_text("chr1\t10\t20\nchr1\t13\t15\nchr1\t20\t21\n")
            raw = work / "hits.bed"
            raw.write_text("chr1\t8\t10\tK\t17\t+\tPWM1\t3\n"
                           "chr1\t9\t14\tK\t8\t+\tPWM1\t4\n"
                           "chr1\t13\t20\tK\t11\t-\tPWM2\t2\n"
                           "chr1\t19\t21\tL\t3\t+\tPWM3\t2\n")
            track = pysam.tabix_index(str(raw), preset="bed")
            peaks = read_peaks(work / "peaks.bed", "mm10")
            actual = np.zeros((3, 3), dtype=np.float32)
            write_scores(track, peaks, ["K", "L", "Q"], actual)
        np.testing.assert_array_equal(actual, [[19, 3, 0], [19, 0, 0], [0, 3, 0]])

    def test_transcript_tss_uses_correct_strand_and_half_open_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            annotation = Path(tmp) / "genes.gff3"
            annotation.write_text(
                "#description: mouse (GRCm38), version M25 (Ensembl 100)\n"
                "chr1\ttest\ttranscript\t1001\t2601\t.\t+\t.\tgene_id=A.1;gene_name=A\n"
                "chr1\ttest\ttranscript\t1001\t2601\t.\t-\t.\tgene_id=B.1;gene_name=B\n")
            _, matches = promoter_overlaps(["chr1:699-700", "chr1:700-701", "chr1:1300-1301",
                                           "chr1:1301-2300", "chr1:2300-2301", "chr1:2900-2901"],
                                          annotation, 300)
        self.assertEqual(list(matches.itertuples(index=False, name=None)),
                         [(1, "A", "+"), (2, "A", "+"), (4, "B", "-"), (5, "B", "-")])
