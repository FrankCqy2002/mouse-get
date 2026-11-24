import tempfile
import unittest
from pathlib import Path

import numpy as np
import pysam

from mouse_get.reference import read_peaks, write_scores
from mouse_get.reference_rna import promoter_overlaps


class ReferenceFeaturesTest(unittest.TestCase):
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
