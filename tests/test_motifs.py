import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from mouse_get.prepare import score_motifs


class MotifScoringTest(unittest.TestCase):
    def test_pwm_threshold_and_reverse_strand_in_batched_regions(self):
        regions = ["AAAAAAAACCCCTTTTTTTT", "AAAAAAACCCCCTTTTTTTG", "TTTTTTTTTTTTCCCCCCCC"]
        sequence = "".join(regions)
        width = len(regions[0])
        self.assertTrue(all(len(region) == width for region in regions))
        coordinates = pd.DataFrame({
            "chrom": ["chr1"] * len(regions),
            "start": np.arange(len(regions)) * width,
            "end": np.arange(1, len(regions) + 1) * width,
        })
        pwm = np.full((4, 8), -3.0)
        pwm[0] = 1.0
        output = np.zeros((len(regions), 1), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as temp:
            fasta = Path(temp) / "reference.fa"
            fasta.write_text(f">chr1\n{sequence}\n")
            pysam.faidx(str(fasta))
            score_motifs(fasta, {"chr1": len(sequence)}, coordinates, [pwm], np.array([7.5]), output)
        np.testing.assert_array_equal(output[:, 0], [2, 0, 5])
