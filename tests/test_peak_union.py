from pathlib import Path
import tempfile
import unittest

import pandas as pd

from mouse_get.io import MM10_CHROMS
from scripts.build_peak_union import read_native, union_peaks


class AtlasTileTest(unittest.TestCase):
    def test_union_is_on_grid_and_retains_one_base_overlaps(self):
        sizes = pd.Series(2100, index=MM10_CHROMS)
        with tempfile.TemporaryDirectory() as temp:
            bed = Path(temp) / "source.bed"
            bed.write_text("chr1\t250\t1000\nchr10\t1500\t2000\n")
            dev, _ = read_native(bed, "development", sizes)
            bed.write_text("chr1\t999\t1001\n")
            aging, _ = read_native(bed, "aging", sizes)
            tiles, support, membership = union_peaks(pd.concat([dev, aging]), sizes)
            self.assertEqual(list(tiles.itertuples(index=False, name=None)),
                             [("chr1", 0, 500), ("chr1", 500, 1000), ("chr1", 1000, 1500),
                              ("chr10", 1500, 2000)])
            self.assertEqual(list(support.development), [1, 1, 0, 1])
            self.assertEqual(list(support.aging), [0, 1, 1, 0])
            self.assertEqual(len(membership), 5)
