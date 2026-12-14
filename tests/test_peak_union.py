import unittest

import numpy as np
import pandas as pd

from mouse_get.reference import validate_union_subset
from scripts.build_peak_union import select_peaks
from scripts.development_centers import strongest_center


class PublishedAtlasUnionTest(unittest.TestCase):
    def test_direct_overlap_and_exact_boundary(self):
        aging = pd.DataFrame({"center": [1021]})
        dev = pd.DataFrame({"center": [1420, 1421, 2600, 2610]})
        actual = select_peaks(aging, dev, 10_000)
        self.assertEqual(actual.winning_center.tolist(), [1021, 1021, 1421, 2600, 2600])
        self.assertEqual(actual.kept.tolist(), [True,False,True,True,False])

    def test_local_signal_ties_and_edges(self):
        counts = np.zeros(1000, dtype=int)
        counts[60:260] = 10
        self.assertEqual(strongest_center(counts), (160,2000))
        self.assertEqual(strongest_center(np.zeros(501, dtype=int)), (250,0))
        self.assertEqual(strongest_center(np.ones(199, dtype=int)), (99,199))

    def test_subset_accepts_off_grid_atlas_coordinates(self):
        peaks = pd.DataFrame({"chrom": ["chr1"], "start": [421], "end": [821]})
        validate_union_subset(peaks, peaks)
        with self.assertRaises(ValueError):
            validate_union_subset(peaks.assign(start=422, end=822), peaks)
        with self.assertRaisesRegex(ValueError, "400-bp"):
            validate_union_subset(peaks.assign(end=921), peaks)
