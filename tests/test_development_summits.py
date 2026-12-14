"""Tests for the per-L3 branch of the atlas merger. No external data needed."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from mouse_get.prepare import file_hash
from scripts import summit_union as union


def frame(sites, p=None, q=None, profile=None):
    n = len(sites)
    return pd.DataFrame(dict(center=sites, pscore=p if p is not None else np.arange(n),
                             qscore=q if q is not None else np.ones(n),
                             profile=profile if profile is not None else np.arange(n)))


def intervals(*rows):
    return pd.DataFrame(rows, columns=["start", "end"])


class DevelopmentSummitsTest(unittest.TestCase):
    def test_aging_priority_and_exact_adjacency(self):
        # The strongest candidate overlaps aging by a single base.
        # Removing it first allows a candidate one base farther away to survive.
        calls = frame([1500, 1501, 2001, 2002], p=[200., 20., 1., 2.])
        status, _ = union.assign_summits(calls, intervals((900, 2200)), [1000], 5000)
        self.assertEqual(status.tolist(), [2, 4, 3, 4])

    def test_master_membership_multiple_summits_and_boundaries(self):
        calls = frame([249, 250, 1249, 1250, 3749, 3750])
        status, membership = union.assign_summits(
            calls, intervals((50, 1250), (2000, 2200), (3700, 3900)), [], 4000)
        self.assertEqual(status.tolist(), [1, 4, 4, 0, 4, 1])
        self.assertEqual(membership.tolist(), [0, 0, 0, -1, 2, 2])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            union.assign_summits(calls, intervals((200, 500), (310, 800)), [], 4000)

    def test_significance_ties_are_independent_of_input_order(self):
        calls = frame([1020, 1000, 1000, 950, 930],
                      p=[8., 8., 8., 8., 7.], q=[5., 5., 5., 4., 6.],
                      profile=[0, 5, 3, 1, 2])
        for data in (calls, calls.iloc[::-1]):
            status, _ = union.assign_summits(data, intervals((800, 1500)), [], 1800)
            self.assertEqual(data.loc[status == 4, "profile"].tolist(), [3])

    def test_merge_with_missing_master_and_different_l3_summits(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            src = path / "calls"
            out = path / "merged"
            src.mkdir()
            args = SimpleNamespace(development_summits=src, out=out)
            dev = intervals((900, 3700), (4500, 4700)).assign(chrom="chr1")
            age = pd.DataFrame(dict(chrom=["chr1"], center=[1000]))
            store = {"A":{"library":40}, "B":{"library":60}}
            meta = dict(stores=store, sizes={"chr1":5000},
                        caller=file_hash(Path(union.__file__).with_name("macs3_summits.py")))
            (src/"sources.json").write_text(json.dumps(meta))
            (src/"profiles.tsv").write_text("subtype_uid\tinsertions\tsummits\nA\t40\t3\nB\t60\t2\n")
            for uid, sites in (("A", [1300, 2000, 4000]), ("B", [2010, 3100])):
                (src/uid).mkdir()
                rows = [[s-100, s+100, s, 10, 10 if uid=="A" else 20, 4] for s in sites]
                np.savez(src/uid/"chr1.npz", calls=np.asarray(rows, float),
                         insertions=store[uid]["library"])
            with patch.object(union, "MM10_CHROMS", ("chr1",)):
                union.build_from_summits(args, dev, age, meta["sizes"], {})
                with gzip.open(out/"development-additions.bed.gz", "rt") as stream:
                    additions = stream.read()
                self.assertEqual(additions, "chr1\t1760\t2261\nchr1\t2850\t3351\n")
                self.assertEqual((out/"joint-peaks.bed").read_text(), "chr1\t750\t1251\n"+additions)
                with gzip.open(out/"development-summits.bed.gz", "rt") as stream:
                    self.assertEqual(len(stream.readlines()), 5)
                with gzip.open(out/"development-501.bed.gz", "rt") as stream:
                    self.assertEqual(len(stream.readlines()), 4)
                summary = json.loads((out/"summary.json").read_text())
                self.assertEqual(summary["master_intervals_without_summit"], 1)
                self.assertEqual(summary["master_intervals_with_multiple_additions"], 1)
                self.assertEqual(summary["joint_bed_sha256"], file_hash(out/"joint-peaks.bed"))
                args.out = path / "invalid"
                (src/"profiles.tsv").write_text("subtype_uid\tinsertions\tsummits\nA\t41\t3\nB\t60\t2\n")
                with self.assertRaisesRegex(ValueError, "totals"):
                    union.build_from_summits(args, dev, age, meta["sizes"], {})
                self.assertFalse(args.out.exists())
