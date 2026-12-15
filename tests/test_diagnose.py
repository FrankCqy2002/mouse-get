"""Verify the inference controls against direct masked-row calculations."""
from dataclasses import replace
import importlib.util
import unittest

import numpy as np

from mouse_get.diagnose import Windows, analyze, bias_audit, collect, fit_baselines, permutation
from mouse_get.position_probe import neighbor_moments


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        # Four positions per window. Feature 2 imitates the constant binary ATAC channel.
        self.targets = np.array([[1., 1.], [3., 1.], [4., 1.], [8., 1.], [10., 1.]])
        self.n = np.array([2, 2, 1])
        hidden = np.array([[2., 1.], [6., 1.], [10., 1.]])
        visible = np.array([[1., 1.], [3., 1.], [5., 1.]])
        self.w = Windows(self.n, visible, hidden, hidden + 0.5,
                         (self.targets ** 2).sum(0), self.errors(hidden + 0.5),
                         4, 0., 0., 0.)

    def errors(self, x):
        return ((self.targets - np.repeat(x, self.n, axis=0)) ** 2).sum(0)

    def test_weighting_and_controls(self):
        baselines = fit_baselines(self.w)
        np.testing.assert_allclose(baselines[0], [49 / 12, 1])
        np.testing.assert_allclose(baselines[3], [2, 0])
        result = analyze(self.w, baselines)
        scores = result["mse"]
        self.assertAlmostEqual(scores["train_mean"], ((self.targets - baselines[0]) ** 2).mean())
        self.assertAlmostEqual(scores["model"], self.errors(self.w.pred).mean() / 5)
        self.assertAlmostEqual(scores["hidden_mean_floor"], self.errors(self.w.hidden).mean() / 5)
        self.assertAlmostEqual(scores["linear_visible"], scores["hidden_mean_floor"])
        self.assertAlmostEqual(scores["train_bias_corrected"], scores["hidden_mean_floor"])
        self.assertAlmostEqual(result["accessibility_mse"], 0.25)
        self.assertEqual(result["contexts_swapped"], 2)
        self.assertAlmostEqual(scores["shuffled_context"], self.errors(self.w.pred[[1, 0, 2]]).mean() / 5)

    def test_permutation_preserves_mask_count(self):
        counts = np.array([10, 10, 12, 12, 10, 11])
        donor = permutation(counts, 5)
        np.testing.assert_array_equal(counts[donor], counts)
        np.testing.assert_array_equal(np.sort(donor), np.arange(6))
        np.testing.assert_array_equal(np.flatnonzero(donor == np.arange(6)), [5])

    def test_reject_position_specific_predictions(self):
        with self.assertRaisesRegex(ValueError, "vary by masked row"):
            analyze(replace(self.w, max_spread=0.1), fit_baselines(self.w))

    def test_bias_correction_uses_only_training_offsets(self):
        pred = self.w.hidden + [1., -1.]
        val = replace(self.w, pred=pred, error_squares=self.errors(pred))
        result = bias_audit(self.w, val)
        self.assertAlmostEqual(result["train_subset"]["squared_bias"], 0.25)
        self.assertAlmostEqual(result["val"]["squared_bias"], 1)
        self.assertAlmostEqual(result["val"]["centered_window_error"], 0)
        self.assertAlmostEqual(result["val"]["corrected_with_train_subset"],
                               self.errors(pred - 0.5).mean() / 5)

    def test_distance_correction_matches_direct_errors(self):
        # Include edge peaks, one distance tie and a window with only one visible peak.
        starts = np.array([[0, 2, 8, 9, 10, 13], [0, 2, 3, 4, 5, 6]])
        mask = np.array([[1, 0, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1]], dtype=bool)
        features = np.arange(24.).reshape(2, 6, 2)
        zz, zy = neighbor_moments(starts, features, mask)
        correction = features[0, [1, 4, 4, 4]]
        correction -= correction.mean(0)
        # The tie at 3 is resolved toward the lower coordinate.
        tie = np.array([[0, 2, 3, 4, 5, 6]])
        tie_mask = np.array([[0, 0, 1, 0, 1, 1]], dtype=bool)
        tie_values = features[:1]
        z = tie_values[0, [1, 3, 3]]
        z -= z.mean(0)
        np.testing.assert_allclose(neighbor_moments(tie, tie_values, tie_mask)[0], (z ** 2).sum(0))
        predicted = np.repeat([[2., 9.], [1., 3.]], mask.sum(1), axis=0)
        residual = features[mask] - predicted
        delta = np.vstack([correction, np.zeros((5, 2))])
        b = np.array([0.5, -1.])
        before = (residual ** 2).sum(0)
        after = ((residual - b * delta) ** 2).sum(0)
        np.testing.assert_allclose(before - after, 2 * b * zy - b ** 2 * zz)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_single_window_and_mask_controls(self):
        import torch

        class Dataset(list):
            num_region_per_sample = 4

        class VisibleMean:
            def eval(self):
                pass

            def get_input(self, batch):
                return batch

            def __call__(self, region_motif, mask):
                assert len(mask) >= 2
                return region_motif[~mask].view(len(mask), 2, -1).mean(1).repeat_interleave(2, 0)

            def before_loss(self, pred, batch):
                return {"masked": pred}, {"masked": batch["region_motif"][batch["mask"]]}

        ds = Dataset([dict(mask=torch.tensor([1, 0, 0, 1]),
                           region_motif=torch.arange(4.).view(4, 1).expand(4, 283))])
        w = collect(VisibleMean(), ds, "cpu", workers=0)
        self.assertEqual(w.n.tolist(), [2])
        self.assertEqual((w.max_spread, w.hidden_change, w.reverse_change), (0., 0., 0.))
        self.assertAlmostEqual(analyze(w, fit_baselines(w))["mse"]["model"], 2.25)
