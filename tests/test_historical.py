"""Parity checks for the GET pretraining objective, independently of model fitting."""
import os
import unittest

import numpy as np

from mouse_get.masking import fixed_count_mask


class HistoricalObjectiveTests(unittest.TestCase):
    def test_historical_shuffle(self):
        for length, ratio in [(200, 0.5), (17, 0.37)]:
            count = int(length * ratio)
            rng = np.random.RandomState(32)
            original = np.random.RandomState(32)
            for _ in range(8):
                mask = fixed_count_mask(length, ratio, rng)
                expected = np.hstack([np.zeros(length - count), np.ones(count)])
                original.shuffle(expected)
                np.testing.assert_array_equal(mask, expected)
                self.assertEqual(mask.sum(), count)

    def test_legacy_checkpoints_require_explicit_replay(self):
        from mouse_get.configuration import check_objective
        from mouse_get.reference_run import check_resume_settings

        old = dict(stage="pretrain", training={"epochs": 3, "schedule_epochs": 1600})
        replay = dict(old, training=dict(old["training"], normalize_target=False, mask_sampling="bernoulli"))
        check_objective(old, replay)
        check_resume_settings(old, replay, 3)
        for changed in [dict(normalize_target=True), dict(mask_sampling="fixed_count")]:
            new = dict(replay, training={**replay["training"], **changed})
            check_resume_settings(new, new, 3)
            for previous, current in [(old, new), (new, replay)]:
                with self.assertRaisesRegex(ValueError, "objective"):
                    check_objective(previous, current)
                with self.assertRaisesRegex(ValueError, "objective"):
                    check_resume_settings(previous, current, 3)


@unittest.skipUnless(os.getenv("MOUSE_GET_SHARED_PILOT"), "requires the shared fixture and pinned GET")
class HistoricalIntegrationTests(unittest.TestCase):
    def setUp(self):
        from mouse_get.configuration import compose_experiment, options, reference_config
        from mouse_get.reference_data import resolve_inputs

        self.overrides = ["experiment=pilot", f"data.store={os.environ['MOUSE_GET_SHARED_PILOT']}"]
        self.args = options(compose_experiment(self.overrides))
        self.keys, _ = resolve_inputs(self.args)
        self.cfg = reference_config(self.args, self.keys)

    def test_target_math_and_loss(self):
        import torch
        from hydra.utils import instantiate

        model = instantiate(self.cfg.model)
        x = torch.arange(200, dtype=torch.float32).reshape(1, 200, 1).expand(2, 200, 283).clone()
        x[1] = 4 * x[1] + 17
        x[:, :, -1] = 1
        x[:, :, -2] = 0
        x[:, :, 0] *= 1e-8
        original = x.clone()
        x.requires_grad_()
        mask = torch.zeros(2, 200, dtype=torch.bool)
        mask[0, :100] = True
        mask[1, 1::2] = True
        batch = dict(region_motif=x, mask=mask)
        inputs = model.get_input(batch)
        self.assertIs(inputs["region_motif"], x)
        predictions = torch.zeros(200, 283, requires_grad=True)
        pred, obs = model.before_loss((predictions, x, inputs["mask"]), batch)
        values = original.double().numpy()
        expected = (values - values.mean(axis=1, keepdims=True)) / (
            values.std(axis=1, ddof=1, keepdims=True) + 1e-6)
        expected = expected[mask.numpy()]
        np.testing.assert_allclose(obs["masked"].numpy(), expected, atol=1e-6)
        self.assertEqual(torch.count_nonzero(obs["masked"][:, -2:]), 0)
        self.assertTrue(torch.equal(x, original))
        self.assertFalse(obs["masked"].requires_grad)
        loss = model.after_loss(model.loss(pred, obs))
        self.assertTrue(loss.requires_grad)
        self.assertAlmostEqual(loss.item(), float((expected ** 2).mean()), places=6)

    def test_frozen_scoring_targets_and_legacy_replay(self):
        import torch
        from hydra.utils import instantiate
        from mouse_get.configuration import compose_experiment, options, reference_config
        from mouse_get.diagnose import analyze, collect, fit_baselines
        from mouse_get.distributed import score_dataset
        from mouse_get.reference_data import get_dataset, resolve_inputs

        ds = get_dataset(self.args, self.cfg, "val")
        ds.sample_indices = ds.sample_indices[:3]
        features = torch.stack([torch.from_numpy(ds[i]["region_motif"]) for i in range(3)])
        masks = torch.stack([torch.from_numpy(ds[i]["mask"]) for i in range(3)]).bool()
        self.assertEqual(masks.sum(1).tolist(), [100] * 3)
        model = instantiate(self.cfg.model).eval()
        scores, mean = score_dataset(model, ds, "cpu", 2, 0, 0, 1)
        targets = model.target_values(features)
        expected_mean = targets.double().mean((0, 1))
        torch.testing.assert_close(mean, expected_mean)
        self.assertEqual(scores["masked_regions"], 300)
        expected_mse = (targets[masks].double() - expected_mean).square().mean()
        self.assertAlmostEqual(scores["mean_predictor_mse"], expected_mse.item(), places=7)
        windows = collect(model, ds, "cpu", batch_size=2, workers=0)
        diagnostic = analyze(windows, fit_baselines(windows))["mse"]
        self.assertNotIn("visible_mean", diagnostic)
        self.assertAlmostEqual(diagnostic["model"], scores["mse"])
        self.assertAlmostEqual(diagnostic["train_mean"], scores["mean_predictor_mse"])

        args = options(compose_experiment(self.overrides + [
            "experiment.normalize_target=false", "experiment.mask_sampling=bernoulli"]))
        keys, _ = resolve_inputs(args)
        cfg = reference_config(args, keys)
        legacy = get_dataset(args, cfg, "val")
        np.testing.assert_array_equal(legacy[0]["mask"], np.random.default_rng((0, 1, 0)).random(200) < 0.5)
        raw = instantiate(cfg.model).eval()
        raw.load_state_dict(model.state_dict(), strict=True)
        batch = dict(region_motif=features, mask=masks)
        with torch.inference_mode():
            output = raw(**raw.get_input(batch))
            pred, obs = raw.before_loss(output, batch)
            torch.testing.assert_close(obs["masked"], features[masks])
            torch.testing.assert_close(pred["masked"], model(**model.get_input(batch))[0], rtol=0, atol=0)
