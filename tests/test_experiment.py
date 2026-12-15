"""Hydra composition, distributed coverage and held-out score accounting."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(os.getenv("MOUSE_GET_SHARED_PILOT"), "requires the shared pilot and pinned GET")
class ExperimentTests(unittest.TestCase):
    def test_composition_and_snapshot(self):
        from hydra.errors import ConfigCompositionException
        from mouse_get.experiment import compose_experiment, options
        from mouse_get.reference_run import execute
        from omegaconf import OmegaConf

        with self.assertRaises(ConfigCompositionException):
            compose_experiment(["machine.batch_sizes=99"])
        self.assertFalse(options(compose_experiment([])).fit)
        with tempfile.TemporaryDirectory() as temp:
            changes = ["experiment=pilot", "machine=distributed", "action=fit", f"output={temp}",
                       f"data.store={os.environ['MOUSE_GET_SHARED_PILOT']}"]
            config = compose_experiment(changes)
            args = options(config)
            args.experiment, args.overrides = config, changes
            with patch("mouse_get.reference_run.run_model") as run:
                execute(args)
            _, cfg, spec = run.call_args.args
            self.assertEqual((cfg.training.epochs, cfg.training.accumulate_grad_batches), (3, 4))
            self.assertEqual(spec["effective_batch_size"], 256)
            self.assertTrue(spec["training"]["fixed_eval_masks"])
            self.assertTrue(spec["training"]["normalize_target"])
            self.assertEqual(spec["training"]["mask_sampling"], "fixed_count")
            saved, = Path(temp).rglob("get.yaml")
            self.assertEqual(OmegaConf.load(saved).model.cfg.head_mask.out_features, 283)

    def test_fixed_masks_across_access_orders(self):
        from mouse_get.experiment import compose_experiment, options
        from mouse_get.io import read_tsv
        from mouse_get.reference_run import get_dataset, reference_config

        args = options(compose_experiment(["experiment=pilot", "data.loader=shared",
                                          f"data.store={os.environ['MOUSE_GET_SHARED_PILOT']}"]))
        keys = sorted(read_tsv(args.store / "contexts.tsv").zarr_key)
        cfg = reference_config(args, keys)
        train = get_dataset(args, cfg, "train")
        val = get_dataset(args, cfg, "val")
        self.assertIsNone(train.mask_seed)
        self.assertEqual(train[0]["mask"].sum(), 100)
        self.assertFalse(np.array_equal(train[0]["mask"], train[0]["mask"]))
        before = val[0]["mask"]
        self.assertEqual(before.sum(), 100)
        self.assertFalse(np.array_equal(before, val[1]["mask"]))
        np.testing.assert_array_equal(before, val[0]["mask"])
        args.score_splits = True
        self.assertIsNotNone(get_dataset(args, cfg, "train").mask_seed)
        np.testing.assert_array_equal(before, get_dataset(args, cfg, "val")[0]["mask"])

    def test_split_scorer_keeps_tail_and_fits_mean_only_on_train(self):
        import torch
        from mouse_get.distributed import score_dataset, shard

        class Zero:
            def get_input(self, batch):
                return batch

            def __call__(self, region_motif, mask):
                return region_motif[mask.bool()]

            def before_loss(self, tensor, inputs):
                return {"masked": torch.zeros_like(tensor)}, {"masked": tensor}

        for size in (3, 64, 14893, 25197, 245543):
            self.assertEqual(sorted(i for rank in range(4) for i in shard(size, rank, 4)), list(range(size)))
        items = [dict(mask=torch.tensor([1, 0]), region_motif=torch.full((2, 283), v))
                 for v in (1., 2., 3.)]
        train, mean = score_dataset(Zero(), items, "cpu", 2, 0, 0, 1)
        self.assertEqual(train["masked_regions"], 3)
        self.assertAlmostEqual(train["mse"], 14 / 3)
        self.assertAlmostEqual(train["mean_predictor_mse"], 2 / 3)
        test, _ = score_dataset(Zero(), items[-1:], "cpu", 2, 0, 0, 1, mean)
        self.assertAlmostEqual(test["mean_predictor_mse"], 1)


class ConfigTests(unittest.TestCase):
    def test_presets_use_the_same_data_and_distinct_names(self):
        from mouse_get.experiment import compose_experiment, options

        runs = [options(compose_experiment([f"experiment={name}"]))
                for name in ("pretrain", "single_pilot", "pilot")]
        self.assertEqual([r.epochs for r in runs], [None, 10, 3])
        self.assertEqual(len({r.name for r in runs}), 3)
        self.assertEqual(len({r.store for r in runs}), 1)
        self.assertFalse(any(r.fit or r.evaluate_checkpoint for r in runs))
        self.assertTrue(runs[-1].fixed_eval_masks)
        self.assertFalse(runs[1].fixed_eval_masks)
        self.assertTrue(all(r.normalize_target and r.mask_sampling == "fixed_count" for r in runs))
        ft = options(compose_experiment(["experiment=finetune"]))
        self.assertIsNone(ft.normalize_target)
        self.assertIsNone(ft.mask_sampling)

    def test_preserve_outer_context_and_reject_unsafe_choices(self):
        from hydra import compose, initialize_config_module
        from mouse_get.configuration import isolated_hydra
        from mouse_get.experiment import compose_experiment, options

        with isolated_hydra(), initialize_config_module(config_module="mouse_get.conf", version_base="1.3"):
            self.assertEqual(compose_experiment(["machine=distributed"]).machine.devices, 4)
            self.assertEqual(compose(config_name="config").machine.devices, 1)
        for changes in (["action=score_splits"], ["action=fit", "checkpoint=best.ckpt"],
                        ["experiment.mask_sampling=random"], ["experiment.normalize_target=1"],
                        ["machine.devices=0"], ["name=../escape"], ["data.contexts=[]"]):
            with self.subTest(overrides=changes), self.assertRaises(ValueError):
                options(compose_experiment(changes))
