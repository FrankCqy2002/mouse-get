import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("MOUSE_GET_REFERENCE_PILOT"), "requires the prepared GET Zarr pilot")
class ReferenceWindowsTest(unittest.TestCase):
    def test_atlas_schedule_counts_optimizer_updates(self):
        import torch
        from mouse_get.reference_run import atlas_optimizer, reference_config

        class TinyRegionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.region_embed = torch.nn.Linear(2, 2)
                self.head = torch.nn.Linear(2, 2)

            def no_weight_decay(self):
                return set()

        for stage in ("pretrain", "finetune"):
            args = SimpleNamespace(stage=stage, store=Path("."), name="test", output=Path("."),
                                   seed=None, batch_size=8, quantitative=False, fp16=False, epochs=None)
            cfg = reference_config(args, ["sample"])
            optimizers, schedulers = atlas_optimizer(TinyRegionModel(), cfg, n_windows=265)
            scheduler = schedulers[0]["scheduler"]
            factor = scheduler.lr_lambdas[0]
            self.assertEqual(factor(0), 0)
            self.assertEqual(factor(2 * cfg.training.warmup_epochs - 1), 1)
            self.assertAlmostEqual(factor(cfg.training.schedule_epochs * 2), cfg.optimizer.min_lr / cfg.optimizer.lr,
                                   delta=0.0001)
            scales = {group["lr_scale"] for group in optimizers[0].param_groups}
            self.assertEqual(scales, {1.0} if stage == "pretrain" else {1.0, 0.75 ** 13})

    def test_both_stages_match_upstream_loader(self):
        import zarr
        from get_model.config.config import load_config
        from get_model.dataset.zarr_dataset import RegionMotifDataset
        from mouse_get.reference_run import ATLAS_ARGS, get_dataset, reference_config

        pilot = Path(os.environ["MOUSE_GET_REFERENCE_PILOT"])
        for stage, store, yaml in [("pretrain", "mm10-reference", "pretrain_tutorial"),
                                   ("finetune", "mm10-expression", "finetune_tutorial_pbmc")]:
            with self.subTest(stage=stage):
                args = SimpleNamespace(stage=stage, store=pilot / store, name="test", output=pilot,
                                       val_chrom="chr10", test_chrom="chr11", seed=None, batch_size=None,
                                       quantitative=False, fp16=False, epochs=None)
                path = str(args.store / "regions.zarr")
                keys = sorted(zarr.open_group(path, mode="r")["atpm"].array_keys())
                cfg = reference_config(args, keys)
                original = load_config(yaml)
                record = ATLAS_ARGS[stage]
                human = record["args"]
                self.assertEqual(cfg.optimizer.lr, human["lr"])
                self.assertEqual(list(cfg.optimizer.opt_betas), human["opt_betas"])
                self.assertEqual(args.seed, human["seed"])
                self.assertEqual(cfg.machine.batch_size, original.machine.batch_size)
                self.assertEqual(cfg.training.accumulate_grad_batches * cfg.machine.batch_size,
                                 human["batch_size"] * human["world_size"])
                self.assertEqual(cfg.dataset.sampling_step, original.dataset.sampling_step)
                self.assertEqual(cfg.dataset.num_region_per_sample, original.dataset.num_region_per_sample)
                self.assertEqual(cfg.training.schedule_epochs, human["epochs"])
                self.assertEqual(cfg.training.epochs,
                                 record["saved_epoch"] + 1 if stage == "pretrain" else human["epochs"])
                self.assertEqual(cfg.training.warmup_epochs, human["warmup_epochs"])
                original.dataset.zarr_path = path
                original.dataset.celltypes = ",".join(keys)
                original.dataset.leave_out_chromosomes = None
                original.dataset.mask_ratio = 0.5 if stage == "pretrain" else 0.0
                original.dataset.quantitative_atac = False
                for split in ("train", "val", "test"):
                    np.random.seed(args.seed)
                    direct = RegionMotifDataset(**original.dataset, is_train=split == "train")
                    mouse = get_dataset(args, cfg, split)
                    expected = []
                    for key, start, stop in direct.sample_indices:
                        chrom = direct.region_motifs[key].peaks.Chromosome.iloc[start:stop].unique()
                        if len(chrom) == 1:
                            fold = {"chr10": "val", "chr11": "test"}.get(chrom[0], "train")
                            if fold == split:
                                expected.append((key, start, stop))
                    self.assertEqual(mouse.sample_indices, expected)
                    for key, rm in direct.region_motifs.items():
                        with np.errstate(invalid="ignore"):
                            values = rm.normalized_data.copy()
                        values[:, (rm.data == 0).all(axis=0)] = 0
                        np.testing.assert_array_equal(mouse.region_motifs[key].normalized_data, values)
