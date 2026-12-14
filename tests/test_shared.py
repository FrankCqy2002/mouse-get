import logging
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mouse_get.shared import SharedPretrainDataset, shared_axes, window_starts


class WindowTests(unittest.TestCase):
    def test_later_pretrain_stop_preserves_all_other_settings(self):
        from mouse_get.reference_run import check_resume_settings
        original = dict(stage="pretrain", contexts=["a", "b"], training=dict(
            epochs=2, schedule_epochs=1600, warmup_epochs=40))
        extended = dict(original, training=dict(original["training"], epochs=10))
        check_resume_settings(original, original, None)
        check_resume_settings(original, extended, 10)
        for spec, epochs in [
            (extended, None),
            (dict(extended, contexts=["a"]), 10),
            (dict(extended, training=dict(extended["training"], warmup_epochs=5)), 10),
            (dict(extended, training=dict(extended["training"], schedule_epochs=10)), 10),
            (dict(extended, training=dict(extended["training"], epochs=1)), 1),
            (dict(extended, training=dict(extended["training"], epochs=1601)), 1601),
        ]:
            with self.assertRaisesRegex(ValueError, "Resume checkpoint"):
                check_resume_settings(original, spec, epochs)
        self.assertEqual(original["training"]["epochs"], 2)

    def test_cached_counts_check_order_length_and_mask(self):
        import pandas as pd
        from mouse_get.reference import AuditedCounts
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            peaks = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 501], "end": [501, 1002]})
            peaks.to_csv(folder / "peak-prevalence.tsv.gz", sep="\t", index=False)
            (folder / "profiles.tsv").write_text(
                "context_id\tkey\tref\tin_peak_insertions\nctx\tmm10_test\tprofile\t10\n")
            np.savez(folder / "peak-presence.npz", n_peaks=2, profile=["profile"],
                     present=np.array([[1]], dtype=np.uint8))
            (folder / "counts").mkdir()
            path = folder / "counts/mm10_test.npy"
            np.save(path, [10, 0])
            stores = pd.Series(["/data/test"])
            audited = AuditedCounts(folder, peaks)
            np.testing.assert_array_equal(audited.read("ctx", stores), [10, 0])
            with self.assertRaisesRegex(ValueError, "ordered joint BED"):
                AuditedCounts(folder, peaks.iloc[::-1].reset_index(drop=True))
            np.save(path, [10, 0, 0])
            with self.assertRaisesRegex(ValueError, "Invalid cached counts"):
                audited.read("ctx", stores)
            np.save(path, [0, 10])
            with self.assertRaisesRegex(ValueError, "mask mismatch"):
                audited.read("ctx", stores)

    def test_inclusive_next_boundary_and_no_chromosome_crossing(self):
        class Fixed:
            def randint(self, low, high, n):
                return np.zeros(n, dtype=int)

        coords = np.array([[0, 0, 501], [0, 501, 1002], [0, 4999499, 5000000],
                           [1, 0, 501], [1, 501, 1002], [1, 4999500, 5000001]])
        # The upstream lookahead for start 1 has span zero. Its two included
        # peaks are both on chr1. Start 3 exceeds the 5 Mb boundary by 1 bp.
        np.testing.assert_array_equal(window_starts(coords, Fixed(), 2, 1), [0, 1])
        np.testing.assert_array_equal(window_starts(coords, Fixed(), 3, 1), [0])

    def test_fast_parallel_score_path(self):
        import pandas as pd
        import pysam
        from mouse_get.reference import parallel_scores, write_scores
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hits.bed"
            path.write_text("chr1\t0\t10\tA\t1.3\t+\tp\t1\n"
                            "chr1\t9\t12\tB\t4.2\t-\tp\t3\n"
                            "chr1\t10\t20\tA\t8.1\t+\tp\t1\n"
                            "chr1\t60\t61\tA\t1.5\t-\tp\t1\n")
            tabix = pysam.tabix_index(str(path), preset="bed")
            peaks = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [0, 10, 60], "end": [10, 20, 70]})
            expected = np.empty((3, 2), dtype="f4")
            got = np.empty_like(expected)
            write_scores(tabix, peaks, ["A", "B"], expected)
            parallel_scores(tabix, peaks, ["A", "B"], got, 2)
            np.testing.assert_array_equal(expected, got)


@unittest.skipUnless(os.getenv("MOUSE_GET_SHARED_PILOT"), "requires the shared pilot and pinned GET")
class PilotParityTests(unittest.TestCase):
    def test_last_checkpoint_advances_when_validation_worsens(self):
        from unittest.mock import patch
        import lightning as L
        from lightning.pytorch.callbacks import ModelCheckpoint
        import torch
        from mouse_get.reference_run import mouse_trainer

        class Probe(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))
                self.seen = []

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.0)

            def training_step(self, batch, batch_idx):
                self.seen.append((self.current_epoch, self.global_step))
                return self.weight.square()

            def validation_step(self, batch, batch_idx):
                self.log("val_loss", float(self.global_step))

        def make_trainer(tmp, epochs):
            best = ModelCheckpoint(dirpath=tmp, monitor="val_loss", filename="best", save_last=True)
            trainer = L.Trainer(
                accelerator="cpu", devices=1, callbacks=[best], logger=False,
                max_epochs=epochs, val_check_interval=0.5, num_sanity_val_steps=0,
                enable_progress_bar=False, enable_model_summary=False,
            )
            with patch("get_model.utils.setup_trainer", return_value=trainer):
                return mouse_trainer(None)

        with tempfile.TemporaryDirectory() as tmp:
            loader = torch.utils.data.DataLoader(torch.ones(2, 1))
            make_trainer(tmp, 2).fit(Probe(), loader, loader)
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("*.ckpt")), ["best.ckpt", "last.ckpt"])
            first = torch.load(Path(tmp) / "best.ckpt", weights_only=False)
            last = torch.load(Path(tmp) / "last.ckpt", weights_only=False)
            self.assertEqual(first["global_step"], 1)
            self.assertEqual((last["epoch"], last["global_step"]), (1, 4))
            resumed = Probe()
            make_trainer(tmp, 3).fit(resumed, loader, loader, ckpt_path=str(Path(tmp) / "last.ckpt"),
                                     weights_only=False)
            self.assertEqual(resumed.seen, [(2, 4), (2, 5)])
            self.assertEqual(torch.load(Path(tmp) / "last.ckpt", weights_only=False)["global_step"], 6)
            self.assertEqual(torch.load(Path(tmp) / "best.ckpt", weights_only=False)["global_step"], 1)

    def test_trusted_resume_restores_config_and_state(self):
        from unittest.mock import patch
        from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO
        from omegaconf import OmegaConf
        from mouse_get.reference_run import resume_training

        with tempfile.TemporaryDirectory() as tmp, patch("get_model.utils.setup_trainer") as setup:
            path = str(Path(tmp) / "last.ckpt")
            setup.return_value.checkpoint_callback.dirpath = tmp
            cfg = OmegaConf.create({"finetune": {"resume_ckpt": path}})
            saved = {"hyper_parameters": {"cfg": cfg}, "global_step": 1920,
                     "optimizer_states": [{"state": {}}], "lr_schedulers": [{"last_epoch": 1920}]}
            io = TorchCheckpointIO()
            io.save_checkpoint(saved, path)
            trainer = resume_training(cfg, "model", "dm")
            setup.assert_called_once_with(cfg)
            trainer.fit.assert_called_once_with("model", datamodule="dm", ckpt_path=path, weights_only=False)
            options = trainer.fit.call_args.kwargs
            actual = io.load_checkpoint(options["ckpt_path"], weights_only=options["weights_only"])
            self.assertEqual(actual, saved)

    def test_standalone_shared_store(self):
        import json
        import shutil
        import zarr

        full = Path(os.environ["MOUSE_GET_SHARED_PILOT"])
        source = zarr.open_group(str(full / "regions.zarr"), mode="r")
        with tempfile.TemporaryDirectory() as temp:
            store = Path(temp)
            for name in ("contexts.tsv", "provenance.json"):
                shutil.copyfile(full / name, store / name)
            shutil.copytree(full / "shared", store / "shared")
            n = source["data"].shape[0]
            names, keys, chromosomes = shared_axes(store, n)
            self.assertEqual(names, source["motif_names"][:].tolist())
            self.assertEqual(keys, sorted(source["atpm"].array_keys()))
            self.assertEqual(chromosomes, {x.split(":")[0] for x in source["peak_names"][:]})
            with self.assertRaisesRegex(ValueError, "Invalid shared"):
                shared_axes(store, n + 1)
            path = store / "shared/manifest.json"
            meta = json.loads(path.read_text())
            meta["offsets"][1] += 1
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "accessibility counts"):
                shared_axes(store, n)

    def test_one_pretraining_pool_without_source_flags(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from mouse_get.io import read_tsv
        from mouse_get.reference_run import get_dataset, main

        store = Path(os.environ["MOUSE_GET_SHARED_PILOT"])
        profiles = read_tsv(store / "contexts.tsv")
        self.assertEqual(set(profiles.cohort), {"aging", "development"})
        argv = ["reference_run", "--stage", "pretrain", "--store", str(store), "--forward"]
        with patch("sys.argv", argv), patch("mouse_get.reference_run.run_model") as run, redirect_stdout(StringIO()):
            main()
        run.assert_called_once()
        args, cfg, spec = run.call_args.args
        self.assertEqual(spec["contexts"], sorted(profiles.zarr_key))
        self.assertEqual(spec["aging_mode"], "collapsed")
        self.assertEqual(spec["training"]["epochs"], 800)
        ds = get_dataset(args, cfg, "train")
        self.assertEqual({key for key, _, _ in ds.sample_indices}, set(profiles.zarr_key))

    def test_distributed_batch_and_step_counts(self):
        from mouse_get.reference_run import reference_config, microbatches_per_rank

        for devices, batch, accum, updates in [(1, 8, 32, 960), (4, 16, 4, 959),
                                               (8, 16, 2, 959), (16, 16, 1, 959)]:
            args = SimpleNamespace(stage="pretrain", store=Path("."), name="test", output=Path("."),
                                   seed=None, batch_size=batch, devices=devices, workers=2,
                                   quantitative=False, fp16=False, epochs=None)
            cfg = reference_config(args, ["sample"])
            self.assertEqual(cfg.training.accumulate_grad_batches, accum)
            self.assertEqual(microbatches_per_rank(245543, cfg), ((245543+devices-1)//devices)//batch)
            self.assertEqual((microbatches_per_rank(245543, cfg)+accum-1)//accum, updates)
        args.devices = 3
        with self.assertRaises(ValueError):
            reference_config(args, ["sample"])

    def test_full_pilot_matches_pinned_loader(self):
        import zarr
        from mouse_get.reference_run import get_dataset, reference_config
        store = Path(os.environ["MOUSE_GET_SHARED_PILOT"])
        keys = sorted(zarr.open_group(str(store / "regions.zarr"), mode="r")["atpm"].array_keys())
        args = SimpleNamespace(stage="pretrain", store=store, name="parity", output=store, seed=None,
                               batch_size=None, epochs=2, quantitative=False, fp16=False,
                               val_chrom="chr10", test_chrom="chr11")
        cfg = reference_config(args, keys)
        self.assertEqual(cfg.dataset.mask_ratio, 0.5)
        previous = logging.root.manager.disable
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, previous)
        for split in ("train", "val", "test"):
            args.loader = "upstream"
            expected = get_dataset(args, cfg, split)
            actual = SharedPretrainDataset(args, cfg, split)
            self.assertEqual(expected.sample_indices, actual.sample_indices)
            restored = pickle.loads(pickle.dumps(actual))
            self.assertIsInstance(restored.motifs, np.memmap)
            for mode in (False, True):
                expected.quantitative_atac = restored.quantitative_atac = mode
                for i in range(len(expected)):
                    np.random.seed(i)
                    want = expected[i]
                    np.random.seed(i)
                    got = restored[i]
                    self.assertEqual(got.keys(), want.keys())
                    for key in got:
                        np.testing.assert_array_equal(got[key], want[key], err_msg=f"{split} {i} {key}")
            del expected, actual, restored
