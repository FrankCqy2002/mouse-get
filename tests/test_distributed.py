"""Exercise real process-group reductions without a GPU or private mouse data."""
from datetime import timedelta
import importlib.util
from pathlib import Path
import tempfile
import unittest


def check_rank(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from mouse_get.distributed import score_dataset

    class Probe:
        def get_input(self, batch):
            return batch

        def __call__(self, region_motif, mask):
            return region_motif[mask.bool()]

        def before_loss(self, output, batch):
            return {"masked": output * 0.25}, {"masked": output}

    class StandardizedProbe(Probe):
        @staticmethod
        def target_values(x):
            return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)

        def before_loss(self, output, batch):
            y = self.target_values(batch["region_motif"])[batch["mask"].bool()]
            return {"masked": torch.zeros_like(y)}, {"masked": y}

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        # Uneven numbers of windows per rank, masked rows per batch, and a singleton tail.
        ds = [{"mask": torch.tensor([1, i % 2]), "region_motif": torch.full((2, 283), float(i))}
              for i in range(5)]
        scores, mean = score_dataset(Probe(), ds, "cpu", 2, 0, rank, 2)
        single, expected = score_dataset(Probe(), ds, "cpu", 2, 0, 0, 1)
        if scores != single or not torch.equal(mean, expected) or scores["masked_regions"] != 7:
            raise AssertionError(f"Rank {rank} disagrees with single-process scoring")
        for item in ds:
            item["region_motif"][1] += 1.
            item["mask"][1] = 0
        scores, mean = score_dataset(StandardizedProbe(), ds, "cpu", 2, 0, rank, 2)
        if torch.count_nonzero(mean) or scores["mse"] != scores["mean_predictor_mse"]:
            raise AssertionError(f"Rank {rank} used input means for standardized scoring")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class DistributedTests(unittest.TestCase):
    def test_two_ranks_match_one(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(check_rank, args=((Path(folder) / "init").as_uri(),), nprocs=2, join=True)
