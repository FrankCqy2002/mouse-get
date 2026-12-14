from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.pilot_loss import read_losses, refresh, report


class LossTests(unittest.TestCase):
    def test_combines_restarts_and_reports_validation_separately(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            for version, lines in [
                (0, "0,24,1.2,\n0,49,1.0,\n0,49,,0.8\n"),
                (1, "0,49,0.8,\n1,74,0.5,\n1,99,,0.7\n1,149,,0.6\n1,174,0."),
            ]:
                folder = run / f"csv_logs/lightning_logs/version_{version}"
                folder.mkdir(parents=True)
                (folder / "metrics.csv").write_text("epoch,step,train_loss,val_loss\n" + lines)
            table = report(read_losses(run))
            self.assertEqual(table.splitlines()[1], "1\t49\t2\t1\t1\t1\t1\t0.8\t0.8")
            self.assertEqual(table.splitlines()[2], "2\t149\t1\t0.5\t0.5\t0.5\t2\t0.7\t0.6")
            refresh(run)
            self.assertEqual((run / "loss-trend.tsv").read_text(), table)

    def test_rejects_nonfinite_loss(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            root = run / "csv_logs/lightning_logs/version_0"
            root.mkdir(parents=True)
            (root / "metrics.csv").write_text("epoch,step,val_loss\n1,480,nan\n")
            with self.assertRaisesRegex(ValueError, "Non-finite val_loss"):
                read_losses(run)

    def test_partial_replay_excludes_previous_end_of_epoch(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            for version, lines in [
                (0, "1,1439,,0.00251\n1,1874,0.0024,\n1,1919,,0.00271\n"),
                (1, "1,1449,0.0023,\n"),
            ]:
                folder = run / f"csv_logs/lightning_logs/version_{version}"
                folder.mkdir(parents=True)
                (folder / "metrics.csv").write_text("epoch,step,train_loss,val_loss\n" + lines)
            points = read_losses(run)
            self.assertEqual(points["val_loss"], {(1, 1439): 0.00251})
            self.assertEqual(points["train_loss"], {(1, 1449): 0.0023})
