"""Summarize logged GET losses across Lightning restarts, including partial epochs."""
import argparse
import csv
import io
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time


def read_losses(run):
    files = (run / "csv_logs").glob("lightning_logs/version_*/metrics.csv")
    points = {"train_loss": {}, "val_loss": {}}
    for path in sorted(files, key=lambda x: int(x.parent.name.split("_")[-1])):
        # Lightning may be appending a row or rewriting the header during validation.
        data = path.read_text()
        first_metric = True
        for row in csv.DictReader(io.StringIO(data[:data.rfind("\n") + 1])):
            for metric in points:
                if not row.get(metric):
                    continue
                epoch, step = int(row["epoch"]), int(row["step"])
                if first_metric:
                    # Resuming an older checkpoint abandons the previous run's
                    # later steps. Keep those only in the original CSV file.
                    for series in points.values():
                        for key in list(series):
                            if key > (epoch, step):
                                del series[key]
                    first_metric = False
                loss = float(row[metric])
                if not math.isfinite(loss):
                    raise ValueError(f"Non-finite {metric} at epoch {epoch + 1}, step {step} in {path}")
                points[metric][epoch, step] = loss
    return points


def report(points):
    train, val = points["train_loss"], points["val_loss"]
    epochs = sorted({epoch for epoch, _ in train.keys() | val.keys()})
    lines = ["epoch\tlast_logged_step\ttrain_samples\ttrain_mean\ttrain_median\ttrain_last5_mean"
             "\tval_checks\tval_first\tval_latest"]

    def fmt(value):
        return f"{value:.8g}" if value is not None else ""

    for epoch in epochs:
        steps = sorted(step for e, step in train.keys() | val.keys() if e == epoch)
        samples = [train[epoch, s] for s in steps if (epoch, s) in train]
        checks = [val[epoch, s] for s in steps if (epoch, s) in val]
        stats = ([statistics.fmean(samples), statistics.median(samples), statistics.fmean(samples[-5:])]
                 if samples else [None] * 3)
        lines.append("\t".join([str(epoch + 1), str(steps[-1]), str(len(samples)), *map(fmt, stats),
                                str(len(checks)), fmt(checks[0] if checks else None),
                                fmt(checks[-1] if checks else None)]))
    return "\n".join(lines) + "\n"


def refresh(run):
    points = read_losses(run)
    if not any(points.values()):
        return
    table = report(points)
    target = run / "loss-trend.tsv"
    if target.exists() and target.read_text() == table:
        return
    # Avoid overwriting a complete snapshot with a concurrent header rewrite.
    if target.exists() and len(target.read_text().splitlines()) > len(table.splitlines()):
        return
    with tempfile.NamedTemporaryFile("w", dir=run, delete=False) as out:
        out.write(table)
    Path(out.name).replace(target)
    print("Loss summary updated", table.splitlines()[-1], flush=True)
    for metric, series in points.items():
        values = [series[point] for point in sorted(series)]
        if len(values) >= 4 and values[-1] > values[-2] > values[-3] > values[-4]:
            print(f"Review {metric} after three consecutive increases: {values[-4:]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--watch", action="store_true", help="Refresh loss-trend.tsv once per minute")
    parser.add_argument("--save", action="store_true", help="Refresh loss-trend.tsv once")
    args = parser.parse_args()
    if not args.watch and not args.save:
        print(report(read_losses(args.run)), end="")
        return
    while True:
        try:
            refresh(args.run)
        except (OSError, ValueError, csv.Error) as exc:
            if not args.watch:
                raise
            print(f"Loss monitor warning: {exc}", file=sys.stderr, flush=True)
        if not args.watch:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
