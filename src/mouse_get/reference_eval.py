"""Held-out chromosome metrics for the reference GET heads."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .io import staged_directory, write_tsv


def evaluate(model, ds, args, batch_size):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    pretrain = args.stage == "pretrain"
    sums = defaultdict(lambda: np.zeros(283, dtype=np.float64))
    nmasked = defaultdict(int)
    promoters = {}
    np.random.seed(args.seed)
    with torch.inference_mode():
        for start in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
            n = len(items)
            # The original pretraining head squeezes the batch axis for a singleton.
            batch = torch.utils.data.default_collate(items if n > 1 else items + items)
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            output = model(**model.get_input(inputs))
            if pretrain:
                pred, obs = model.before_loss(output, inputs)
                errors = (pred["masked"] - obs["masked"]).square().cpu().numpy()
                offset = 0
                for item in items:
                    count = int(item["mask"].sum())
                    sums[item["celltype"]] += errors[offset:offset + count].sum(axis=0, dtype=np.float64)
                    nmasked[item["celltype"]] += count
                    offset += count
            else:
                pred = output[:n].cpu().numpy()
                for i, item in enumerate(items):
                    for row, strand in np.argwhere(item["mask"]):
                        lo, hi = item["peak_coord"][row]
                        key = (item["celltype"], item["chromosome"], lo, hi, "+-"[strand])
                        value = float(item["exp_label"][row, strand])
                        record = promoters.setdefault(key, [0., 0, value])
                        record[0] += float(pred[i, row, strand])
                        record[1] += 1
    destination = args.output / "mouse-get" / args.name / "held-out"
    with staged_directory(destination) as out:
        if pretrain:
            motifs = ds.motif_names if hasattr(ds, "motif_names") else next(iter(ds.region_motifs.values())).motif_names.tolist()
            names = list(motifs) + ["accessibility"]
            rows = [(key, name, nmasked[key], score / nmasked[key])
                    for key in sums if nmasked[key] for name, score in zip(names, sums[key])]
            write_tsv(pd.DataFrame(rows, columns=["context", "feature", "masked_regions", "mse"]),
                      out / "reconstruction.tsv")
        else:
            rows = [(*key, pred_sum / count, observed, count)
                    for key, (pred_sum, count, observed) in promoters.items()]
            cols = ["context", "chrom", "start", "end", "strand", "predicted", "observed", "windows"]
            table = pd.DataFrame(rows, columns=cols)
            if table.empty:
                raise ValueError("No observed promoters in these test windows")
            write_tsv(table, out / "promoters.tsv")
            rows = []
            for key, group in table.groupby("context"):
                y, yhat = group.observed, group.predicted
                residual = ((y - yhat) ** 2).sum()
                variance = ((y - y.mean()) ** 2).sum()
                rows.append((key, len(group), y.corr(yhat), y.corr(yhat, method="spearman"),
                             1 - residual / variance if variance else np.nan))
            write_tsv(pd.DataFrame(rows, columns=["context", "promoter_strands", "pearson", "spearman", "r2"]),
                      out / "metrics.tsv")
    print(destination)
