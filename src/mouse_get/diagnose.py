"""Frozen GET reconstruction controls on training chromosomes and chr10 only."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import write_json


@dataclass
class Windows:
    n: np.ndarray
    visible: np.ndarray
    hidden: np.ndarray
    pred: np.ndarray
    target_squares: np.ndarray
    error_squares: np.ndarray
    length: int
    max_spread: float
    reverse_change: float
    hidden_change: float
    standardized_mean: np.ndarray | None = None

    def average(self, x):
        return np.average(x, axis=0, weights=self.n)

    def floor(self):
        # Irreducible within-window variance for ANY one-vector-per-window predictor.
        return self.target_squares / self.n.sum() - self.average(self.hidden ** 2)

    def score(self, x):
        return self.floor() + self.average((self.hidden - x) ** 2)


def fit_baselines(train):
    """Fit each target feature to its own visible mean using training statistics only."""
    n = train.n[:, None]
    mu = train.standardized_mean
    if mu is None:
        mu = np.mean((n * train.hidden + (train.length - n) * train.visible) / train.length, axis=0)
    x, y = train.average(train.visible), train.average(train.hidden)
    var = train.average((train.visible - x) ** 2)
    cov = train.average((train.visible - x) * (train.hidden - y))
    slope = np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-15)
    return mu, x, y, slope, train.average(train.pred) - y


def permutation(n, seed):
    """Swap contexts between windows with the same mask count, leaving singletons intact."""
    rng = np.random.default_rng(seed)
    donor = np.arange(len(n))
    for count in np.unique(n):
        group = rng.permutation(np.flatnonzero(n == count))
        donor[group] = np.roll(group, 1)
    return donor


def analyze(w, baselines, seed=0):
    mu, x, y, slope, bias = baselines
    donor = permutation(w.n, seed)
    mse = w.error_squares / w.n.sum()
    if w.max_spread > 1e-5 or not np.allclose(mse, w.score(w.pred), atol=1e-8, rtol=1e-5):
        raise ValueError("Predictions vary by masked row. The common-vector controls do not apply.")
    scores = dict(model=mse, train_mean=w.score(mu),
                  linear_visible=w.score(y + slope * (w.visible - x)),
                  shuffled_context=w.score(w.pred[donor]), hidden_mean_floor=w.floor(),
                  train_bias_corrected=w.score(w.pred - bias))
    # Full-window standardization uses hidden values. A visible baseline must never see them.
    if w.standardized_mean is None:
        scores["visible_mean"] = w.score(w.visible)
    metrics = {k: float(v.mean()) for k, v in scores.items()}
    out = dict(windows=len(w.n), masked=int(w.n.sum()), max_masked_difference=w.max_spread,
               reverse_max_difference=w.reverse_change, replace_masked_max_difference=w.hidden_change,
               contexts_swapped=int((donor != np.arange(len(donor))).sum()), mse=metrics,
               motif_mse={k: float(v[:-1].mean()) for k, v in scores.items()},
               accessibility_mse=float(mse[-1]),
               model_wins_over_mean_motifs=int((mse[:-1] < scores["train_mean"][:-1]).sum()),
               between_window_prediction_variance=float(w.average((w.pred - w.average(w.pred)) ** 2).mean()),
               between_window_target_variance=float(w.average((w.hidden - w.average(w.hidden)) ** 2).mean()))
    return out


def collect(model, ds, device, batch_size=16, workers=2):
    """Measure the actual forward pass and its targets, retaining only window summaries."""
    import torch

    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers)
    summaries = []
    totals = torch.zeros((3, 283), dtype=torch.float64, device=device)
    standardized = hasattr(model, "target_values")
    spread = torch.zeros((), device=device)
    length = ds.num_region_per_sample

    def predict(features, mask):
        if len(mask) == 1:
            # GET squeezes the singleton batch axis.
            p, t = predict(features.expand(2, -1, -1), mask.expand(2, -1))
            return p.chunk(2)[0], t.chunk(2)[0]
        inputs = dict(region_motif=features, mask=mask)
        pred, target = model.before_loss(model(**model.get_input(inputs)), inputs)
        return pred["masked"], target["masked"]

    model.eval()
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            features = batch["region_motif"].to(device)
            mask = batch["mask"].to(device).bool()
            pred, target = predict(features, mask)
            targets = model.target_values(features) if standardized else features
            if i == 0:
                if not torch.equal(target, targets[mask]):
                    raise ValueError("Targets differ from the configured masked rows")
                reversed_pred, _ = predict(features.flip(1), mask.flip(1))
                # Reverse the masked rows within each batch member back to their original order.
                sizes = mask.sum(1).tolist()
                aligned = torch.cat([p.flip(0) for p in reversed_pred.split(sizes)])
                reverse = (aligned - pred).abs().max().item()
                perturbed = features.masked_fill(mask.unsqueeze(2), 0.314)
                hidden = (predict(perturbed, mask)[0] - pred).abs().max().item()
            n = mask.sum(1)
            first = pred[n.cumsum(0) - n]
            reference = torch.repeat_interleave(first, n, dim=0, output_size=pred.shape[0])
            spread = torch.maximum(spread, (pred - reference).abs().max())
            totals[0] += target.square().sum(0, dtype=torch.float64)
            totals[1] += (pred - target).square().sum(0, dtype=torch.float64)
            if standardized:
                totals[2] += targets.sum((0, 1), dtype=torch.float64)
            visible = (features * (~mask).unsqueeze(-1)).sum(1, dtype=torch.float64) / (length - n[:, None])
            masked = (targets * mask.unsqueeze(-1)).sum(1, dtype=torch.float64) / n[:, None]
            summaries.append(torch.cat([n[:, None], visible, masked, first], dim=1).cpu().numpy())
            if (i + 1) % 2000 == 0:
                print("Evaluated", i + 1, "of", len(loader), "batches", flush=True)
    values = np.concatenate(summaries)
    if len(values) != len(ds) or not np.isfinite(values).all():
        raise ValueError("Invalid or incomplete reconstruction summaries")
    counts, visible, masked, first = np.split(values, [1, 284, 567], axis=1)
    squares, errors, target_sum = totals.cpu().numpy()
    return Windows(counts[:, 0].astype(np.int64), visible, masked, first, squares, errors,
                   length, spread.item(), reverse, hidden,
                   target_sum / (len(ds) * length) if standardized else None)


def bias_audit(train, val):
    """Separate feature offsets from remaining errors. Only training offsets correct predictions."""
    def decompose(w):
        bias = w.average(w.pred - w.hidden)
        raw = w.error_squares / w.n.sum()
        if w.max_spread > 1e-5 or not np.allclose(raw, w.score(w.pred), atol=1e-8, rtol=1e-5):
            raise ValueError("Expected one prediction per window")
        offset = float(np.mean(bias ** 2))
        floor = float(w.floor().mean())
        mse = float(raw.mean())
        return bias, dict(windows=len(w.n), masked=int(w.n.sum()), mse=mse, squared_bias=offset,
                          hidden_mean_floor=floor, centered_window_error=mse - floor - offset)

    bias, training = decompose(train)
    _, validation = decompose(val)
    validation["corrected_with_train_subset"] = float(val.score(val.pred - bias).mean())
    return dict(train_subset=training, val=validation)


def main():
    import torch
    from hydra.utils import instantiate
    from .configuration import (check_objective, compose_experiment, experiment_spec,
                                objective_settings, options, reference_config)
    from .reference_data import get_dataset, resolve_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Trusted mouse DDP run directory")
    parser.add_argument("--older", type=Path, help="Optional earlier trusted mouse checkpoint")
    parser.add_argument("--bias-audit", action="store_true",
                        help="Compare output offsets across checkpoints on a common training sample and all chr10")
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    first = cli.run / "checkpoints/best.ckpt"
    saved = torch.load(first, weights_only=False, mmap=True, map_location="cpu")["mouse_get_spec"]
    objective = objective_settings(saved)
    args = options(compose_experiment(["experiment=pilot", "machine=distributed",
                                       f"experiment.normalize_target={objective['normalize_target']}",
                                       f"experiment.mask_sampling={objective['mask_sampling']}",
                                       "action=score_splits", f"checkpoint={first}", f"data.store={cli.store}"]))
    keys, provenance = resolve_inputs(args)
    cfg = reference_config(args, keys)
    spec = experiment_spec(args, cfg, keys, provenance)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = instantiate(cfg.model).to(device)
    results = {}

    def load(path):
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        previous = ckpt["mouse_get_spec"]
        check_objective(previous, spec)
        for field in ("stage", "contexts", "seed", "upstream_revision", "model", "quantitative",
                      "mask_ratio", "val_chrom", "test_chrom", "cohort_input", "sampling_step",
                      "num_region_per_sample", "order", "loader"):
            if previous[field] != spec[field]:
                raise ValueError(f"Checkpoint differs on {field}")
        model.load_state_dict({k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()
                               if k.startswith("model.")}, strict=True)
        return dict(epoch=ckpt["epoch"] + 1, step=ckpt["global_step"], objective=objective,
                    lr=float(ckpt["optimizer_states"][0]["param_groups"][0]["lr"]),
                    scheduler_step=int(ckpt["lr_schedulers"][0]["last_epoch"]))

    paths = {"best": first, "last": first.with_name("last.ckpt")}
    if cli.older:
        paths["older"] = cli.older
    val = get_dataset(args, cfg, "val")
    if cli.bias_audit:
        ds = get_dataset(args, cfg, "train")
        # Subset preserves original indices and hence each fixed mask.
        indices = np.random.default_rng(args.seed).choice(len(ds), min(8192, len(ds)), replace=False)
        sample = torch.utils.data.Subset(ds, sorted(indices.tolist()))
        sample.num_region_per_sample = ds.num_region_per_sample
        for name, path in paths.items():
            results[name] = load(path)
            results[name].update(bias_audit(collect(model, sample, device), collect(model, val, device)))
            write_json(cli.output, results)
            print(name, results[name], flush=True)
        return

    results["best"] = load(first)
    train = collect(model, get_dataset(args, cfg, "train"), device)
    baselines = fit_baselines(train)
    results["best"]["train"] = analyze(train, baselines)
    del train
    print("Training controls", results["best"], flush=True)
    for name, path in paths.items():
        if name != "best":
            results[name] = load(path)
        current = collect(model, val, device)
        # Only the best checkpoint supplied training predictions for bias correction.
        results[name]["val"] = analyze(current, baselines)
        if name != "best":
            for table in ("mse", "motif_mse"):
                del results[name]["val"][table]["train_bias_corrected"]
        write_json(cli.output, results)
        print(name, results[name]["val"], flush=True)


if __name__ == "__main__":
    main()
