import fcntl
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import GeneTargets, MaskedRegions, RegionInputs, chromosome_splits
from .io import Bundle, write_json
from .model import ExpressionModel, PretrainingModel


def get_device(args):
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this runtime")
    return torch.device("cuda" if args.device == "cuda" or
                        (args.device == "auto" and torch.cuda.is_available()) else "cpu")


def to_device(batch, device):
    return [value.to(device, non_blocking=device.type == "cuda") for value in batch]


def loader(data, args, device, shuffle_seed=None):
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    return DataLoader(data, batch_size=args.batch_size, shuffle=generator is not None,
                      generator=generator, pin_memory=device.type == "cuda", num_workers=0)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, checkpoint):
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    os.close(fd)
    try:
        torch.save(checkpoint, temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def pretrain_objective(model, batch, device, weight):
    x, offsets, pad, mask = to_device(batch, device)
    observed = x[mask]
    predicted = model(x, offsets, pad, mask)
    motif = F.mse_loss(predicted[:, :-1], observed[:, :-1])
    atac = F.mse_loss(predicted[:, -1], observed[:, -1])
    baseline = observed[:, :-1].square().mean() + weight * observed[:, -1].square().mean()
    return motif + weight * atac, predicted.shape[0], {
        "motif_mse": motif, "atac_mse": atac, "zero_baseline_mse": baseline,
    }


def expression_objective(model, batch, device, baseline):
    x, offsets, pad, promoter, observed = to_device(batch[:5], device)
    predicted = model(x, offsets, pad, promoter)
    return F.mse_loss(predicted, observed), len(observed), {
        "mae": F.l1_loss(predicted, observed),
        "train_mean_baseline_mse": (observed - baseline).square().mean(),
    }


def epoch_pass(model, batches, objective, optimizer=None):
    model.train(optimizer is not None)
    totals = {}
    observations = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss, n, metrics = objective(batch)
            if not torch.isfinite(loss):
                raise ValueError("Training or evaluation encountered non-finite loss")
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            for label, value in {"loss": loss, **metrics}.items():
                totals[label] = totals.get(label, 0.0) + float(value.detach()) * n
            observations += n
    return {**{key: value / observations for key, value in totals.items()}, "n": observations}


def dry_run(args, metadata, model, datasets, objective, device):
    model.eval()
    with torch.inference_mode():
        for split, data in datasets.items():
            batch = next(iter(loader(data, args, device)))
            loss, n, metrics = objective(batch)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite forward loss for {split}")
            print(json.dumps({
                "split": split, "chromosomes": metadata["splits"][split],
                "examples_available": len(data), "first_batch_targets": n,
                "first_batch_loss": float(loss), **{label: float(v) for label, v in metrics.items()},
            }), flush=True)
    print(f"Dry run passed on {device}. Optimizer steps: 0. Files written: 0.", flush=True)


def fit(args, metadata, model, get_training_data, evaluation, objective, device):
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last.pt"
    best_path = args.output / "best.pt"
    with (args.output / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        best_score, history, start = math.inf, [], 1
        if args.resume:
            if args.resume.resolve() != last_path.resolve():
                raise ValueError("Resume with this output directory's last.pt")
            saved = read_checkpoint(last_path)
            if saved["metadata"] != metadata:
                raise ValueError("Resume requires the same data, chromosome splits and training settings")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            history = saved["history"]
            best_record = min(history, key=lambda record: record["validation"]["loss"])
            best_score = best_record["validation"]["loss"]
            start = saved["epoch"] + 1
            if args.epochs < saved["epoch"]:
                raise ValueError(f"--epochs cannot be less than the {saved['epoch']} completed epochs")
            if best_record["epoch"] == saved["epoch"]:
                # Recover when the runtime stopped between saving last.pt and best.pt.
                save_checkpoint(best_path, saved)
            elif not best_path.is_file():
                raise ValueError("Resume requires the prior best.pt checkpoint")
            else:
                best = read_checkpoint(best_path)
                if best["metadata"] != metadata or best["epoch"] != best_record["epoch"]:
                    raise ValueError("best.pt does not match this run's validation history")
        elif last_path.exists() or best_path.exists():
            raise ValueError("This output directory has a checkpoint. Use --resume or choose a new output.")
        for epoch in range(start, args.epochs + 1):
            torch.manual_seed(args.seed + epoch)
            training = loader(get_training_data(epoch), args, device, args.seed + epoch)
            record = {
                "epoch": epoch,
                "train": epoch_pass(model, training, objective, optimizer),
                "validation": epoch_pass(model, loader(evaluation["validation"], args, device), objective),
            }
            history.append(record)
            checkpoint = {
                "metadata": metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "history": history,
            }
            save_checkpoint(last_path, checkpoint)
            if record["validation"]["loss"] < best_score:
                best_score = record["validation"]["loss"]
                save_checkpoint(best_path, checkpoint)
            write_json(args.output / "history.json", history)
            print(json.dumps(record), flush=True)
        write_json(args.output / "history.json", history)
        best = read_checkpoint(best_path)
        model.load_state_dict(best["model"])
        test = epoch_pass(model, loader(evaluation["test"], args, device), objective)
        summary = {"metadata": metadata, "best_epoch": best["epoch"], "test": test}
        write_json(args.output / "result.json", summary)
        print(json.dumps({"best_epoch": best["epoch"], "test": test}), flush=True)


def run_metadata(args, bundle, config):
    if args.seed < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Provide a nonnegative seed and a finite positive learning rate")
    return {
        "task": args.command, "schema": 1, "bundle_id": bundle.meta["bundle_id"],
        "config": config, "splits": chromosome_splits(bundle, args.validation_chrom, args.test_chrom),
        "seed": args.seed, "batch_size": args.batch_size, "steps": args.steps,
        "eval_steps": args.eval_steps, "learning_rate": args.learning_rate,
    }


def pretrain(args):
    if not math.isfinite(args.atac_weight) or args.atac_weight <= 0:
        raise ValueError("ATAC loss weight must be finite and positive")
    bundle = Bundle(args.bundle)
    config = {"n_features": len(bundle.motifs) + 1, "regions": args.regions, "width": args.width,
              "layers": args.layers, "heads": args.heads}
    metadata = run_metadata(args, bundle, config)
    metadata.update(mask_ratio=args.mask_ratio, atac_weight=args.atac_weight)
    torch.manual_seed(args.seed)
    device = get_device(args)
    inputs = RegionInputs(bundle, args.regions)
    model = PretrainingModel(config).to(device)
    splits = metadata["splits"]

    def train_data(epoch):
        return MaskedRegions(inputs, splits["train"], args.mask_ratio,
                             args.seed + epoch, args.steps * args.batch_size, training=True)

    evaluation = {split: MaskedRegions(inputs, splits[split], args.mask_ratio, args.seed + seed_offset,
                                       args.eval_steps * args.batch_size, training=False)
                  for split, seed_offset in (("validation", 1_000_000), ("test", 2_000_000))}

    def objective(batch):
        return pretrain_objective(model, batch, device, args.atac_weight)

    if args.dry_run:
        dry_run(args, metadata, model, {"train": train_data(1), **evaluation}, objective, device)
    else:
        fit(args, metadata, model, train_data, evaluation, objective, device)


def finetune(args):
    bundle = Bundle(args.bundle)
    expression, rna_meta = bundle.rna(args.rna)
    paired = np.isfinite(expression).any(axis=1)
    cohorts = bundle.contexts.loc[paired, "cohort"].unique()
    if args.cohort is None and len(cohorts) != 1:
        raise ValueError("Specify --cohort because RNA assays use different target scales")
    cohort = str(args.cohort or cohorts[0])
    if cohort not in cohorts:
        raise ValueError(f"No RNA targets for {cohort}")

    if not (args.dry_run or args.pretrained):
        raise ValueError("Provide a mouse --pretrained checkpoint")
    pretrained = read_checkpoint(args.pretrained) if args.pretrained else None
    if pretrained:
        config = pretrained["metadata"]["config"]
    else:
        config = {"n_features": len(bundle.motifs) + 1, "regions": 128, "width": 128, "layers": 4, "heads": 4}
    metadata = run_metadata(args, bundle, config)
    metadata.update(rna_id=rna_meta["rna_id"], flank_bp=args.flank_bp, cohort=cohort)
    torch.manual_seed(args.seed)
    device = get_device(args)
    model = ExpressionModel(config).to(device)
    if pretrained:
        source = pretrained["metadata"]
        for key, expected in (("task", "pretrain"), ("bundle_id", metadata["bundle_id"]),
                              ("splits", metadata["splits"])):
            if source[key] != expected:
                raise ValueError(f"Pretraining checkpoint has incompatible {key}")
        from .prepare import file_hash
        metadata["pretraining_sha256"] = file_hash(args.pretrained)
        model.backbone.load_state_dict({key.removeprefix("backbone."): value
                                       for key, value in pretrained["model"].items()
                                       if key.startswith("backbone.")})
    inputs = RegionInputs(bundle, config["regions"])
    windows = inputs.gene_windows(args.flank_bp)
    splits = metadata["splits"]

    def train_data(epoch):
        return GeneTargets(inputs, expression, splits["train"], cohort, windows, args.seed + epoch,
                           args.steps * args.batch_size)

    training = train_data(1)
    baseline = float(np.nanmean(expression[training.pairs[:, 0], training.pairs[:, 1]], dtype=np.float64))
    evaluation = {split: GeneTargets(inputs, expression, splits[split], cohort, windows, args.seed,
                                     args.eval_steps * args.batch_size)
                  for split in ("validation", "test")}

    def objective(batch):
        return expression_objective(model, batch, device, baseline)

    if args.dry_run:
        dry_run(args, metadata, model, {"train": training, **evaluation}, objective, device)
    else:
        fit(args, metadata, model, train_data, evaluation, objective, device)


def predict(args):
    bundle = Bundle(args.bundle)
    expression, rna_meta = bundle.rna(args.rna)
    checkpoint = read_checkpoint(args.checkpoint)
    meta = checkpoint["metadata"]
    if (meta["task"], meta["bundle_id"], meta["rna_id"]) != (
        "finetune", bundle.meta["bundle_id"], rna_meta["rna_id"]
    ):
        raise ValueError("Prediction requires a finetuning checkpoint for this bundle and these RNA targets")
    device = get_device(args)
    model = ExpressionModel(meta["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    inputs = RegionInputs(bundle, meta["config"]["regions"])
    windows = inputs.gene_windows(meta["flank_bp"])
    dataset = GeneTargets(inputs, expression, meta["splits"][args.split], meta["cohort"], windows)
    rows = []
    with torch.inference_mode():
        for batch in loader(dataset, args, device):
            prediction = model(*to_device(batch[:4], device)).cpu().numpy()
            observed, contexts, genes = (field.numpy() for field in batch[4:])
            rows.append(bundle.genes.iloc[genes][["gene_id", "symbol", "chrom", "tss"]].assign(
                context_id=bundle.contexts.context_id.iloc[contexts].to_numpy(),
                observed=observed, predicted=prediction))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(args.output, sep="\t", index=False)
