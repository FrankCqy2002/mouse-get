"""Inspect or submit a mouse run using the pinned upstream GET region model."""
import argparse
import json
from pathlib import Path

import numpy as np

from .configuration import (ATLAS_ARGS, MASK_SAMPLING, UPSTREAM_REVISION, check_objective,
                            experiment_spec, objective_settings, primary_process, reference_config, snapshot)
from .reference_data import get_dataset, inspect, microbatches_per_rank, resolve_inputs, uses_collapsed_labels


def atlas_optimizer(model, cfg, n_windows):
    """Use GET's optimizer and advance the schedule once per distributed update."""
    from get_model.optim import create_optimizer, LayerDecayValueAssigner
    from get_model.utils import cosine_scheduler
    from torch.optim.lr_scheduler import LambdaLR

    depth = cfg.model.cfg.encoder.num_layers
    decay = cfg.training.layer_decay
    layers = LayerDecayValueAssigner([decay ** (depth + 1 - i) for i in range(depth + 2)])
    optimizer = create_optimizer(cfg.optimizer, model, skip_list=model.no_weight_decay(),
                                 get_num_layer=layers.get_layer_id if decay != 1 else None,
                                 get_layer_scale=layers.get_scale if decay != 1 else None)
    # The released dataloader drops the last incomplete microbatch. Lightning
    # also updates on the final accumulation group when the epoch ends early.
    microbatches = microbatches_per_rank(n_windows, cfg)
    accumulate = cfg.training.accumulate_grad_batches
    updates = (microbatches + accumulate - 1) // accumulate
    if updates == 0:
        raise ValueError("The training set must contain at least one full microbatch")
    schedule = cosine_scheduler(cfg.optimizer.lr, cfg.optimizer.min_lr, cfg.training.schedule_epochs,
                                updates, warmup_epochs=cfg.training.warmup_epochs,
                                warmup_steps=cfg.training.warmup_steps)
    # Historical GET applies the parameter group's lr_scale to each step.
    for group in optimizer.param_groups:
        group["lr"] *= group["lr_scale"]
    scheduler = LambdaLR(optimizer, lambda step: schedule[min(step, len(schedule) - 1)] / cfg.optimizer.lr)
    return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]


def check_resume_settings(previous, current, requested_epochs):
    """Permit an explicit later pretraining stop without changing the LR schedule."""
    if previous and current["stage"] == "pretrain":
        check_objective(previous, current)
        # Fill only the two keys absent from the original mouse checkpoint schema.
        if "training" in previous and "normalize_target" in current["training"]:
            previous = {**previous, "training": {**previous["training"], **objective_settings(previous)}}
    if previous == current:
        return
    old = (previous or {}).get("training", {})
    stop = old.get("epochs")
    if (current["stage"] == "pretrain" and isinstance(stop, int)
            and requested_epochs is not None and stop < requested_epochs <= old.get("schedule_epochs", 0)
            and {**previous, "training": {**old, "epochs": requested_epochs}} == current):
        return
    raise ValueError("Resume checkpoint and current mouse experiment differ")


def mouse_trainer(cfg):
    from get_model.utils import setup_trainer
    from lightning.pytorch.callbacks import ModelCheckpoint

    trainer = setup_trainer(cfg)
    # With monitored top-k saving, Lightning 2.6.1 can leave save_last at a
    # previous validation improvement. Persist the completed epoch separately.
    best = trainer.checkpoint_callback
    best.save_last = False
    trainer.callbacks.append(ModelCheckpoint(
        dirpath=best.dirpath, filename="last", monitor=None, save_top_k=1,
        save_on_train_epoch_end=True, enable_version_counter=False,
    ))
    return trainer


def resume_training(cfg, model, dm):
    # The trusted mouse checkpoint contains OmegaConf objects. Lightning reads
    # it again after our settings check and must restore full training state.
    trainer = mouse_trainer(cfg)
    trainer.fit(model, datamodule=dm, ckpt_path=cfg.finetune.resume_ckpt, weights_only=False)
    return trainer


def run_model(args, cfg, spec):
    import lightning as L
    import torch
    from get_model.run import run_shared
    from get_model.run_region import RegionLitModel, RegionZarrDataModule

    if args.fit and not torch.cuda.is_available():
        raise ValueError("The reference submission profile requires a CUDA runtime")
    L.seed_everything(args.seed, workers=True)
    pretrain = args.stage == "pretrain"
    shared_settings = ("assembly", "order", "peak_union", "accessibility", "upstream_revision", "quantitative",
                       "num_region_per_sample", "sampling_step", "val_chrom", "test_chrom")

    class MouseModel(RegionLitModel):
        def configure_optimizers(self):
            return atlas_optimizer(self.model, self.cfg, len(self.dm.dataset_train))

        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            self.log("train_epoch_loss", loss.detach(), on_step=False, on_epoch=True,
                     batch_size=len(batch["mask"]), sync_dist=cfg.machine.num_devices > 1)
            return loss

        def on_train_end(self):
            super().on_train_end()
            if pretrain and cfg.machine.num_devices > 1:
                from .distributed import verify_training
                verify_training(self, cfg, len(self.dm.dataset_train))

        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["mouse_get_spec"] = spec

    class MouseData(RegionZarrDataModule):
        def build_training_dataset(self, is_train=True):
            ds = get_dataset(args, cfg, "train" if is_train else "val")
            inspect(ds, args.stage)
            return ds

    model = MouseModel(cfg)
    if args.evaluate_checkpoint:
        from .reference_eval import evaluate
        ckpt = torch.load(args.evaluate_checkpoint, weights_only=False, map_location="cpu")
        previous = ckpt.get("mouse_get_spec", {})
        check_objective(previous, spec)
        fields = shared_settings + ("stage", "mask_ratio", "cohort_input", "seed")
        if any(previous.get(field) != spec[field] for field in fields):
            raise ValueError("Held-out evaluation settings differ from the mouse checkpoint")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if getattr(args, "score_splits", False):
            from .distributed import score_splits
            if previous.get("contexts") != spec["contexts"] or previous.get("loader") != spec["loader"]:
                raise ValueError("Split scoring must use the original profiles and loader")
            details = {"epoch": ckpt["epoch"] + 1, "global_step": ckpt["global_step"],
                       "objective": objective_settings(spec)}
            del ckpt
            return score_splits(model.model, args, cfg, details)
        del ckpt
        ds = get_dataset(args, cfg, "test")
        return evaluate(model.model, ds, args, cfg.machine.batch_size)
    if not pretrain and args.mouse_checkpoint:
        # Lightning checkpoints may include Python config objects. Use trusted, local runs.
        ckpt = torch.load(args.mouse_checkpoint, weights_only=False, map_location="cpu")
        previous = ckpt.get("mouse_get_spec", {})
        if previous.get("stage") != "pretrain" or any(previous.get(k) != spec[k] for k in shared_settings):
            raise ValueError("Expected a mouse pretraining checkpoint with matching feature and split settings")
        if args.fit and any(key.startswith("aging%2F") for key in previous.get("contexts", [])):
            pretrain_roster = previous["cohort_input"].get("aging_parents_sha256")
            current_roster = spec["cohort_input"].get("aging_parents_sha256")
            if previous.get("aging_mode") == "collapsed":
                if current_roster:
                    raise ValueError("The aging grouping differs from the pretraining checkpoint")
            elif not pretrain_roster or (current_roster and pretrain_roster != current_roster):
                raise ValueError("The mouse pretraining checkpoint lacks the required matching aging roster")
        shared = {k: ckpt["state_dict"]["model." + k] for k in model.model.state_dict()
                  if k == "cls_token" or k.startswith(("region_embed.", "encoder."))}
        model.model.load_state_dict({**model.model.state_dict(), **shared}, strict=True)
        del ckpt, shared
    if args.resume:
        ckpt = torch.load(args.resume, weights_only=False, map_location="cpu")
        check_resume_settings(ckpt.get("mouse_get_spec"), spec, args.epochs)
        del ckpt
        cfg.finetune.resume_ckpt = str(args.resume)
    dm = MouseData(cfg)
    model.dm = dm
    if args.fit:
        if args.resume:
            return resume_training(cfg, model, dm)
        return run_shared(cfg, model, dm, trainer=mouse_trainer(cfg))
    ds = dm.build_training_dataset(is_train=True)
    indices = np.linspace(0, len(ds) - 1, cfg.machine.batch_size, dtype=int)
    batch = torch.utils.data.default_collate([ds[i] for i in indices])
    model.eval()
    with torch.inference_mode():
        predicted = model.model(**model.model.get_input(batch))
        pred, obs = model.model.before_loss(predicted, batch)
        losses = model.model.loss(pred, obs)
        if not all(torch.isfinite(value).all() for value in losses.values()):
            raise ValueError("Upstream loss is non-finite")
        for key in pred:
            if pred[key].shape != obs[key].shape or not torch.isfinite(pred[key]).all():
                raise ValueError(f"Upstream forward or target alignment failed for {key}")
            print(key, "model output and target", tuple(pred[key].shape))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path, help="Export directory with metadata and shared/ or regions.zarr/")
    p.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    p.add_argument("--contexts", help="Comma-separated Zarr keys, default all")
    p.add_argument("--val-chrom", default="chr10")
    p.add_argument("--test-chrom", default="chr11", help="Reserved in both stages")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-checkpoint", type=Path, help="Score the reserved test chromosome")
    mode.add_argument("--forward", action="store_true", help="Also run a CPU inference-only model and target check")
    p.add_argument("--seed", type=int, help="Override the seed from the archived GET run")
    p.add_argument("--batch-size", type=int, help="Override the upstream machine batch size")
    p.add_argument("--devices", type=int, help="Number of GPUs on this host for pretraining")
    p.add_argument("--workers", type=int, help="Persistent workers per rank per data loader")
    p.add_argument("--loader", choices=["auto", "shared", "upstream"], default="auto",
                   help="Automatically use the shared cache for ATAC pretraining when present")
    p.add_argument("--quantitative", action="store_true")
    p.add_argument("--normalize-target", action=argparse.BooleanOptionalAction,
                   default=ATLAS_ARGS["pretrain"]["args"]["normlize_target"])
    p.add_argument("--mask-sampling", choices=MASK_SAMPLING, default="fixed_count")
    # Accept old command lines. New runs infer annotation checks from the store.
    grouping = p.add_mutually_exclusive_group()
    grouping.add_argument("--collapsed-aging-pilot", action="store_true", help=argparse.SUPPRESS)
    grouping.add_argument("--collapsed-aging", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--fp16", action="store_true")
    mode.add_argument("--fit", action="store_true", help="Start training (default only checks the dataset)")
    p.add_argument("--epochs", type=int, help="Stop after this many epochs of the archived schedule")
    p.add_argument("--mouse-checkpoint", type=Path)
    p.add_argument("--resume", type=Path, help="Resume the same tagged mouse run from a Lightning checkpoint")
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--name", default="reference")
    try:
        execute(p.parse_args())
    except ValueError as exc:
        p.error(str(exc))


def execute(a):
    """Validate all entry points against the same atlas and checkpoint rules."""
    keys, provenance = resolve_inputs(a)
    cfg = reference_config(a, keys)
    spec = experiment_spec(a, cfg, keys, provenance)
    if primary_process():
        print(json.dumps(spec, sort_keys=True), flush=True)
    if hasattr(a, "experiment") and (a.fit or a.evaluate_checkpoint):
        snapshot(a, cfg, spec)
    if a.fit or a.forward or a.evaluate_checkpoint:
        run_model(a, cfg, spec)
    else:
        for split in ["train", "val"]:
            ds = get_dataset(a, cfg, split)
            counts = inspect(ds, a.stage)
            print(f"{split} has {len(ds):,} windows from {len(counts):,} profiles")
            del ds


if __name__ == "__main__":
    main()
