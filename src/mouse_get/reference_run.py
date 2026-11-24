"""Inspect or submit a mouse run using the pinned upstream GET region model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr

from .reference import ORDER_SHA256, UNION_SUMMARY


def get_dataset(args, keys, split):
    from get_model.dataset.zarr_dataset import RegionMotifDataset

    # Upstream jitters window starts during construction. Reuse the same windows per seed.
    state = np.random.get_state()
    np.random.seed(args.seed)
    try:
        ds = RegionMotifDataset(
            zarr_path=str(args.store / "regions.zarr"), celltypes=",".join(keys),
            num_region_per_sample=200, sampling_step=100, drop_zero_atpm=True,
            quantitative_atac=args.quantitative, mask_ratio=0.5 if args.stage == "pretrain" else 0,
        )
    finally:
        np.random.set_state(state)
    allowed = {}
    for key, rm in ds.region_motifs.items():
        chrom = rm.peaks.Chromosome.to_numpy()
        training = (chrom != args.val_chrom) & (chrom != args.test_chrom)
        held_out = args.test_chrom if split == "test" else args.val_chrom
        allowed[key] = (chrom, training if split == "train" else chrom == held_out)
        if args.scaling == "train" and not np.any(training):
            raise ValueError(f"No training peaks for normalization in {key}")
        scale = (rm.data[training] if args.scaling == "train" else rm.data).max(axis=0)
        # A cluster absent from the fitting set contributes zero in every split.
        rm._normalized_data = np.divide(rm.data, scale, out=np.zeros_like(rm.data), where=scale > 0)
        np.minimum(rm._normalized_data, 1, out=rm._normalized_data)
        if args.stage == "finetune" and not hasattr(rm, "expression_positive"):
            raise ValueError(f"Missing observed expression in {key}")
    candidates = ds.sample_indices
    if args.sampling == "paper":
        stride = 200 if args.stage == "pretrain" else 100
        candidates = []
        for key, (chrom, _) in allowed.items():
            boundaries = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, len(chrom)]
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                candidates.extend((key, start, start + 200) for start in range(left, right - 199, stride))
    keep = []
    for key, start, stop in candidates:
        chrom, eligible = allowed[key]
        if eligible[start] and chrom[start] == chrom[stop - 1]:
            keep.append((key, start, stop))
    ds.sample_indices = keep
    if args.stage == "finetune" and split == "val":
        batches_end = len(keep) - len(keep) % args.batch_size
        usable = False
        for context, start, stop in keep[:batches_end]:
            rm = ds.region_motifs[context]
            labels = (rm.expression_positive[start:stop], rm.expression_negative[start:stop])
            if any(np.any((label > 0) & (rm.tss[start:stop, i] > 0)) for i, label in enumerate(labels)):
                usable = True
                break
        if not usable:
            raise ValueError("No expressed validation TSS in a complete batch for checkpoint selection")
    if not keep or (split != "test" and len(keep) < args.batch_size):
        raise ValueError(f"{split} has {len(keep)} eligible windows for batch size {args.batch_size}")
    return ds


def inspect(ds, stage):
    counts = Counter(key for key, _, _ in ds.sample_indices)
    first = {}
    for i, (key, _, _) in enumerate(ds.sample_indices):
        first.setdefault(key, i)
    for i in first.values():
        item = ds[i]
        x = item["region_motif"]
        if x.shape != (200, 283) or not np.isfinite(x).all():
            raise ValueError("Expected a finite 200 × 283 GET input")
        y = item["exp_label"]
        if y.shape != (200, 2) or not np.isfinite(y).all():
            raise ValueError("Expected finite strand labels")
        if stage == "finetune" and item["mask"].shape != y.shape:
            raise ValueError("TSS flags must align to both strand labels")
    return counts


def run_model(args, keys, provenance):
    import lightning as L
    import torch
    from get_model.config.config import load_config
    from get_model.run import run_shared
    from get_model.run_region import RegionLitModel, RegionZarrDataModule
    from omegaconf import open_dict

    if args.fit and not torch.cuda.is_available():
        raise ValueError("The reference submission profile requires a CUDA runtime")
    L.seed_everything(args.seed, workers=True)
    pretrain = args.stage == "pretrain"
    cfg = load_config("pretrain_tutorial" if pretrain else "finetune_tutorial_pbmc")
    cfg.stage, cfg.assembly = "fit", "mm10"
    cfg.dataset.zarr_path = str(args.store / "regions.zarr")
    cfg.dataset.celltypes = ",".join(keys)
    cfg.dataset.quantitative_atac = args.quantitative
    cfg.dataset.num_region_per_sample, cfg.dataset.sampling_step = 200, 100
    cfg.dataset.mask_ratio = .5 if pretrain else 0
    cfg.dataset.leave_out_chromosomes, cfg.dataset.leave_out_celltypes = None, None
    cfg.model.cfg.num_regions = 200
    cfg.finetune.checkpoint = cfg.finetune.resume_ckpt = cfg.finetune.lora_checkpoint = None
    cfg.finetune.use_lora = False
    cfg.finetune.additional_checkpoints, cfg.finetune.patterns_to_freeze = [], []
    cfg.run.project_name, cfg.run.run_name, cfg.run.use_wandb = "mouse-get", args.name, False
    cfg.machine.output_dir, cfg.machine.num_devices = str(args.output.resolve()), 1
    cfg.machine.batch_size, cfg.machine.num_workers = args.batch_size, 1
    cfg.training.epochs = args.epochs or (800 if pretrain else 100)
    cfg.training.warmup_epochs, cfg.training.val_check_interval = 1, 1.0
    cfg.training.use_fp16, cfg.training.accumulate_grad_batches = args.fp16, 1
    cfg.optimizer.lr, cfg.optimizer.min_lr, cfg.optimizer.weight_decay = 1e-3, 1e-6, .05
    cfg.log_image, cfg.eval_tss = False, not pretrain
    with open_dict(cfg.training):
        cfg.training.checkpoint_monitor = "val_loss"
    spec = dict(assembly="mm10", stage=args.stage, order=ORDER_SHA256, contexts=keys,
                peak_union=provenance.get("atlas_union_sha256"),
                cohort_input=provenance, quantitative=args.quantitative, scaling=args.scaling,
                val_chrom=args.val_chrom, test_chrom=args.test_chrom, sampling=args.sampling, seed=args.seed,
                batch_size=args.batch_size, fp16=args.fp16, epochs=cfg.training.epochs)

    class MouseModel(RegionLitModel):
        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["mouse_get_spec"] = spec

    class MouseData(RegionZarrDataModule):
        def build_training_dataset(self, is_train=True):
            ds = get_dataset(args, keys, "train" if is_train else "val")
            inspect(ds, args.stage)
            return ds

    model = MouseModel(cfg)
    if args.evaluate_checkpoint:
        from .reference_eval import evaluate
        ckpt = torch.load(args.evaluate_checkpoint, weights_only=False, map_location="cpu")
        previous = ckpt.get("mouse_get_spec", {})
        fields = ("assembly", "stage", "order", "peak_union", "quantitative", "scaling", "sampling", "val_chrom", "test_chrom")
        if any(previous.get(field) != spec[field] for field in fields):
            raise ValueError("Held-out evaluation settings differ from the mouse checkpoint")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        del ckpt
        ds = get_dataset(args, keys, "test")
        return evaluate(model.model, ds, args)
    if not pretrain and args.mouse_checkpoint:
        # Lightning checkpoints may include Python config objects. Use trusted, local runs.
        ckpt = torch.load(args.mouse_checkpoint, weights_only=False, map_location="cpu")
        previous = ckpt.get("mouse_get_spec", {})
        required = dict(assembly="mm10", stage="pretrain", order=ORDER_SHA256, peak_union=spec["peak_union"],
                        quantitative=args.quantitative, val_chrom=args.val_chrom,
                        test_chrom=args.test_chrom, scaling=args.scaling, sampling=args.sampling)
        if any(previous.get(k) != v for k, v in required.items()):
            raise ValueError("Expected a mouse pretraining checkpoint with matching feature and split settings")
        shared = {k: ckpt["state_dict"]["model." + k] for k in model.model.state_dict()
                  if k == "cls_token" or k.startswith(("region_embed.", "encoder."))}
        model.model.load_state_dict({**model.model.state_dict(), **shared}, strict=True)
        del ckpt, shared
    if args.resume:
        ckpt = torch.load(args.resume, weights_only=False, map_location="cpu")
        if ckpt.get("mouse_get_spec") != spec:
            raise ValueError("Resume checkpoint and current mouse experiment differ")
        del ckpt
        cfg.finetune.resume_ckpt = str(args.resume)
    dm = MouseData(cfg)
    model.dm = dm
    if args.fit:
        return run_shared(cfg, model, dm)
    ds = dm.build_training_dataset(is_train=True)
    batch = torch.utils.data.default_collate([ds[i] for i in range(args.batch_size)])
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
    p.add_argument("--store", required=True, type=Path, help="Directory containing regions.zarr and provenance.json")
    p.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    p.add_argument("--contexts", help="Comma-separated Zarr keys, default all")
    p.add_argument("--val-chrom", default="chr10")
    p.add_argument("--test-chrom", default="chr11", help="Reserved in both stages")
    p.add_argument("--scaling", choices=["context", "train"], default="context",
                   help="Use all accessible peaks like GET, or estimate maxima on training chromosomes")
    p.add_argument("--sampling", choices=["tutorial", "paper"], default="tutorial",
                   help="GET jittered windows or the paper's deterministic stage-specific strides")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-checkpoint", type=Path, help="Score the reserved test chromosome")
    mode.add_argument("--forward", action="store_true", help="Also run a CPU inference-only model and target check")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--quantitative", action="store_true")
    p.add_argument("--fp16", action="store_true")
    mode.add_argument("--fit", action="store_true", help="Start training (default only checks the dataset)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--mouse-checkpoint", type=Path)
    p.add_argument("--resume", type=Path, help="Resume the same tagged mouse run from a Lightning checkpoint")
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--name", default="reference")
    a = p.parse_args()
    if a.val_chrom == a.test_chrom or a.batch_size < 2 or (a.epochs is not None and a.epochs < 2):
        p.error("Use distinct held-out chromosomes, batch size >=2 and epochs >=2")
    if a.resume and not a.fit:
        p.error("Use --resume only to continue a fit")
    if a.stage == "pretrain" and a.mouse_checkpoint:
        p.error("Pretraining starts from random initialization")
    if a.fit and a.stage == "finetune" and not a.mouse_checkpoint:
        p.error("Supply --mouse-checkpoint for expression fine-tuning")
    if a.fit and not a.resume and (a.output / "mouse-get" / a.name / "checkpoints").exists():
        p.error("Choose a new run name or resume the matching mouse checkpoint")
    provenance = json.loads((a.store / "provenance.json").read_text())
    if provenance["assembly"] != "mm10" or provenance["cluster_order_sha256"] != ORDER_SHA256:
        p.error("Expected an mm10 export with the pinned GET vocabulary")
    root = zarr.open_group(str(a.store / "regions.zarr"), mode="r")
    names = root["motif_names"][:].tolist()
    if hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest() != ORDER_SHA256:
        p.error("Unexpected motif columns or order")
    available = sorted(root["atpm"].array_keys())
    keys = a.contexts.split(",") if a.contexts else available
    if not keys or not set(keys).issubset(available) or len(keys) != len(set(keys)):
        p.error("Select distinct context keys from the store")
    chromosomes = {name.split(":")[0] for name in root["peak_names"][:]}
    if not {a.val_chrom, a.test_chrom}.issubset(chromosomes):
        p.error("The store must include the chosen validation and test chromosomes")
    cohorts = {key.split("%2F")[0] for key in keys}
    if a.fit and {"development", "aging"} <= cohorts:
        if provenance.get("atlas_union_sha256") != json.loads(UNION_SUMMARY.read_text())["joint_bed_sha256"]:
            p.error("Re-export the mixed-cohort store from the development–aging union before training")
    if a.fit or a.forward or a.evaluate_checkpoint:
        run_model(a, keys, provenance)
    else:
        for split in ["train", "val"]:
            ds = get_dataset(a, keys, split)
            print(split, dict(inspect(ds, a.stage)))
            del ds


if __name__ == "__main__":
    main()
