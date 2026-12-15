"""Inspect or submit a mouse run using the pinned upstream GET region model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import zarr

from .reference import ATAC_CUTOFF, ATLAS_ACCESSIBILITY, ORDER_SHA256, UNION_SUMMARY
from .prepare import MIN_ATAC_NUCLEI
from .io import read_tsv
from .aging_labels import LABELS, read_parents, roster_digest


UPSTREAM_REVISION = "fb05735325350d83c104b5020e50b8ae8ebf13cb"
ATLAS_ARGS = json.loads((Path(__file__).with_name("resources") / "human-get-region-args.json").read_text())


def reference_config(args, keys):
    from get_model.config.config import load_config
    from .experiment import isolated_hydra
    from omegaconf import open_dict

    pretrain = args.stage == "pretrain"
    with isolated_hydra():
        cfg = load_config("pretrain_tutorial" if pretrain else "finetune_tutorial_pbmc")
    record = ATLAS_ARGS["finetune_quantitative" if args.quantitative and not pretrain else args.stage]
    human = record["args"]
    cfg.dataset.num_region_per_sample = human["num_region_per_sample"]
    cfg.dataset.quantitative_atac = args.quantitative or not human["use_natac"]
    if pretrain:
        cfg.dataset.mask_ratio = human["mask_ratio"]
    cfg.model.cfg.encoder.drop_path_rate = human["drop_path"]
    if args.seed is None:
        args.seed = human["seed"]
    if args.batch_size is not None:
        cfg.machine.batch_size = args.batch_size
    if getattr(args, "devices", None) is not None:
        cfg.machine.num_devices = args.devices
    if getattr(args, "workers", None) is not None:
        cfg.machine.num_workers = args.workers
    global_batch = human["batch_size"] * human["world_size"] * human.get("update_freq", 1)
    per_step = cfg.machine.batch_size * cfg.machine.num_devices
    if per_step < 1 or global_batch % per_step:
        raise ValueError(f"Devices times per-device batch size must divide {global_batch}")
    cfg.training.accumulate_grad_batches = global_batch // per_step
    stop_epoch = record["saved_epoch"] + 1 if pretrain else human["epochs"]
    cfg.training.epochs = stop_epoch if args.epochs is None else args.epochs
    if not 1 <= cfg.training.epochs <= human["epochs"]:
        raise ValueError(f"Stop epoch must be between 1 and the archived schedule length of {human['epochs']}")
    cfg.training.warmup_epochs = human["warmup_epochs"]
    cfg.training.clip_grad = human["clip_grad"]
    for name in ("opt", "opt_eps", "opt_betas", "lr", "min_lr", "weight_decay"):
        cfg.optimizer[name] = human[name]
    if args.fp16:
        cfg.training.use_fp16 = True

    cfg.stage, cfg.assembly = "fit", "mm10"
    cfg.dataset.zarr_path = str(args.store / "regions.zarr")
    cfg.dataset.celltypes = ",".join(keys)
    # Generate the upstream candidates once per split with the same RNG seed,
    # then retain only whole windows on the mouse chromosomes assigned to it.
    cfg.dataset.leave_out_chromosomes, cfg.dataset.leave_out_celltypes = None, None
    cfg.finetune.checkpoint = cfg.finetune.resume_ckpt = cfg.finetune.lora_checkpoint = None
    cfg.finetune.use_lora = False
    cfg.finetune.additional_checkpoints, cfg.finetune.patterns_to_freeze = [], []
    cfg.run.project_name, cfg.run.run_name, cfg.run.use_wandb = "mouse-get", args.name, False
    cfg.machine.output_dir = str(args.output.resolve())
    cfg.log_image, cfg.eval_tss = False, not pretrain
    with open_dict(cfg.training):
        if getattr(args, "fixed_eval_masks", False):
            cfg.training.fixed_eval_masks = True
        cfg.training.checkpoint_monitor = "val_loss"
        cfg.training.schedule_epochs = human["epochs"]
        cfg.training.layer_decay = human.get("layer_decay", 1.0)
        cfg.training.warmup_steps = human["warmup_steps"]
    return cfg


def get_dataset(args, cfg, split):
    if getattr(args, "loader", None) == "shared":
        from .shared import SharedPretrainDataset
        if args.stage != "pretrain":
            raise ValueError("The shared ATAC loader is for pretraining only")
        ds = SharedPretrainDataset(args, cfg, split)
        check_size(ds, cfg, split)
        return ds

    from get_model.dataset.zarr_dataset import RegionMotifDataset

    state = np.random.get_state()
    np.random.seed(args.seed)
    try:
        ds = RegionMotifDataset(**cfg.dataset, is_train=split == "train")
    finally:
        np.random.set_state(state)
    allowed = {}
    for key, rm in ds.region_motifs.items():
        chrom = rm.peaks.Chromosome.to_numpy()
        training = (chrom != args.val_chrom) & (chrom != args.test_chrom)
        held_out = args.test_chrom if split == "test" else args.val_chrom
        allowed[key] = (chrom, training if split == "train" else chrom == held_out)
        if len(chrom):
            # GET's division is undefined only for a motif absent from a whole context.
            absent = rm.data.max(axis=0) == 0
            if absent.any():
                with np.errstate(invalid="ignore"):
                    rm.normalized_data[:, absent] = 0
        if args.stage == "finetune" and not hasattr(rm, "expression_positive"):
            raise ValueError(f"Missing observed expression in {key}")
    keep = []
    for key, start, stop in ds.sample_indices:
        chrom, eligible = allowed[key]
        if eligible[start] and chrom[start] == chrom[stop - 1]:
            keep.append((key, start, stop))
    ds.sample_indices = keep
    if args.stage == "finetune" and split == "val":
        batches_end = len(keep) - len(keep) % cfg.machine.batch_size
        usable = False
        for context, start, stop in keep[:batches_end]:
            rm = ds.region_motifs[context]
            labels = (rm.expression_positive[start:stop], rm.expression_negative[start:stop])
            if any(np.any((label > 0) & (rm.tss[start:stop, i] > 0)) for i, label in enumerate(labels)):
                usable = True
                break
        if not usable:
            raise ValueError("No expressed validation TSS in a complete batch for checkpoint selection")
    check_size(ds, cfg, split)
    return ds


def microbatches_per_rank(windows, cfg):
    # DistributedSampler pads to equal ranks, then GET drops incomplete microbatches.
    devices = cfg.machine.num_devices
    return ((windows + devices - 1) // devices) // cfg.machine.batch_size


def check_size(ds, cfg, split):
    if not len(ds) or (split != "test" and not microbatches_per_rank(len(ds), cfg)):
        raise ValueError(f"{split} has too few eligible windows ({len(ds)}) for the selected devices and batch")


def inspect(ds, stage):
    counts = Counter(key for key, _, _ in ds.sample_indices)
    first = {}
    for i, (key, _, _) in enumerate(ds.sample_indices):
        first.setdefault(key, i)
    for i in first.values():
        item = ds[i]
        x = item["region_motif"]
        if x.shape != (ds.num_region_per_sample, 283) or not np.isfinite(x).all():
            raise ValueError("Invalid GET motif and accessibility input")
        y = item["exp_label"]
        if y.shape != (ds.num_region_per_sample, 2) or not np.isfinite(y).all():
            raise ValueError("Expected finite strand labels")
        if stage == "finetune" and item["mask"].shape != y.shape:
            raise ValueError("TSS flags must align to both strand labels")
    return counts


def experiment_spec(args, cfg, keys, provenance):
    from omegaconf import OmegaConf

    dataset = cfg.dataset
    record = ATLAS_ARGS["finetune_quantitative" if args.stage == "finetune" and args.quantitative else args.stage]
    return dict(assembly=cfg.assembly, stage=args.stage, upstream_revision=UPSTREAM_REVISION,
                atlas_metadata_sha256=record["metadata_sha256"], drop_path=cfg.model.cfg.encoder.drop_path_rate,
                model=cfg.model._target_, order=ORDER_SHA256, contexts=keys,
                peak_union=provenance.get("atlas_union_sha256"), cohort_input=provenance,
                accessibility=provenance.get("accessibility"),
                loader=args.loader, aging_mode=args.aging_mode,
                quantitative=dataset.quantitative_atac, num_region_per_sample=dataset.num_region_per_sample,
                sampling_step=dataset.sampling_step, mask_ratio=dataset.mask_ratio, seed=args.seed,
                val_chrom=args.val_chrom, test_chrom=args.test_chrom, batch_size=cfg.machine.batch_size,
                num_workers=cfg.machine.num_workers, num_devices=cfg.machine.num_devices,
                effective_batch_size=(cfg.machine.batch_size * cfg.machine.num_devices
                                      * cfg.training.accumulate_grad_batches),
                optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
                training=OmegaConf.to_container(cfg.training, resolve=True))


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
        fields = shared_settings + ("stage", "mask_ratio", "cohort_input", "seed")
        if any(previous.get(field) != spec[field] for field in fields):
            raise ValueError("Held-out evaluation settings differ from the mouse checkpoint")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if getattr(args, "score_splits", False):
            from .distributed import score_splits
            if previous.get("contexts") != spec["contexts"] or previous.get("loader") != spec["loader"]:
                raise ValueError("Split scoring must use the original profiles and loader")
            details = {"epoch": ckpt["epoch"] + 1, "global_step": ckpt["global_step"]}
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


def uses_collapsed_labels(stage, keys):
    """Identify Table S2 metadata for validation without partitioning the training set."""
    aging = [key for key in keys if key.startswith("aging%2F")]
    return (stage == "pretrain" and bool(aging)
            and all(key.startswith("aging%2Fcollapsed%2F") for key in aging))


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
    from .experiment import primary_process, snapshot

    if (a.devices is not None and a.devices < 1) or (a.workers is not None and a.workers < 1):
        raise ValueError("Devices and persistent workers must be positive")
    if a.devices and a.devices > 1 and a.stage != "pretrain":
        raise ValueError("Distributed execution is supported for pretraining")
    if a.loader == "auto":
        shared = (a.store / "shared" / "manifest.json").is_file()
        a.loader = "shared" if shared and a.stage == "pretrain" else "upstream"
    if a.loader == "shared" and (a.stage != "pretrain" or not (a.store / "shared" / "manifest.json").is_file()):
        raise ValueError("Use a pretraining store prepared with python -m mouse_get.shared --store STORE")
    if getattr(a, "fixed_eval_masks", False) and a.loader != "shared":
        raise ValueError("Fixed evaluation masks require the shared ATAC loader")
    if getattr(a, "score_splits", False) and (a.loader != "shared" or not a.fixed_eval_masks):
        raise ValueError("Split scoring requires the shared loader and fixed evaluation masks")
    if a.val_chrom == a.test_chrom or (a.batch_size is not None and a.batch_size < 2):
        raise ValueError("Use distinct held-out chromosomes and a batch size of at least two")
    if a.resume and not a.fit:
        raise ValueError("Use --resume only to continue a fit")
    if a.stage == "pretrain" and a.mouse_checkpoint:
        raise ValueError("Pretraining starts from random initialization")
    if a.fit and a.stage == "finetune" and not (a.mouse_checkpoint or a.resume):
        raise ValueError("Supply --mouse-checkpoint for expression fine-tuning")
    if a.fit and not a.resume and (a.output / "mouse-get" / a.name / "checkpoints").exists():
        raise ValueError("Choose a new run name or resume the matching mouse checkpoint")
    provenance = json.loads((a.store / "provenance.json").read_text())
    if provenance["assembly"] != "mm10" or provenance["cluster_order_sha256"] != ORDER_SHA256:
        raise ValueError("Expected an mm10 export with the pinned GET vocabulary")
    if a.loader == "shared":
        from .shared import shared_axes
        names, available, chromosomes = shared_axes(a.store, provenance["n_peaks"])
    else:
        if not (a.store / "regions.zarr").is_dir():
            raise ValueError("The upstream loader needs regions.zarr. Use --loader shared for the portable pretraining export.")
        root = zarr.open_group(str(a.store / "regions.zarr"), mode="r")
        names = root["motif_names"][:].tolist()
        available = sorted(root["atpm"].array_keys())
        chromosomes = {name.split(":")[0] for name in root["peak_names"][:]}
    if hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest() != ORDER_SHA256:
        raise ValueError("Unexpected motif columns or order")
    keys = a.contexts.split(",") if a.contexts else available
    if not keys or not set(keys).issubset(available) or len(keys) != len(set(keys)):
        raise ValueError("Select distinct context keys from the store")
    if not {a.val_chrom, a.test_chrom}.issubset(chromosomes):
        raise ValueError("The store must include the chosen validation and test chromosomes")
    cohorts = {key.split("%2F")[0] for key in keys}
    collapsed = uses_collapsed_labels(a.stage, keys)
    if (a.collapsed_aging or a.collapsed_aging_pilot) and not collapsed:
        raise ValueError("Collapsed aging requires pretraining with Table S2 collapsed aging contexts")
    if a.collapsed_aging_pilot and a.epochs is None:
        a.epochs = 2
    a.aging_mode = ("collapsed" if collapsed else "organ") if "aging" in cohorts else None
    mouse_atlas = cohorts & {"aging", "development"}
    if mouse_atlas and provenance.get("accessibility") != ATLAS_ACCESSIBILITY:
        message = f"Re-export mouse ATAC with the {ATAC_CUTOFF} cutoff on the full atlas before scaling"
        if a.fit or collapsed or a.evaluate_checkpoint:
            raise ValueError(message)
        warnings.warn(f"Inspecting a legacy store. {message} before training.")
    if (a.fit or collapsed) and mouse_atlas:
        contexts = read_tsv(a.store / "contexts.tsv").set_index("zarr_key", verify_integrity=True)
        if "observed_nuclei" not in contexts or not set(keys) <= set(contexts.index):
            raise ValueError("Re-export with observed nuclei counts to verify the ATAC depth cutoff")
        if not contexts.loc[keys, "observed_nuclei"].ge(MIN_ATAC_NUCLEI).all():
            raise ValueError(f"A selected ATAC context has fewer than {MIN_ATAC_NUCLEI} observed nuclei")
        if collapsed:
            if not {"label", "level"} <= set(contexts):
                raise ValueError("Re-export with Table S2 collapsed aging labels")
            selected_aging = contexts.loc[[key for key in keys if key.startswith("aging%2F")]]
            if not (selected_aging.level.eq("collapsed") &
                    selected_aging.label.isin(read_tsv(LABELS).collapsed_label)).all():
                raise ValueError("Aging context labels must match the collapsed main types in Table S2")
    if a.fit and "aging" in cohorts and not collapsed:
        roster = a.store / "aging-parents.tsv"
        if provenance.get("aging_parent_count") != 386 or not roster.is_file():
            raise ValueError("Use the 386-parent starting roster for catalog and export before fitting an aging store")
        if roster_digest(read_parents(roster, read_tsv(LABELS))) != provenance.get("aging_parents_sha256"):
            raise ValueError("The starting roster differs from the cohort recorded at export")
    if (a.fit or collapsed) and {"development", "aging"} <= cohorts:
        if provenance.get("atlas_union_sha256") != json.loads(UNION_SUMMARY.read_text())["joint_bed_sha256"]:
            raise ValueError("Re-export the mixed-cohort store from the development–aging union before training")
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
