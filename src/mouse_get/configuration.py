"""Hydra composition, checkpoint-derived settings and experiment provenance."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from .io import staged_directory, write_json
from .reference import ORDER_SHA256


@contextmanager
def isolated_hydra():
    """GET's load_config leaves a global Hydra context active. Preserve any caller's context."""
    previous = GlobalHydra.instance().hydra
    GlobalHydra.instance().clear()
    try:
        yield
    finally:
        GlobalHydra.instance().clear()
        if previous is not None:
            GlobalHydra.instance().initialize(previous)


def compose_experiment(overrides):
    # Exit this Hydra context before GET composes its own typed model config.
    with isolated_hydra(), initialize_config_module(config_module="mouse_get.conf", version_base="1.3"):
        cfg = compose(config_name="config", overrides=list(overrides))
    if cfg.experiment.stage == "pretrain" and cfg.experiment.normalize_target is None:
        cfg.experiment.normalize_target = ATLAS_ARGS["pretrain"]["args"]["normlize_target"]
    OmegaConf.resolve(cfg)
    return cfg


def options(cfg):
    action = cfg.action
    if action not in {"inspect", "forward", "fit", "evaluate", "score_splits"}:
        raise ValueError("Choose inspect, forward, fit, evaluate or score_splits")
    score = action in {"evaluate", "score_splits"}
    if score != bool(cfg.checkpoint):
        raise ValueError("Specify checkpoint only for evaluate or score_splits")
    if cfg.resume and cfg.pretrained:
        raise ValueError("Use one of resume or pretrained")
    if cfg.pretrained and action != "fit":
        raise ValueError("Use pretrained only for fine-tuning")
    if cfg.experiment.stage not in {"pretrain", "finetune"}:
        raise ValueError("Unknown GET training stage")
    if cfg.experiment.stage == "pretrain":
        if type(cfg.experiment.normalize_target) is not bool:
            raise ValueError("Use a boolean for experiment.normalize_target")
        if cfg.experiment.mask_sampling not in MASK_SAMPLING:
            raise ValueError("Choose fixed_count or bernoulli for experiment.mask_sampling")
    if cfg.data.loader not in {"auto", "shared", "upstream"}:
        raise ValueError("Unknown loader")
    if not cfg.name or Path(cfg.name).name != cfg.name or cfg.name in {".", ".."}:
        raise ValueError("Choose a run name without directory components")
    for number in (cfg.machine.devices, cfg.machine.batch_size, cfg.machine.workers):
        if type(number) is not int or number < 1:
            raise ValueError("Use positive integers for devices, batch_size and workers")
    if any(type(v) is not bool for v in (cfg.data.quantitative, cfg.machine.fp16, cfg.experiment.fixed_eval_masks)):
        raise ValueError("Use booleans for quantitative, fp16 and fixed_eval_masks")
    for field in (cfg.experiment.epochs, cfg.seed):
        if field is not None and type(field) is not int:
            raise ValueError("Use integer or null epochs and seed")
    if cfg.data.contexts is not None and (not OmegaConf.is_list(cfg.data.contexts) or not cfg.data.contexts):
        raise ValueError("Contexts must be a nonempty list of keys or null for all profiles")
    return argparse.Namespace(
        store=Path(cfg.data.store).resolve(), stage=cfg.experiment.stage,
        contexts=",".join(cfg.data.contexts) if cfg.data.contexts else None,
        val_chrom=cfg.data.val_chrom, test_chrom=cfg.data.test_chrom,
        seed=cfg.seed, loader=cfg.data.loader, quantitative=cfg.data.quantitative,
        batch_size=cfg.machine.batch_size, devices=cfg.machine.devices,
        workers=cfg.machine.workers, fp16=cfg.machine.fp16, epochs=cfg.experiment.epochs,
        name=cfg.name, output=Path(cfg.output).resolve(),
        fit=action == "fit", forward=action == "forward", score_splits=action == "score_splits",
        fixed_eval_masks=cfg.experiment.fixed_eval_masks,
        normalize_target=cfg.experiment.get("normalize_target"),
        mask_sampling=cfg.experiment.get("mask_sampling"),
        evaluate_checkpoint=Path(cfg.checkpoint).resolve() if score else None,
        mouse_checkpoint=Path(cfg.pretrained).resolve() if cfg.pretrained else None,
        resume=Path(cfg.resume).resolve() if cfg.resume else None,
        collapsed_aging=False, collapsed_aging_pilot=False,
    )


def primary_process():
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))) == 0


def snapshot(args, cfg, spec):
    """Keep user overrides, full GET settings and lineage together, once per launch."""
    if not primary_process():
        return
    root = args.output / "mouse-get" / args.name / "config"
    action = "resume" if args.resume else args.experiment.action
    destination = root / f"{action}-{os.environ.get('SLURM_JOB_ID', str(os.getpid()))}"
    with staged_directory(destination) as out:
        OmegaConf.save(args.experiment, out / "experiment.yaml", resolve=True)
        OmegaConf.save(cfg, out / "get.yaml", resolve=True)
        write_json(out / "overrides.json", args.overrides)
        write_json(out / "spec.json", spec)
        write_json(out / "runtime.json", {key: os.environ.get(key) for key in
                   ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "MOUSE_GET_REVISION")})


UPSTREAM_REVISION = "fb05735325350d83c104b5020e50b8ae8ebf13cb"
ATLAS_ARGS = json.loads((Path(__file__).with_name("resources") / "human-get-region-args.json").read_text())
MASK_SAMPLING = ("fixed_count", "bernoulli")


def objective_settings(spec):
    """Mouse checkpoints before the objective change used scaled targets and Bernoulli masks."""
    training = spec.get("training", {})
    return dict(normalize_target=training.get("normalize_target", False),
                mask_sampling=training.get("mask_sampling", "bernoulli"))


def check_objective(previous, current):
    if current.get("stage") != "pretrain":
        return
    expected = objective_settings(previous)
    if expected != objective_settings(current):
        raise ValueError("Pretraining objective differs from checkpoint. Replay with "
                         f"experiment.normalize_target={str(expected['normalize_target']).lower()} "
                         f"experiment.mask_sampling={expected['mask_sampling']}")


def reference_config(args, keys):
    import get_model
    from get_model.config.config import load_config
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
        with open_dict(cfg.training):
            cfg.training.normalize_target = getattr(args, "normalize_target", human["normlize_target"])
            cfg.training.mask_sampling = getattr(args, "mask_sampling", "fixed_count")
        if cfg.training.normalize_target:
            cfg.model._target_ = "mouse_get.historical.StandardizedRegionPretrain"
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
    cfg.machine.data_path = str(args.store.resolve())
    cfg.machine.codebase = str(Path(get_model.__file__).resolve().parent)
    cfg.log_image, cfg.eval_tss = False, not pretrain
    with open_dict(cfg.training):
        if getattr(args, "fixed_eval_masks", False):
            cfg.training.fixed_eval_masks = True
        cfg.training.checkpoint_monitor = "val_loss"
        cfg.training.schedule_epochs = human["epochs"]
        cfg.training.layer_decay = human.get("layer_decay", 1.0)
        cfg.training.warmup_steps = human["warmup_steps"]
    return cfg


def experiment_spec(args, cfg, keys, provenance):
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
