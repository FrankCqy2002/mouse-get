"""Compose a mouse experiment with Hydra, then run the pinned GET region pipeline."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from .io import staged_directory, write_json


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


def main():
    from .reference_run import execute

    overrides = sys.argv[1:]
    if overrides == ["--help"]:
        print("mouse-get-run [experiment=pretrain|pilot|finetune] [machine=single|distributed] "
              "[action=inspect|forward|fit|evaluate|score_splits] [key=value ...]")
        print(OmegaConf.to_yaml(compose_experiment([])))
        return
    config = compose_experiment(overrides)
    args = options(config)
    args.experiment = config
    args.overrides = overrides
    execute(args)


if __name__ == "__main__":
    main()
