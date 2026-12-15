"""Compose a mouse experiment with Hydra, then run the pinned GET region pipeline."""
import sys

from omegaconf import OmegaConf

from .configuration import compose_experiment, options


def main():
    from .reference_run import execute

    overrides = sys.argv[1:]
    if overrides == ["--help"]:
        print("mouse-get-run [experiment=pretrain|pilot|single_pilot|finetune] [machine=single|distributed] "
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
