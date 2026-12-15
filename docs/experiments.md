# Configuring and checking mouse GET experiments

The reference path uses Hydra's Compose API. Install the [pinned GET environment and prepared inputs](genome-pretraining.md#install-and-check-the-inputs). Run commands from the checkout root. The installed `mouse-get-run` command and `python -m mouse_get.experiment` share one entry point. Inspection is the default action and never initializes the optimizer.

```bash
export MOUSE_GET_STORE="$PWD/data/genome-265-ac05/mm10-reference"
export MOUSE_GET_OUTPUT="$PWD/runs"
export MOUSE_GET_REVISION="$(git rev-parse HEAD)"
mouse-get-run --help
mouse-get-run experiment=pilot machine=distributed
mouse-get-run experiment=pilot machine=distributed action=forward
```

## What controls a run

[config.yaml](../src/mouse_get/conf/config.yaml) composes the following groups. Select a file by its name without `.yaml`. Override individual fields with dotted keys, for example `machine.devices=2`. The environment variables above supply path defaults. Command-line path overrides take precedence.

| Group or key | Choices and effects |
| --- | --- |
| [experiment](../src/mouse_get/conf/experiment) | `pretrain` uses the released milestone of 800 epochs. `single_pilot` stops at 10. `pilot` stops at 3 with repeatable evaluation masks. `finetune` needs an expression store and a mouse pretraining checkpoint for a fresh fit. |
| [machine](../src/mouse_get/conf/machine) | `single` uses one GPU and eight windows per batch. `distributed` uses four GPUs and sixteen windows per rank. Both use two loader workers per rank and FP32. |
| [data](../src/mouse_get/conf/data) | `atlas` selects all profiles. The loader resolves to the shared store for pretraining when present. The default validation and test chromosomes are chr10 and chr11. |
| `action` | `inspect` validates inputs, `forward` runs CPU inference, `fit` optimizes, `evaluate` scores the test chromosome by feature or promoter, and `score_splits` computes aggregate pretraining MSE on the three complete splits. |
| `checkpoint`, `pretrained`, `resume` | Use `checkpoint` for evaluation, `pretrained` to initialize fine-tuning and `resume` to restore an interrupted fit. Use only trusted checkpoints. |
| `name`, `output`, `seed` | A run name is a single directory component. Each new fit needs its own name. A null seed inherits the released seed of zero. |

[Configuration code](../src/mouse_get/configuration.py) first composes the mouse settings in a scoped Hydra context. It then uses GET's own Hydra loader for the stage's typed model and dataset defaults. The [archived checkpoint arguments](../src/mouse_get/resources/human-get-region-args.json) supply the optimizer, global batch, mask ratio, warmup and schedule. Short runs change the stop epoch only. Gradient accumulation derives from the global batch divided by the number of devices and per-device batch size. Invalid layouts fail before training.

This uses Compose without Hydra's working-directory changes, sweep launcher or automatic output paths. The mouse entry point handles configuration history explicitly. Data preparation and the separate early baseline retain their existing command-line interfaces. The [reference workflow](reference-workflow.md) documents the upstream versions and preprocessing choices.

## Four-GPU pilot on Insomnia

See the [completed run and its three split losses](ddp-pilot.md) for the tested settings and observed behavior.

Use `ssh -J pcssh "$USER@insomnia.rcs.columbia.edu"` to reach the submit host. With the staged environment and paths set, verify the request first. The second command submits three epochs from random weights on all 265 profiles and scores the selected checkpoint.

```bash
sbatch --test-only scripts/insomnia_ddp.sbatch --fit-and-score
sbatch scripts/insomnia_ddp.sbatch --fit-and-score
```

The [job script](../scripts/insomnia_ddp.sbatch) requests one node with four GPUs, 16 CPU cores and 72 GiB host RAM for up to two hours. One Slurm task receives the GPUs. The [launcher](../scripts/ddp_env.sh) uses torchrun to create one worker per device with Slurm’s original device mask. A [preflight](../scripts/check_ddp_devices.py) checks the device count on every rank and verifies a collective sum over NCCL before loading GET. Lightning then synchronizes gradients through NCCL. With four ranks, four accumulation steps and 16 windows per rank, a global update uses 256 windows. The pilot uses a fresh run directory ending in the Slurm job ID.

The complete training split contains 245,543 windows. During fitting, GET drops incomplete batches, leaving 245,504 windows and 959 full updates per epoch. Validation retains 14,848 of 14,893 windows per pass. It runs at the midpoint and end of each epoch. Training masks are random. The pilot seeds validation masks by experiment seed, split and window index. The same validation window always receives the same mask across passes and rank layouts. Checkpoint selection uses validation loss exclusively.

## Read the results

For job ID `JOB_ID`, inspect `mouse-get-ddp-JOB_ID.log` and `$MOUSE_GET_OUTPUT/mouse-get/mouse-265-ddp-JOB_ID/`.

| Output under the run directory | Interpretation |
| --- | --- |
| `config/<action>-<job_id>/` | The composed mouse config, GET config, overrides, data and optimizer specification, revision and Slurm identifiers. A local invocation uses its PID. |
| `csv_logs/lightning_logs/version_*/metrics.csv` | `train_epoch_loss` averages all training batches over ranks as the model changes. `train_loss` samples progress. `val_loss` is the distributed mean used for selection. |
| `loss-trend.tsv` | Summary of logged training samples and validation checks. The sample mean can differ from the all-batch epoch loss. |
| `checkpoints/best.ckpt`, `checkpoints/last.ckpt` | Lowest validation loss and most recent completed epoch, respectively. |
| `distributed.json` | Physical device names, local device IDs, update counts, peak allocated tensor memory and SHA-256 of the final model parameters on each rank. A mismatch fails the job. |
| `split-scores.json` | Checkpoint selection, window and masked-region counts, profile coverage, masked MSE and training-mean baseline for each complete split. |

[Scoring code](../src/mouse_get/distributed.py) loads the best checkpoint after fitting. It partitions indices by rank without padding and retains partial batches. Each rank sums squared errors and masked-element counts. The global MSE is their ratio across all masked positions and 283 features. A feature-wise mean predictor uses every position in the training split to fit its means, then scores the same masked positions as GET. Full validation MSE can differ slightly from the selection loss due to the final batches and weighting. Compare the three frozen-checkpoint losses against their own baselines. Use the changing training loss to assess optimization.

The pilot inspects chr11 once after selection. Reserve a new independent evaluation for future confirmatory comparisons if pilot test results influence model changes. As in the released GET loader, feature scaling uses profile maxima before chromosome splitting. The held-out split tests reconstruction on different chromosomes within the same profiles.

## Reuse and extension

* Use `experiment=pretrain machine=distributed action=fit` for a new full run. Use the [full-run template](../scripts/pretrain.sbatch) under Slurm. The pilot job stops after three epochs.
* Use `experiment=finetune data.store=/path/to/mm10-expression pretrained=/path/to/last.ckpt action=fit` for mouse expression prediction. The [RNA runbook](reference-runbook.md) explains data requirements.
* The older `python -m mouse_get.reference_run` flags remain supported and share the same input checks, optimizer and trainer. The `mouse-get pretrain` subcommand runs an earlier compact baseline.
