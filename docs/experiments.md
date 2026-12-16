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
| `experiment.normalize_target` | Pretraining targets inherit `true` from the archived human checkpoint. Use `false` to predict loader-scaled features. |
| `experiment.mask_sampling` | `fixed_count` shuffles exactly 100 masked positions among 200. `bernoulli` samples each position independently with probability 0.5. |
| [machine](../src/mouse_get/conf/machine) | `single` uses one GPU and eight windows per batch. `distributed` uses four GPUs and sixteen windows per rank. Both use two loader workers per rank and FP32. |
| [data](../src/mouse_get/conf/data) | `atlas` selects all profiles. The loader resolves to the shared store for pretraining when present. The default validation and test chromosomes are chr10 and chr11. |
| `action` | `inspect` validates inputs, `forward` runs CPU inference, `fit` optimizes, `evaluate` scores the test chromosome by feature or promoter, and `score_splits` computes aggregate pretraining MSE on the three complete splits. |
| `checkpoint`, `pretrained`, `resume` | Use `checkpoint` for evaluation, `pretrained` to initialize fine-tuning and `resume` to restore an interrupted fit. Use only trusted checkpoints. |
| `name`, `output`, `seed` | A run name is a single directory component. Each new fit needs its own name. A null seed inherits the released seed of zero. |

[Configuration code](../src/mouse_get/configuration.py) first composes the mouse settings in a scoped Hydra context. It then uses GET's own Hydra loader for the stage's typed model and dataset defaults. The [archived checkpoint arguments](../src/mouse_get/resources/human-get-region-args.json) supply the optimizer, global batch, mask ratio, warmup and schedule. Short runs change the stop epoch only. Gradient accumulation derives from the global batch divided by the number of devices and per-device batch size. Invalid layouts fail before training.

This uses Compose without Hydra's working-directory changes, sweep launcher or automatic output paths. The mouse entry point handles configuration history explicitly. Data preparation and the separate early baseline retain their existing command-line interfaces. The [reference workflow](reference-workflow.md) documents the upstream versions and preprocessing choices.

## Historical pretraining objective

All three pretraining presets use the [archived target definition and mask generator](reference-workflow.md#which-reconstruction-loss-and-sampler-run) by default. No data rebuild is needed. For each example, keep the original loader-scaled input and calculate

```text
target = (input − window_mean) / (window_sample_SD + 0.000001)
```

Compute those statistics independently for each of 283 features across **all 200 rows** in FP32. The sample variance divides by 199. The binary ATAC input stays at one and its target becomes zero. The model sees only the original visible inputs and learned mask tokens. Select the 100 hidden target rows and average squared errors over all their features. The [target adapter](../src/mouse_get/historical.py) changes no model parameters. [Fixed-count masks](../src/mouse_get/masking.py) are redrawn during training. The pilot's repeatable validation masks are a separate setting. Expression fine-tuning retains its own labels and TSS masks.

**Verification.** On the integrated mm10 store, one training and one validation window per profile matched the historical implementation across all 14,999,000 target entries. Training masks matched the archived generator under identical NumPy seeds. MSE agreed exactly for identical predictions. The CPU forward pass for 16 windows produced 1,600 × 283 predictions and targets. No model fit was needed.

To measure the objective on all chr10 windows without weights or a training run, set `MOUSE_GET_STORE` as above and run

```bash
python scripts/check_pretraining_targets.py
```

| Fixed chr10 masks, seed 0 | Integrated atlas |
| --- | ---: |
| Windows | 14,893 |
| Masked peaks including repeated appearances | 1,489,300 |
| Zero predictor MSE | 0.81798569 |
| Lower bound for a shared prediction per window | 0.81386485 |

The [shared mask-token limitation](reconstruction-diagnosis.md#how-the-model-sees-a-window) still applies. Even predicting the true hidden mean would improve on zero by only 0.504% under these masks. The bound uses hidden answers and cannot serve as a deployable predictor. Compare new runs to their own zero or training-mean baselines. The earlier loss values near 0.0025 are in different units.

### Replaying the earlier pilots

New fits start from random weights. Each run records the normalization and mask settings in its configuration and checkpoint. Resuming or scoring with a different objective raises an error. To reproduce a checkpoint from the first pilots, append both overrides to the original Hydra command, keeping its run name and machine settings.

```text
experiment.normalize_target=false experiment.mask_sampling=bernoulli
```

The equivalent compatibility flags are `--no-normalize-target --mask-sampling bernoulli`. The frozen checkpoint diagnostic reads the objective from the saved run and rejects mixed objectives. For standardized targets, it fits the linear baseline from visible **input** means and training target means. It omits the direct visible-mean baseline because full-window standardization would expose hidden information to that predictor. The original distance probe is scoped to the earlier scaled-target pilot.

## Four-GPU pilot on Insomnia

The [standardized pilot](standardized-pilot.md) used the following launcher and the historical objective. The [first four-GPU pilot](ddp-pilot.md) used the earlier objective.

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

[Scoring code](../src/mouse_get/distributed.py) loads the best checkpoint after fitting. It partitions indices by rank without padding and retains partial batches. Each rank sums squared errors and masked-element counts. The global MSE is their ratio across all masked positions and 283 features. A feature-wise mean predictor averages every training position in the configured target units and scores the same masked positions as GET. For standardized targets that mean is zero up to floating-point rounding. Full validation MSE can differ slightly from the selection loss due to the final batches and weighting. Compare the three frozen-checkpoint losses against their own baselines. Use the changing training loss to assess optimization.

The pilot inspects chr11 once after selection. Reserve a new independent evaluation for future confirmatory comparisons if pilot test results influence model changes. As in the released GET loader, feature scaling uses profile maxima before chromosome splitting. The held-out split tests reconstruction on different chromosomes within the same profiles.

## Reuse and extension

* Use `experiment=pretrain machine=distributed action=fit` for a new full run. Use the [full-run template](../scripts/pretrain.sbatch) under Slurm. The pilot job stops after three epochs.
* Use `experiment=finetune data.store=/path/to/mm10-expression pretrained=/path/to/last.ckpt action=fit` for mouse expression prediction. The [RNA runbook](reference-runbook.md) explains data requirements.
* The older `python -m mouse_get.reference_run` flags remain supported and share the same input checks, optimizer and trainer. The `mouse-get pretrain` subcommand runs an earlier compact baseline.
