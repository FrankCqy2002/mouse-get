# Four-GPU pilot with the historical GET objective

**Validation loss fell at all six checks. The selected model still trailed the training-mean predictor on every split.** These three epochs show that the distributed pipeline works with standardized targets. They provide little evidence of useful reconstruction beyond simple predictors.

[Measurements and rank checksums](standardized-pilot.json) · [Source revision](https://github.com/FrankCqy2002/mouse-get/tree/236effedea67ab3777b5ae778c3baedca83a7de4) · [Objective and launch instructions](experiments.md#historical-pretraining-objective)

## Training and model selection

On 15 December 2026, Insomnia job `14447758` started from random weights on the integrated mm10 atlas with all 265 profiles. Each example hid exactly 100 of 200 accessible peaks. The encoder received loader-scaled inputs. The reconstruction loss used targets standardized per feature across all 200 rows. Training masks were redrawn and validation masks were fixed by window index, split and seed 0.

| Epoch | Training MSE over all batches | chr10 midpoint MSE | chr10 endpoint MSE | Total updates |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.93540281 | 0.81838608 | 0.81810451 | 959 |
| 2 | 0.81834400 | 0.81808192 | 0.81807238 | 1,918 |
| 3 | 0.81830895 | 0.81803358 | **0.81802660** | 2,877 |

The first logged training loss was 2.117692 at update 25. All logged losses were finite. The training column averages the entire epoch as weights change. Each validation check uses the same 14,848 windows in complete batches. On those windows zero prediction gives 0.81800171. Both `best.ckpt` and `last.ckpt` recorded the end of epoch 3 with matching optimizer and scheduler counters.

## Frozen checkpoint on complete splits

After selection on chr10 the scoring job loaded `best.ckpt` and evaluated every window, including the 45 remaining validation windows. The table reports masked MSE averaged across 283 features. The last column is 100 × (GET / baseline − 1). Positive values favor the baseline.

| Split | Windows | GET MSE | Training-mean MSE | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Training | 245,543 | 0.81832524 | 0.81828946 | +0.0044% |
| Validation, chr10 | 14,893 | 0.81801057 | 0.81798570 | +0.0030% |
| Test, chr11 | 25,197 | 0.81825027 | 0.81819127 | +0.0072% |

The baseline averages standardized target values over all training positions. It is effectively zero. A second control fits one slope and intercept per feature on the fixed training masks. It predicts the mean standardized hidden target from the mean of the visible **input** values in that window. It scores **0.81737992** on all chr10 windows. Its inputs exclude the hidden rows and the statistics used to standardize targets. To reproduce the control, regress each hidden mean on its visible mean across all 245,543 training windows, using zero slope for constant features. Broadcast the resulting prediction to the 100 hidden rows per validation window and compute the same MSE.

The [shared prediction head](reconstruction-diagnosis.md#how-the-model-sees-a-window) gives the same output for every hidden position within a window. Even using the true hidden mean would yield 0.81386485 on chr10, about 0.50% below zero prediction. This bound helps interpret small changes in loss. The model completed 7.5% of the 38,360-update warmup. Longer training could change the comparison. Compare future runs against controls in the same target units, since the [earlier pilot](ddp-pilot.md) used a different scale. Chr11 has now been scored for both pilots and should stay out of tuning.

## Execution and artifacts

* Four RTX PRO 6000 Blackwell Server Edition GPUs on one node ran NCCL distributed training with 16 windows per GPU, four accumulation steps, FP32 and a global batch of 256. All four ranks produced identical final parameter checksums.
* Fit took 11 min 48 s for 736,512 training windows including validation and checkpoint writes, about 1,040 windows/s. The allocation lasted 15 min 03 s including preflight and scoring, about 1.00 GPU-hour. Peak tensor allocation was about 3.84 GiB per GPU and peak host RSS was 58.4 GiB.
* Under the Insomnia project, `runs/mouse-get/mouse-265-ddp-14447758/` contains the saved Hydra configurations, logs, distributed verification, split scores and checkpoints. The fitting and scoring specifications matched. The earlier runs remain separate.
