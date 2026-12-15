# Four-GPU mouse GET pilot

This report covers the earlier scaled-target pilots. New pretraining runs use the [historical human GET objective](experiments.md#historical-pretraining-objective). Compare losses only within the same target scale.

**The distributed run passed the systems checks. After three warmup epochs, the selected model performed about as well as a feature-wise training mean.** Test MSE was 0.39% higher than the baseline. This pilot establishes that the full data, training, checkpoint and scoring paths work together. It provides no clear evidence of improved test prediction.

[Measurements and parameter checksums](ddp-pilot.json) · [Source revision](https://github.com/FrankCqy2002/mouse-get/tree/de7776f5b0de15d5274a02960d160d9aa20c3d68) · [Reproduction guide](experiments.md#four-gpu-pilot-on-insomnia)

The [follow-up validation analysis](reconstruction-diagnosis.md) reproduces training and chr10 scores on a single GPU and compares the model to predictors using the visible peaks in each window.

## Loss during optimization

Insomnia job `14445628` started from random weights on 15 December 2026. It used all 265 profiles, the integrated mm10 input and the same 85,484,059-parameter GET region architecture as the [single-GPU pilot](genome-pretraining.md#ten-epoch-loss-and-checkpoint-results). The 40-epoch warmup and 1,600-epoch schedule were unchanged. The first logged training MSE was 1.311927 at update 25.

| Epoch | Training MSE, all batches | chr10 midpoint | chr10 endpoint | Completed updates |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.12212795 | 0.00277527 | 0.00250710 | 959 |
| 2 | 0.00243686 | 0.00251002 | **0.00249969** | 1,918 |
| 3 | 0.00244593 | 0.00252971 | 0.00251630 | 2,877 |

Training loss dropped rapidly during epoch 1, then leveled off. The lowest validation loss occurred at the end of epoch 2. Both the training mean and the validation endpoint rose slightly in epoch 3. Validation masks were fixed per window. Each optimizer update used exactly 256 windows. The large, repeated midpoint-to-endpoint increase seen previously did not recur. The change in masks, batch layout and hardware prevents attribution to one cause.

## Complete splits at the same checkpoint

The scoring phase loaded `best.ckpt` from update 1,918 and evaluated all 285,633 windows. Chr11 was first scored after checkpoint selection. Lower mean squared error is better. The percentage is 100 × (GET MSE / baseline MSE − 1), so negative values favor GET.

| Split | Profiles | Windows | Masked regions | GET MSE | Mean predictor MSE | Relative change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 265 | 245,543 | 24,549,831 | 0.00243208 | 0.00242725 | +0.20% |
| Validation, chr10 | 265 | 14,893 | 1,489,004 | 0.00250023 | 0.00251340 | −0.52% |
| Test, chr11 | 265 | 25,197 | 2,518,796 | 0.00233411 | 0.00232513 | +0.39% |

The mean predictor uses a separate mean for each of 283 features, fit exclusively on training positions. Both predictors were scored on identical masked rows within each split. Masked region counts include repeated appearances in overlapping windows. The online validation loss averages complete batches over 14,848 windows. The frozen score includes all 14,893 and weights by masked elements, explaining the small difference. Test loss is numerically lower than validation loss for both predictors. This makes the comparison to the baseline on each chromosome essential.

These are losses for masked ATAC and motif reconstruction. The shared atlas and profile-specific feature scaling precede chromosome splitting. Generalization to new cell types or RNA expression requires separate experiments. For decisions about model changes, use chr10. A later study influenced by these test results should reserve independent data for its final evaluation.

## Distributed execution

* The completed job used four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs on a single node, 16 CPU cores and 72 GiB host memory. Host RSS peaked at 58.3 GiB. Peak PyTorch tensor allocation was 3.83–3.84 GiB per GPU.
* Lightning used NCCL distributed data parallelism, FP32, 16 windows per rank and four accumulation steps. Training processed 245,504 windows per epoch after dropping incomplete batches. All four ranks completed 2,877 updates with identical SHA-256 digests of the final parameters.
* The fit took 13 min 27 s for 736,512 training windows, about 913 windows/s including fit initialization, validation and checkpoint writes. The successful allocation took 17 min 59 s including the preflight and complete scoring, about 1.20 GPU-hours. The earlier single-device run used different hardware. A comparison on the same device model would be needed to measure parallel scaling.
* Two earlier allocations stopped before optimization after the four Slurm tasks saw fewer than four GPUs. Together they consumed 147 seconds of allocation time. A single Slurm task with [torchrun](https://lightning.ai/docs/pytorch/2.6.4/reference/accelerators/gpu_intermediate), preserving the scheduler's device mask, passed the rank-sum check and ran successfully. The job logged performance warnings about stream synchronization and unused-parameter checks. No nonfinite loss or rank disagreement was observed.
* `last.ckpt` saved the end of epoch 3, separately from `best.ckpt`. Both counters were verified from the checkpoint metadata. The trajectory was uninterrupted. Each run records its Hydra presets, overrides, effective GET configuration and data specification.
