# What the mouse GET reconstruction loss measures

This report covers the earlier scaled-target pilots. New pretraining runs use the [historical human GET objective](experiments.md#historical-pretraining-objective). Compare losses only within the same target scale.

[Four-GPU pilot](ddp-pilot.md) · [Measurements](reconstruction-diagnosis.json) · [Inference code](../src/mouse_get/diagnose.py) · [Distance probe](../src/mouse_get/position_probe.py)

**The selected checkpoint uses visible context, but a simple visible-peak average beats it on both splits.** The higher chr10 loss is largely explained by differences in the targets themselves. The current reconstruction head predicts one vector for all masked peaks in each window. About **87% of the train-to-validation MSE gap** is the difference in the within-window variance that such a head cannot reconstruct.

## Comparing the same frozen weights on both splits

Insomnia job `14446502` used one RTX PRO 6000 to replay the selected epoch 2 checkpoint from run `14445628`. All 245,543 training windows and 14,893 validation windows were evaluated with the same masks as the previous four-GPU scoring run. The original losses were reproduced to within 10⁻¹². Training masks during optimization had been stochastic. No optimization steps were run in this check.

| Predictor or diagnostic | Training MSE | chr10 MSE |
| --- | ---: | ---: |
| Training feature means | 0.00242725 | 0.00251340 |
| GET at update 1,918 | 0.00243208 | 0.00250023 |
| GET with shuffled context | 0.00248701 | 0.00258763 |
| GET with training bias correction | 0.00240167 | 0.00246924 |
| Visible mean in each window | 0.00237587 | 0.00243636 |
| Linear visible predictor | **0.00236709** | **0.00242880** |
| Mathematical floor for a shared prediction, using hidden targets | 0.00232861 | 0.00238789 |

* GET loss is 2.80% higher on validation than on training. For the constant feature means, the gap is 3.55%. GET trails those means by 0.20% on training and beats them by 0.52% on chr10. This pattern gives little evidence for conventional overfitting.
* Within each window, the maximum absolute discrepancy between masked predictions was **zero** over 24,549,831 training and 1,489,004 validation masked rows. On the first 16 windows of each split, reversing the sequence and aligning the predictions changed values by less than 0.000004. Replacing all masked inputs with a constant left predictions unchanged. The targets matched the original masked rows exactly in those checks.
* Even perfect knowledge of the hidden mean would lower the chr10 feature-mean baseline by only 4.99% with this head. GET captures 10.5% of that possible reduction. The linear visible predictor captures 67.4%. This shows room for improvement within the existing architecture.
* Permuting predictions among comparable windows raises validation MSE by 3.50%. Correcting for the average training error of each output lowers it by 1.24%, closing 43% of the gap to the linear predictor. Systematic prediction offsets obscure some of the context signal. The constant ATAC feature contributes only 0.0024% of total validation error.
* A separate distance probe reduced chr10 MSE by 0.00000472, or 0.19% of GET's loss, and improved 183 of 282 motif features. Local position contains some useful information. The visible-mean control points to a larger immediate opportunity in estimating window-level composition.

## Across saved checkpoints

The replay uses identical validation windows and masks for all three saved states. The shuffling penalty is the percentage increase over that checkpoint's validation loss when predictions are reassigned to other windows with the same mask count.

| Checkpoint | Updates | Saved learning rate | chr10 MSE | Shuffling penalty |
| --- | ---: | ---: | ---: | ---: |
| Four GPUs, epoch 2 | 1,918 | 0.00000750 | 0.00250023 | 3.50% |
| Four GPUs, epoch 3 | 2,877 | 0.00001125 | 0.00251686 | 3.98% |
| Earlier single GPU, middle of epoch 10 | 9,119 | 0.00003562 | 0.00247211 | 5.89% |

The saved scheduler and optimizer counters agree. The four-GPU run stopped after 7.5% of its 38,360-step warmup. The older checkpoint is from a [separate run](genome-pretraining.md#ten-epoch-loss-and-checkpoint-results) with different batching and random validation masks during selection. Its loss improves on the feature means by 1.64% on these fixed masks. It still trails the visible mean. These comparisons do not establish convergence or a causal effect of learning rate, training duration or GPU count.

### Why validation loss rose from epoch 2 to epoch 3

Insomnia job `14446523` replayed all three checkpoints on one RTX A6000. Each used the same random sample of 8,192 training windows without replacement (seed 0, original mask indices) and all 14,893 validation windows. For each feature, the error in predicting the hidden mean can be split into the square of the average error across windows and the variance of the remaining error. This separates a systematic offset from errors in tracking how the hidden mean varies between windows.

| chr10 metric | Epoch 2 | Epoch 3 | Earlier single GPU, epoch 10 midpoint |
| --- | ---: | ---: | ---: |
| Within-window error floor | 0.00238789 | 0.00238789 | 0.00238789 |
| Mean squared feature offset | 0.00003207 | 0.00005616 | 0.00003670 |
| Remaining error in predicting window means | 0.00008027 | 0.00007281 | 0.00004751 |
| Raw MSE, sum of the three terms | 0.00250023 | 0.00251686 | 0.00247211 |
| MSE after subtracting offsets estimated on the training sample | 0.00246924 | 0.00246175 | 0.00243600 |

**The larger feature offsets more than explain the increase in raw loss.** Squared offsets rose 75.1% while the remaining error in predicting window means fell 9.3%. The same pattern occurred in the training sample, with a rise of 82.9% and a fall of 7.9%, respectively. The decomposition describes each split using its own targets. The final row is a separate predictive check that uses only the training sample to estimate corrections. Under that correction, chr10 MSE falls 0.30% from epoch 2 to epoch 3. The corrections were calculated offline and left model weights and checkpoint selection unchanged.

The origin of the offsets is unresolved. Two consecutive checkpoints during warmup cannot distinguish transient optimizer fluctuations from a persistent calibration problem. The earlier single-GPU checkpoint nearly matches the visible mean after correction, while the linear visible predictor remains stronger.

## Split integrity

The audit covered every training and validation window from all 265 profiles. Each window stays on a single chromosome and contains 200 sorted, 501-bp peaks. The audit counted 1,043,945 distinct training peak IDs and 63,493 validation peak IDs, with **zero shared IDs**. All validation windows are on chr10. Training excludes chr10 and chr11. The fractions of nonzero motif entries are 27.00% in training and 27.25% in validation. All inputs checked were finite.

This is a held-out chromosome within known profiles. The peak atlas and profile-specific scaling maxima were constructed before splitting, as in the [input pipeline](genome-pretraining.md#what-enters-training). These checks cannot establish generalization to new cell types or to RNA prediction. The diagnosis left chr11 untouched.

## How the model sees a window

The pinned [GET region forward pass](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/model/model.py#L499-L540) takes 200 rows of 282 motif features plus binary accessibility. It embeds each row and replaces each selected row with the same learned vector. The [encoder](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/model/transformer.py#L301-L368) receives no position embedding or genomic distance bias in this path. Coordinates supplied by the loader are unused. Equal queries have equal attention outputs. The shared linear head therefore gives the same prediction for all hidden rows of a window in evaluation mode. Different windows can still yield different predictions.

For one feature and one window, suppose the hidden targets are `y`, their mean is `m` and the model predicts `p` for each. The exact identity is

    mean((y − p)²) = mean((y − m)²) + (m − p)²

The first term is an error floor for **any** prediction shared across hidden peaks. It uses the hidden answers and serves only as a mathematical bound. The second term measures how well the model estimates the window's hidden mean. Both terms are weighted by the actual number of masked rows, then averaged over 283 features. Overlapping windows count repeated appearances. All retained peaks have binary ATAC equal to one, so this channel carries no within-window variation.

### What the controls isolate

* **Feature means** average every training position per feature, including visible and hidden rows. Each prediction is constant across the entire split.
* **Visible mean** copies each window's mean of the visible peaks. **Linear visible** uses a separate intercept and slope for each feature to predict its hidden mean from its visible mean. These are estimated from training moments alone, weighted by masked count.
* **Shuffled context** rotates prediction vectors among windows with identical mask counts, using seed 0. This breaks the link to the visible peaks while preserving the weighted prediction distribution. Singleton groups stay fixed. This is a sensitivity control, with one permutation and no claim of statistical significance.
* **Bias correction** subtracts each feature's mean prediction error on the training masks from the same checkpoint's outputs. No validation targets enter the correction.
* **Position probe** takes the nearest visible peak by base-pair distance for each masked peak, breaking ties toward the lower coordinate. For each motif it centers those neighbor scores over the masked slots within the window, giving a vector `z` that sums to zero. A single coefficient per motif is estimated as `sum(z × y) / sum(z²)` on training only. The reduction from adding `b × z` to any shared prediction is `mean(2 × b × z × y − b² × z²)`. The shared prediction cancels because the correction sums to zero. The probe measures one simple source of local signal. It cannot bound what a transformer with position information could learn.

## Relation to human GET

The [archived human arguments](../src/mouse_get/resources/human-get-region-args.json) specify `normlize_target=True`. The [historical engine](https://github.com/GET-Foundation/get_model/blob/72f0b57006df510990c082e6759ef51e9dd3f36a/engine.py#L69-L94) standardizes each feature across all 200 positions before extracting the masked targets. The [historical mask generator](https://github.com/GET-Foundation/get_model/blob/72f0b57006df510990c082e6759ef51e9dd3f36a/dataset/augmentation.py#L47-L68) selects exactly 100 positions. The mouse pilot analyzed here followed the newer release, using loader-scaled values directly and independent 50% mask draws. Switching target units changes the loss scale. It does not supply information that distinguishes masked peaks. The exact source revision of the human training run is unknown. The symmetry checks here apply to the pinned region implementation and the mouse checkpoints.

## Implications for the next pilot

1. Keep this configuration as the released-code control. During validation log the MSE above the shared prediction floor, feature-wise squared bias, and the visible-mean baseline on the same masks. Estimate offsets from a fixed training sample at each check and track both raw and corrected loss well into warmup. A useful first milestone is beating the visible mean consistently across checkpoints.
2. For a closer historical comparison, isolate standardized targets and exact-size masks in a separate run. Compare each objective against its own controls. Raw losses across target scales are incomparable.
3. If the goal is to recover individual peaks, evaluate adding relative genomic distances while keeping the same masking, data, batch size and update budget. Compare this change separately from target normalization. Check whether predictions differ within windows, whether chr10 improves over the visible baseline, and whether the effect transfers to a downstream task. Keep test data out of tuning.

## Reproduce the checks

Use the [pilot environment](genome-pretraining.md#access-the-staged-project). These commands use the Hydra pilot and distributed data settings, seed 0 and fixed evaluation masks. The first command uses the shared arrays on CPU. Each Slurm command requests one GPU on Insomnia and writes `diagnose-JOBID.json`. Omit `--older` if the earlier single-device run is unavailable. Only load trusted local checkpoints. None of the commands update weights or score chr11.

```bash
python -m mouse_get.position_probe --store data/genome-265-ac05/mm10-reference \
    --output data/genome-265-ac05/position-probe.json
sbatch scripts/insomnia_diagnose.sbatch \
    --run runs/mouse-get/mouse-265-ddp-14445628 \
    --older runs/mouse-get/mouse-265-pilot/checkpoints/best.ckpt
sbatch --time=00:15:00 scripts/insomnia_diagnose.sbatch --bias-audit \
    --run runs/mouse-get/mouse-265-ddp-14445628 \
    --older runs/mouse-get/mouse-265-pilot/checkpoints/best.ckpt
```
