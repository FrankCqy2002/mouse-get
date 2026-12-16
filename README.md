# Mouse GET

Mouse GET pretrains the GET region transformer from random weights on mouse chromatin accessibility and motif features. The [joint mm10 BED](src/mouse_get/resources/mm10-development-aging.bed.gz) contains **1,493,934 non-overlapping 501-bp peaks**. This preserves the published mouse aging coordinates. The main human fetal–adult GET atlas uses 400 bp.

## Start here

All **265 profiles** share one peak list and one motif matrix. Each example uses the accessible peaks of one profile. GET shuffles the resulting training windows together for a single model, with no quotas by source.

New reference pretraining runs use the [historical GET reconstruction objective](docs/experiments.md#historical-pretraining-objective). Each window masks exactly **100 of 200 peaks**. Only the loss targets are standardized per feature within each window. Existing stores work unchanged.

The [four-GPU pilot with standardized targets](docs/standardized-pilot.md) completed three epochs and scored all 285,633 windows. Validation MSE fell at every check. The selected checkpoint scored slightly worse than the training-mean baseline on all splits. The [first four-GPU pilot](docs/ddp-pilot.md) and the single-GPU pilot below used a different loss scale.

Use the [Hydra experiment guide](docs/experiments.md) for pretraining, fine-tuning and evaluation. To inspect the prepared data without fitting, use the [pinned environment](docs/genome-pretraining.md#install-and-check-the-inputs) and run the following from the project root.

```bash
python -m mouse_get.experiment experiment=pilot machine=distributed
```

The [single-GPU Insomnia pilot](docs/genome-pretraining.md#pilot-on-insomnia) completed ten epochs in **6 h 23 min on one RTX A6000**, including a partial replay. The [compute comparison with human GET](docs/genome-pretraining.md#measured-single-gpu-throughput) gives timing and full-run projections. The [pilot results](docs/genome-pretraining.md#ten-epoch-loss-and-checkpoint-results) show validation loss against a simple baseline and identify the saved step. The [genome-wide pretraining guide](docs/genome-pretraining.md) also covers the 265-profile inputs, CPU checks and direct GPU and Slurm launches. Training requires an explicit fit action.

| Split | Pretraining windows | Profiles represented |
| --- | ---: | ---: |
| Train, excluding chr10 and chr11 | 245,543 | 265 |
| Validation, chr10 | 14,893 | 265 |
| Reserved test, chr11 | 25,197 | 265 |

[Windows per profile](docs/genome-windows.tsv) · [Smaller execution pilot](docs/atac-pilot.md)

The [validation diagnosis](docs/reconstruction-diagnosis.md) compares frozen checkpoints to a visible-peak average, checks chromosome separation and measures how much loss is unavoidable when all masked peaks in a window receive the same prediction.

## How the mouse training peaks are selected

1. Keep all 1,340,936 published 501-bp mouse aging peaks on chr1–chr19 and chrX. Call MACS3 summits independently on the original ATAC insertions of all 140 developmental L3 profiles. Require the summit base to fall in a published developmental interval. A broad interval can contribute several summits. [Summit recovery and checks](docs/reference-workflow.md#how-developmental-summits-are-recovered)
2. Center a 501-bp window on each summit. Exclude overlaps with aging and process the remaining candidates by increasing MACS3 p-value, keeping a window if it clears all earlier winners. This adds **152,998 developmental coordinates**. [Additions BED](docs/development-additions.bed.gz) · [Per-L3 audit](docs/development-summit-audit.tsv) · [Build summary](src/mouse_get/resources/mm10-development-aging.json)
3. For each pseudobulk with **at least 1,000 observed ATAC nuclei**, keep joint peaks with **accessibility score > 0.05** in that profile. A peak can pass in any profile regardless of where it was first called. Calculate `log10(1 + 100000 × peak insertions / total in-peak insertions)` over the full joint BED before scaling or selecting pilot regions. Group 200 consecutive accessible peaks on one chromosome into each example. Each peak has 282 mm10 motif-cluster scores in human GET order and one accessibility value. [Mouse and human score distributions](docs/accessibility-comparison.pdf)

Of the 284 available profiles, 265 qualify. **1,320,769 distinct peaks** pass the accessibility cutoff in at least one qualifying profile. The [pretraining pilot](docs/atac-pilot.md) uses 40 of those profiles and 30,000 candidate peaks for an execution check.

A separate organ-level design starts from the aging authors’ 386-parent subtype cohort. It still requires a complete named roster and corresponding organ-specific profiles. The [annotation audit](docs/aging-paper-reconciliation.md) documents which parents have direct evidence.

- [Human-to-mouse workflow and comparison plan](docs/reference-workflow.md) traces the published study, the original preprocessing repository, the current PBMC tutorial and the decisions for these two mouse atlases.
- [Build inputs and launch on a GPU host](docs/reference-runbook.md) covers motif scoring, accessibility, strand-specific labels, validation and the commands for later training.

## Earlier individual-PWM experiment

The `mouse-get prepare` and `mouse-get pretrain` entry points implement the earlier compact transformer with 1,245 HOCOMOCO v14 PWM features, fixed intervals and separate expression heads. Use these to reproduce that exploratory baseline. The reference implementation uses the `mouse_get.reference*` modules in the runbook. [Baseline data guide](docs/data.md)

See [contributor guidance](CONTRIBUTING.md) for module responsibilities and tests. The repository contains code, test intervals and documentation. Large inputs and run artifacts stay on the preprocessing host and Insomnia. The original model and its usage terms are available from the authors. [GET repository](https://github.com/GET-Foundation/get_model) · [Fu et al., Nature](https://doi.org/10.1038/s41586-024-08391-z)
