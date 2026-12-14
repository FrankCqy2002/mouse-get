# Mouse GET

Mouse GET pretrains the GET region transformer from random weights on mouse chromatin accessibility and motif features. The [joint mm10 BED](src/mouse_get/resources/mm10-development-aging.bed.gz) contains **1,443,366 non-overlapping 501-bp peaks**. This preserves the published mouse aging coordinates. The main human fetal–adult GET atlas uses 400 bp.

## How the mouse training peaks are selected

1. Start with the published ATAC calls on chr1–chr19 and chrX. Keep each aging MACS3 summit. For each merged developmental L3 interval, estimate one center from the strongest 200-bp insertion window pooled across all 140 L3 profiles. [Worked example](docs/reference-workflow.md#how-the-developmental-center-is-estimated)
2. Include the central base and 250 bp on each side. Keep the 1,340,936 aging anchors, then add 102,430 non-overlapping developmental candidates in descending insertion count. Human peak calling ranked all candidates by significance. The two mouse releases lack comparable p-values, so the mouse merge gives aging coordinates priority. [Build summary](src/mouse_get/resources/mm10-development-aging.json) · [Human atlas Methods](https://escholarship.org/content/qt7z7914tt/qt7z7914tt_noSplash_6b9f5b210f1c6910806e102dc7ed9921.pdf#page=16)
3. For each pseudobulk with **at least 1,000 observed ATAC nuclei**, keep joint peaks with positive insertion counts. Group 200 consecutive accessible peaks on one chromosome into each example. Each peak has 282 mm10 motif-cluster scores in human GET order and one accessibility value.

Across the current stores, 132 of 144 aging Table S2 collapsed main types and 133 of 140 developmental L3 types qualify. The [pretraining pilot](docs/atac-pilot.md) uses 40 of those profiles and 3,000 peaks for an execution check.

The organ-level production design starts from the aging authors’ 386-parent subtype cohort. It still requires a complete named roster and corresponding organ-specific profiles. The [annotation audit](docs/aging-paper-reconciliation.md) documents which parents have direct evidence.

- [Human-to-mouse workflow and comparison plan](docs/reference-workflow.md) traces the published study, the original preprocessing repository, the current PBMC tutorial and the decisions for these two mouse atlases.
- [Build the reference inputs and run on Google Colab CLI](docs/reference-runbook.md) covers motif scoring, accessibility, strand-specific labels, validation and the commands for later training.

## Earlier individual-PWM experiment

The `mouse-get prepare`, `mouse-get pretrain` and `scripts/submit_colab.sh` entry points implement the earlier compact transformer with 1,245 HOCOMOCO v14 PWM features, fixed intervals and separate expression heads. Use these to reproduce that exploratory baseline. The reference implementation uses the `mouse_get.reference*` modules in the runbook. [Baseline data guide](docs/data.md) · [Baseline Colab guide](docs/colab.md)

The repository contains the code, test intervals and documentation. The mouse stores and prepared arrays stay on the preprocessing host. The original model and its usage terms are available from the authors. [GET repository](https://github.com/GET-Foundation/get_model) · [Fu et al., Nature](https://doi.org/10.1038/s41586-024-08391-z)
