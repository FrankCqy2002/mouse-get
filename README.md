# Mouse GET

The primary workflow uses non-overlapping 500-bp mm10 peaks derived from the published development and aging ATAC atlases, the 282 similarity-clustered motif features from human GET, and the original GET region transformer. The motif occurrences, accessibility measurements and expression labels come from mouse. Pretraining starts with random weights.

The aging catalog uses the organ-level names and collapsed labels in the published Table S2. Production aging pretraining starts from the authors’ 386-parent subtype cohort before applying the GET depth cutoff. A complete named roster is still needed. The [annotation audit](docs/aging-paper-reconciliation.md) reconciles the released labels and shows which parents have direct evidence. The launcher uses GET’s Zarr sampler and the archived human atlas schedule.

- [Human-to-mouse workflow and comparison plan](docs/reference-workflow.md) traces the published study, the original preprocessing repository, the current PBMC tutorial and the decisions for these two mouse atlases.
- [Build the reference inputs and run on Google Colab CLI](docs/reference-runbook.md) covers motif scoring, accessibility, strand-specific labels, validation and the commands for later training.
- The [genome-wide peak BED](src/mouse_get/resources/mm10-development-aging.bed.gz) contains 1,443,619 regions. It preserves 1,340,936 published aging MACS3 summits and adds 102,683 development centers estimated from pooled insertions. The [build summary](src/mouse_get/resources/mm10-development-aging.json) records the counts and source checksums.

## Earlier individual-PWM experiment

The `mouse-get prepare`, `mouse-get pretrain` and `scripts/submit_colab.sh` entry points implement the earlier compact transformer with 1,245 HOCOMOCO v14 PWM features, fixed intervals and separate expression heads. Use these to reproduce that exploratory baseline. The reference implementation uses the `mouse_get.reference*` modules in the runbook. [Baseline data guide](docs/data.md) · [Baseline Colab guide](docs/colab.md)

The repository contains the code, test intervals and documentation. The mouse stores and prepared arrays stay on the preprocessing host. The original model and its usage terms are available from the authors. [GET repository](https://github.com/GET-Foundation/get_model) · [Fu et al., Nature](https://doi.org/10.1038/s41586-024-08391-z)
