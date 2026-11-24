# Mouse GET

Mouse GET adapts the region-based [General Expression Transformer](https://github.com/GET-Foundation/get_model) workflow to the local mouse development and aging atlases. It builds mm10 region features from mouse transcription factor PWMs and pooled ATAC counts, initializes a PyTorch transformer from random weights, and pretrains it by reconstructing masked regions. After pretraining, separate gene-expression heads can be fitted for development and aging using the mouse checkpoint.

Start with the [Google Colab CLI runbook](docs/colab.md) to submit the prepared panel. The [data preparation guide](docs/data.md) covers source files, context selection, RNA alignment, and rebuilding the bundle.

| Command | Purpose |
| --- | --- |
| `mouse-get catalog` | Build an ATAC manifest from the two local projects |
| `mouse-get prepare` | Export candidate regions, HOCOMOCO features, and ATAC to a portable bundle |
| `mouse-get prepare-rna` | Align expression targets to the bundle |
| `mouse-get pretrain` | Learn a mouse encoder from random initialization |
| `mouse-get finetune` | Initialize from a mouse encoder and fit the expression model |
| `mouse-get predict` | Export held-out expression predictions as TSV |

Install the training CLI with `python -m pip install -e '.[train]'` on Python 3.10 or newer. Each command has `--help`. The training and inference stages use PyTorch and run on Linux CPU or CUDA. BPCells and genome references are needed on the preprocessing host.

The architecture follows the masked region objective and shared expression encoder of upstream GET, with a mouse motif vocabulary, quantitative accessibility, explicit position inputs, and smaller default dimensions for Colab. The model and bundle use their own formats and have no dependency on human checkpoints. The upstream reference is [GET at revision fb05735](https://github.com/GET-Foundation/get_model/tree/fb05735325350d83c104b5020e50b8ae8ebf13cb). The original method is described in [Fu et al., Nature](https://doi.org/10.1038/s41586-024-08391-z).

The repository contains the workflow. Prepared arrays and checkpoints are local artifacts.
