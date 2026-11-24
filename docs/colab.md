# Submit the individual-PWM baseline with Colab CLI

For the 282-cluster GET model, use the [reference runbook](reference-runbook.md). This page reproduces the earlier 1,245-PWM experiment.

The prepared panel archive is `data/colab_panel.tar.gz` in the preprocessing workspace. It contains `atlas/` and `rna/`. Transfer it directly from that host or copy it to the machine where you use the CLI. For a larger input set, follow the [data preparation guide](data.md).

## Stage a GPU session

Run these on the machine with the source checkout and panel archive. The source archive works with a private repository and requires only Google sign-in for the Colab session. See the [Google Colab CLI documentation](https://github.com/googlecolab/google-colab-cli).

```bash
uv tool install google-colab-cli
colab new -s mouse-get --gpu L4

git archive --format=tar.gz -o /tmp/mouse-get-source.tar.gz HEAD
colab upload -s mouse-get /tmp/mouse-get-source.tar.gz /content/mouse-get-source.tar.gz
colab upload -s mouse-get data/colab_panel.tar.gz /content/colab_panel.tar.gz
colab exec -s mouse-get --timeout 0 <<'PY'
from pathlib import Path
import subprocess
import sys

for name, target in (("mouse-get-source", "mouse-get"), ("colab_panel", "panel")):
    destination = Path("/content") / target
    destination.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", f"/content/{name}.tar.gz", "-C", destination], check=True)

install = subprocess.run([sys.executable, "-m", "pip", "install", "-e", "/content/mouse-get[train]"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(install.stdout)
install.check_returncode()
PY
```

Use `colab drivemount` for persistent checkpoints. For a larger archive, place it in your Drive and extract it into the VM's local `/content/panel` after mounting. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

```bash
colab drivemount -s mouse-get
export PANEL=/content/panel
export RUNS=/content/drive/MyDrive/mouse-get-runs
```

## Preflight and start from scratch

The local `scripts/submit_colab.sh` wrapper runs the command on the VM and streams output back to your terminal. The dry run checks CUDA, the input data and all three chromosome splits using a forward pass. It writes zero checkpoints.

```bash
scripts/submit_colab.sh mouse-get pretrain --bundle "$PANEL/atlas" --output "$RUNS/pretrain" \
  --validation-chrom chr10 --test-chrom chr11 --device cuda --dry-run
```

Submit pretraining when ready. All remaining chromosomes are used for training. The settings below are a starting configuration for the prepared panel.

```bash
scripts/submit_colab.sh mouse-get pretrain --bundle "$PANEL/atlas" --output "$RUNS/pretrain" \
  --validation-chrom chr10 --test-chrom chr11 --device cuda \
  --epochs 20 --batch-size 16 --steps 1000 --eval-steps 200
```

The run directory contains `last.pt`, `best.pt`, and `history.json`. `best.pt` uses minimum validation loss. `result.json` records held-out test metrics. To resume, repeat the same command with `--resume "$RUNS/pretrain/last.pt"` and set `--epochs` to the desired total. Preserve both checkpoint files and the original atlas bundle.

## Fit and evaluate expression models

Run these after pretraining completes. Development and aging use different expression scales, so fit separate models with the same pretrained encoder and chromosome split. Change `COHORT` to run the other cohort.

```bash
COHORT=development
# COHORT=aging
scripts/submit_colab.sh mouse-get finetune --bundle "$PANEL/atlas" --rna "$PANEL/rna" \
  --cohort "$COHORT" --pretrained "$RUNS/pretrain/best.pt" \
  --output "$RUNS/expression-$COHORT" --validation-chrom chr10 --test-chrom chr11 \
  --device cuda --epochs 10 --batch-size 16

scripts/submit_colab.sh mouse-get predict --bundle "$PANEL/atlas" --rna "$PANEL/rna" \
  --checkpoint "$RUNS/expression-$COHORT/best.pt" --split test --device cuda \
  --output "$RUNS/expression-$COHORT/test_predictions.tsv"
```

For a preflight of the expression data before pretraining, add `--dry-run` to `finetune` and omit `--pretrained`. It checks the expression head with random weights. Resume an interrupted expression run by adding `--resume "$RUNS/expression-$COHORT/last.pt"` to its original command and reusing the same pretraining checkpoint.

Run `colab stop -s mouse-get` when finished with the session.
