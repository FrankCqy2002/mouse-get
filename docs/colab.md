# Submit with Google Colab CLI

The prepared panel archive is `data/colab_panel.tar.gz` in the preprocessing workspace. It contains `atlas/` and `rna/`. Transfer it directly from that host or copy it to the machine where you use the CLI. For a larger input set, follow [the data preparation guide](data.md).

## Stage a GPU session

Run these on the machine with the source checkout and panel archive. The source archive works with a private repository and does not require GitHub credentials on the VM. The official CLI prompts for Google sign-in during setup. See the [Google Colab CLI documentation](https://github.com/googlecolab/google-colab-cli).

```bash
uv tool install google-colab-cli
colab new -s mouse-get --gpu L4

git archive --format=tar.gz -o /tmp/mouse-get-source.tar.gz HEAD
colab upload -s mouse-get /tmp/mouse-get-source.tar.gz /content/mouse-get-source.tar.gz
colab upload -s mouse-get data/colab_panel.tar.gz /content/colab_panel.tar.gz
colab ssh -s mouse-get -- 'mkdir -p /content/mouse-get /content/panel &&
  tar -xzf /content/mouse-get-source.tar.gz -C /content/mouse-get &&
  tar -xzf /content/colab_panel.tar.gz -C /content/panel &&
  cd /content/mouse-get && python -m pip install -e ".[train]"'
```

For a larger archive, place it in your Drive, run `colab drivemount -s mouse-get`, then extract it into the VM's local `/content/panel`. Use `colab drivemount` for persistent checkpoints. The commands below use `MyDrive/mouse-get-runs` so the checkpoints survive the VM. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

```bash
colab drivemount -s mouse-get
colab ssh -s mouse-get
```

## Preflight and start from scratch

Run the following on the VM. The dry run checks CUDA, the input data and all three chromosome splits using a forward pass. It writes no checkpoints.

```bash
export PANEL=/content/panel
export RUNS=/content/drive/MyDrive/mouse-get-runs

python -m mouse_get pretrain --bundle "$PANEL/atlas" --output "$RUNS/pretrain" \
  --validation-chrom chr10 --test-chrom chr11 --device cuda --dry-run
```

Submit pretraining when ready. All remaining chromosomes are used for training. The defaults in this example are a starting configuration for the prepared panel.

```bash
python -m mouse_get pretrain --bundle "$PANEL/atlas" --output "$RUNS/pretrain" \
  --validation-chrom chr10 --test-chrom chr11 --device cuda \
  --epochs 20 --batch-size 16 --steps 1000 --eval-steps 200
```

The run directory contains `last.pt`, `best.pt`, and `history.json`. `best.pt` uses minimum validation loss. `result.json` records the held-out test metrics. To resume, repeat the same command with `--resume "$RUNS/pretrain/last.pt"` and set `--epochs` to the desired total. Preserve both checkpoint files and the original atlas bundle.

## Fit and evaluate expression models

Run these after pretraining completes. Development and aging use different expression scales, so the two commands fit separate models with the same pretrained encoder and chromosome split. Change `COHORT` to run the other cohort.

```bash
COHORT=development
# COHORT=aging
python -m mouse_get finetune --bundle "$PANEL/atlas" --rna "$PANEL/rna" \
  --cohort "$COHORT" --pretrained "$RUNS/pretrain/best.pt" \
  --output "$RUNS/expression-$COHORT" --validation-chrom chr10 --test-chrom chr11 \
  --device cuda --epochs 10 --batch-size 16

python -m mouse_get predict --bundle "$PANEL/atlas" --rna "$PANEL/rna" \
  --checkpoint "$RUNS/expression-$COHORT/best.pt" --split test --device cuda \
  --output "$RUNS/expression-$COHORT/test_predictions.tsv"
```

For a preflight of the expression data before pretraining, add `--dry-run` to `finetune` and omit `--pretrained`. It checks the expression head with random weights. Resume an interrupted expression run by adding `--resume "$RUNS/expression-$COHORT/last.pt"` to its original command and reusing the same pretraining checkpoint.

Exit the remote shell and run `colab stop -s mouse-get` when finished with the session.
