# Two-atlas mouse GET pretraining pilot

The December 2026 pilot uses the [per-L3 MACS3 summit build](reference-workflow.md#how-developmental-summits-are-recovered) with mouse ATAC alone and initializes the pinned GET region model with random weights. Count nuclei from each profile's QC record after matching cells to insertions. Include a context when its observed count is at least 1,000.

| Current BPCells release | Profiles | Pass | Excluded | Observed nuclei retained |
| --- | ---: | ---: | ---: | ---: |
| Aging, Table S2 collapsed main types pooled across tissues | 144 | 132 | 12 | 6,677,177 |
| Development, L3 types pooled across stages | 140 | 133 | 7 | 3,934,292 |
| Total atlas-specific profiles | 284 | 265 | 19 | 10,611,469 |

The pilot uses the 20 largest eligible profiles from each atlas by observed nuclei. It favors abundant types. Pool insertions within each profile on the complete **1,493,934-peak** catalogue. Keep a peak only when `log10(1 + 100000 × peak insertions / total in-peak insertions) > 0.05`. Zero excluded values, divide by the profile maximum across the full catalogue, then take the pilot coordinates. This order preserves the same accessible peaks at a locus in the pilot and genome-wide exports. [Human and mouse distributions](accessibility-comparison.pdf)

The [three intervals](pilot-intervals.bed) each contain 10,000 consecutive 501-bp peaks. We chose stretches where all 40 profiles can form 200-peak windows within GET’s 5 Mb limit. These signal-rich intervals serve as an execution check. Their spans and retention rates do not estimate genome-wide performance. Each retained peak has 282 mm10 Vierstra archetype scores in GET order and a binary ATAC channel set to one.

| Split at seed 0 | Chromosome | Profiles with windows | Windows | Median span |
| --- | --- | ---: | ---: | ---: |
| Train | chr1 | 40 | 372 | 1.63 Mb |
| Validation | chr10 | 40 | 544 | 1.46 Mb |
| Reserved test | chr11 | 40 | 622 | 1.19 Mb |

The 40 profiles have 40 distinct binary peak sets. Each retains 3,110–5,680 of the 30,000 candidate peaks. The CPU preflight returned a finite masked loss with zero optimizer steps. A submitted two-epoch pilot would use 46 complete microbatches of eight per epoch. Accumulating 32 microbatches gives two updates per epoch including the last partial accumulation. The first update has zero learning rate under the archived warmup. [Comparison with human GET](reference-workflow.md)

## Stage on Colab

Run these commands from the mouse-get checkout on the preprocessing host. Use `data/pilot-1000-macs3-501bp-ac05/pilot-inputs.tar.gz`. The launcher checks the accessibility rule and rejects the earlier unfiltered exports. The pilot archive contains the peak-aligned arrays, context counts and provenance. The separate source archive carries the matching launcher. [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)

```bash
uv tool install google-colab-cli
colab new -s mouse-get-pilot --gpu L4
colab drivemount -s mouse-get-pilot
git archive --format=tar.gz -o /tmp/mouse-get-pilot-source.tar.gz HEAD
colab upload -s mouse-get-pilot /tmp/mouse-get-pilot-source.tar.gz /content/source.tar.gz
colab upload -s mouse-get-pilot data/pilot-1000-macs3-501bp-ac05/pilot-inputs.tar.gz /content/inputs.tar.gz
colab exec -s mouse-get-pilot --timeout 0 <<'PY'
%%bash
set -eu
mkdir -p /content/mouse-get /content/inputs
tar -xzf /content/source.tar.gz -C /content/mouse-get
tar -xzf /content/inputs.tar.gz -C /content/inputs
python -m pip install -e '/content/mouse-get[reference]' 'get_model @ git+https://github.com/GET-Foundation/get_model.git@fb05735325350d83c104b5020e50b8ae8ebf13cb'
nvidia-smi
python -m mouse_get.reference_run --stage pretrain --store /content/inputs/mm10-reference --collapsed-aging-pilot
PY
```

## Submit the two-epoch pilot

The following is the training command. It saves the run and checkpoints under Google Drive.

```bash
colab exec -s mouse-get-pilot --timeout 0 <<'PY'
%%bash
set -eu
python -m mouse_get.reference_run --stage pretrain --store /content/inputs/mm10-reference \
  --collapsed-aging-pilot --epochs 2 --fit --name pilot-1000-macs3-501bp-ac05 --output /content/drive/MyDrive/mouse-get-runs
PY
```

Look for finite training and validation losses and a saved `mouse-get/pilot-1000-macs3-501bp-ac05/checkpoints/last.ckpt`. Stop the runtime with `colab stop -s mouse-get-pilot` after checking the persisted outputs.

## Rebuild on the preprocessing host

Run from the repository root, alongside the two atlas projects. Set `ORDER` to `tutorials/human_motif_cluster_id` in the upstream checkout at the commit above. The local indexed motif slice covers the pilot bounds. The [reference runbook](reference-runbook.md#2-score-motifs-and-pool-atac) documents how to retrieve that slice from the mm10 release.

```bash
export PYTHONPATH="$PWD/src"
PY=../mouse_aging/script/.venv/bin/python
W=data/pilot-rebuild-macs3-501bp-ac05
ASSETS=data/pilot-1000-macs3-501bp-ac05
mkdir -p "$W"
"$PY" -m mouse_get catalog --development-root ../mouse_development --aging-root ../mouse_aging \
  --aging-level collapsed --min-cells 1000 --output "$W/catalog.tsv"
"$PY" -m mouse_get catalog --development-root ../mouse_development --aging-root ../mouse_aging \
  --aging-level collapsed --min-cells 1000 --max-contexts-per-cohort 20 --output "$W/pilot.tsv"
bedtools intersect -u -a src/mouse_get/resources/mm10-development-aging.bed.gz \
  -b docs/pilot-intervals.bed > "$W/pilot.bed"
"$PY" -m mouse_get.reference --assembly mm10 --peaks "$W/pilot.bed" \
  --track "$ASSETS/mm10.ac05.archetypes.bed.gz" --cluster-order "$ORDER" \
  --contexts "$W/pilot.tsv" --out "$W/mm10-reference"
tar -czf "$W/pilot-inputs.tar.gz" -C "$W" mm10-reference
```

The coverage TSV includes all 284 source profiles. The full catalog contains all 265 eligible contexts. The pilot manifest contains 40. Organ-level training from the paper's 386 aging parents still needs their verified identities and organ-resolved insertion profiles. Genome-wide training also needs the complete mm10 motif and context accessibility export over all 1,493,934 peaks. RNA pairing enters at expression fine-tuning. [Organ-level annotation audit](aging-paper-reconciliation.md)
