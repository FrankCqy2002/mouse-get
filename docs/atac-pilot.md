# Two-atlas mouse GET pretraining pilot

The December 2026 pilot uses the [per-L3 MACS3 summit build](reference-workflow.md#how-developmental-summits-are-recovered) with mouse ATAC alone and initializes the pinned GET region model with random weights. Count nuclei from each profile's QC record after matching cells to insertions. Include a context when its observed count is at least 1,000.

| Current BPCells release | Profiles | Pass | Excluded | Observed nuclei retained |
| --- | ---: | ---: | ---: | ---: |
| Aging, Table S2 collapsed main types pooled across tissues | 144 | 132 | 12 | 6,677,177 |
| Development, L3 types pooled across stages | 140 | 133 | 7 | 3,934,292 |
| Total atlas-specific profiles | 284 | 265 | 19 | 10,611,469 |

The pilot takes the 20 largest eligible profiles from each atlas so both datasets contribute and computation stays small. This favors abundant types. It uses the first 1,000 retained union peaks on each of chr1 (train), chr10 (validation) and chr11 (reserved test). Each 501-bp peak has 282 mm10 Vierstra archetype scores in GET order. ATAC supplies feature 283. The upstream sampler constructs windows of 200 accessible peaks. The planned two pilot epochs exercise masking, accumulation, validation and checkpoint writing with archived optimizer settings and the modern GET loss. The small genomic sample and short run support an execution check. Genome-wide biological comparisons require a larger run.

At seed 0 the panel yields 339 training windows, 319 validation windows and 316 reserved test windows. Every profile contributes to every split. With the upstream microbatch of eight, the training loader has 42 complete microbatches per epoch. Accumulation over 32 microbatches gives two optimizer updates per epoch, including the final partial accumulation. The first update has zero learning rate under the archived warmup. Across all 40 profiles, 2,996 to 3,000 of the 3,000 peaks have positive insertion counts. Of these peaks, 2,992 are accessible in all 40 profiles and eight in 39 profiles. Binary ATAC therefore supplies almost identical peak sets across contexts. The median span of a 200-peak window is 0.253 Mb. The CPU preflight took zero optimizer steps. [Comparison with the paper, human checkpoint and released loader](reference-workflow.md)

## Stage on Colab

Run these commands from the mouse-get checkout on the preprocessing host. Use the regenerated `pilot-1000-macs3-501bp` archive. The older `pilot-1000-501bp` export has different coordinates. The pilot archive contains the peak-aligned arrays, context counts and provenance. The separate source archive carries the matching launcher. [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)

```bash
uv tool install google-colab-cli
colab new -s mouse-get-pilot --gpu L4
colab drivemount -s mouse-get-pilot
git archive --format=tar.gz -o /tmp/mouse-get-pilot-source.tar.gz HEAD
colab upload -s mouse-get-pilot /tmp/mouse-get-pilot-source.tar.gz /content/source.tar.gz
colab upload -s mouse-get-pilot data/pilot-1000-macs3-501bp/pilot-inputs.tar.gz /content/inputs.tar.gz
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
  --collapsed-aging-pilot --epochs 2 --fit --name pilot-1000-macs3-501bp --output /content/drive/MyDrive/mouse-get-runs
PY
```

Look for finite training and validation losses and a saved `mouse-get/pilot-1000-macs3-501bp/checkpoints/last.ckpt`. Stop the runtime with `colab stop -s mouse-get-pilot` after checking the persisted outputs.

## Rebuild on the preprocessing host

Run from the repository root, alongside the two atlas projects. Set `ORDER` to `tutorials/human_motif_cluster_id` in the upstream checkout at the commit above. The local indexed motif slice covers the pilot bounds. The [reference runbook](reference-runbook.md#2-score-motifs-and-pool-atac) documents how to retrieve that slice from the mm10 release.

```bash
export PYTHONPATH="$PWD/src"
PY=../mouse_aging/script/.venv/bin/python
W=data/pilot-rebuild-macs3-501bp
ASSETS=data/summits-501
"$PY" -m mouse_get catalog --development-root ../mouse_development --aging-root ../mouse_aging \
  --aging-level collapsed --min-cells 1000 --output "$W/catalog.tsv"
"$PY" -m mouse_get catalog --development-root ../mouse_development --aging-root ../mouse_aging \
  --aging-level collapsed --min-cells 1000 --max-contexts-per-cohort 20 --output "$W/pilot.tsv"
gzip -dc src/mouse_get/resources/mm10-development-aging.bed.gz | \
  awk '($1=="chr1" || $1=="chr10" || $1=="chr11") && ++n[$1]<=1000' > "$W/pilot.bed"
"$PY" -m mouse_get.reference --assembly mm10 --peaks "$W/pilot.bed" \
  --track "$ASSETS/mm10.pilot.archetypes.bed.gz" --cluster-order "$ORDER" \
  --contexts "$W/pilot.tsv" --out "$W/mm10-reference"
tar -czf "$W/pilot-inputs.tar.gz" -C "$W" mm10-reference
```

The coverage TSV includes all 284 source profiles. The full catalog contains all 265 eligible contexts. The pilot manifest contains 40. Organ-level training from the paper's 386 aging parents still needs their verified identities and organ-resolved insertion profiles. Genome-wide training also needs the complete mm10 motif and context accessibility export over all 1,493,934 peaks. RNA pairing enters at expression fine-tuning. [Organ-level annotation audit](aging-paper-reconciliation.md)
