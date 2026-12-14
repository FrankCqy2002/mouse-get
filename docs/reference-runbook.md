# Build and run the 282-cluster mouse GET

For the prepared 265 profiles, use the [genome-wide ATAC pretraining guide](genome-pretraining.md) or the [40-profile pilot](atac-pilot.md). Both use cross-tissue aging labels. The separate organ-level workflow below needs tissue-resolved aging stores.

The historical **500-bp three-context validation fixture** is `data/published-peaks-500/mouse-get-reference-pilot.tar.gz` on the preprocessing host. It contains `mm10-reference/` with three ATAC contexts and `mm10-expression/` with paired RNA. Use that fixture only to reproduce earlier loader checks. The current genome-wide [501-bp peak BED](../src/mouse_get/resources/mm10-development-aging.bed.gz) is included in the repository. The [scientific workflow](reference-workflow.md) specifies the human controls, QC and comparisons.

## 1. Select coordinates and biological units on the preprocessing host

Run from the mouse-get checkout. Use a fresh working directory for each build. The BPCells reader from the neighboring aging environment reads the original insertion stores. GET itself is needed on the training host and for the human parity check.

```bash
DEV=$(realpath ../mouse_development)
AGING=$(realpath ../mouse_aging)
PY="$AGING/script/.venv/bin/python"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
W="$PWD/data/reference-build"
mkdir -p "$W"
git clone https://github.com/GET-Foundation/get_model "$W/get_model"
git -C "$W/get_model" checkout --detach fb05735325350d83c104b5020e50b8ae8ebf13cb
ORDER="$W/get_model/tutorials/human_motif_cluster_id"
DEV_CSV="$DEV/raw/metadata/df_peak_by_L3_cell_type.csv"
GFF="$AGING/raw/reference/gencode.vM25.basic.annotation.gff3.gz"
DEV_RNA="$DEV/processed/p53_rna_2026-11-23"
"$PY" -m mouse_get catalog --development-root "$DEV" --aging-root "$AGING" --aging-level L2 \
  --output "$W/inventory.tsv"
ATLAS_BED="$PWD/src/mouse_get/resources/mm10-development-aging.bed.gz"
```

The inventory covers every available S2 label. Its sibling coverage TSV also includes groups below the cell cutoff or with no store. Aging `tissue` and `label` use the publication, while `geo_tissue` and `geo_label` identify the input annotation. The manuscript reports 386 parents but the published subtype results identify only a subset. The production block below requires the full author roster. [Annotation reconciliation](aging-paper-reconciliation.md)

For production, set `AGING_PARENTS` to the verified 386-row TSV of S2 identifiers. The following selects those parents first and then applies the threshold of at least 1,000 observed ATAC nuclei and checks store availability. The published-only training cohort has no verified final size yet.

```bash
PARENT_ARGS=(--aging-parents "${AGING_PARENTS:?Set AGING_PARENTS to the verified source roster}")
"$PY" -m mouse_get catalog --development-root "$DEV" --aging-root "$AGING" \
  "${PARENT_ARGS[@]}" --output "$W/catalog.tsv"
PEAKS="$ATLAS_BED"
cp "$W/catalog.tsv" "$W/contexts.tsv"
```

To build a **501-bp organ-level validation fixture**, use the inventory from the first block with the historical tissue-resolved stores. The current collapsed profiles support the [ATAC pilot](atac-pilot.md). The fixture below selects three contexts and the same 30,000 candidate peaks as the ATAC pilot.

```bash
PARENT_ARGS=()
awk -F '\t' 'NR==1 || ($2=="development" && ($4=="Fibroblasts" || $4=="Hepatocytes")) || ($1=="aging/Liver/Hepatocytes")' \
  "$W/inventory.tsv" > "$W/contexts.tsv"
bedtools intersect -u -a "$ATLAS_BED" -b docs/pilot-intervals.bed > "$W/pilot.bed"
PEAKS="$W/pilot.bed"
printf 'context_id\th5ad\trna_main_type\naging/Liver/Hepatocytes\t%s\tHepatocytes\n' \
  "$AGING/rna_seq/h5ad/GSE247719_PanSci_04_Liver_adata.h5ad" > "$W/aging_pairs.tsv"
```

### Reproduce the genome-wide peak BED

The aging reference comes from the feature coordinates in the study’s GEO H5AD files. The liver and lung exports agree byte for byte. The HTTP range reader belongs to the neighboring aging preprocessing project. A local H5AD can also be supplied. The developmental source is the published merged L3 table plus the 140 per-base insertion profiles. [Aging atlas](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/) · [Developmental atlas](https://pmc.ncbi.nlm.nih.gov/articles/PMC13081831/)

Use a separate MACS3 3.1.0 Python environment for summit calling. The workflow uses the compiled `FWTrack.add_loc_arrays` API from that version. It can stream insertions from a different Python environment running BPCells. The preprocessing host used Bioconda's Linux x86-64 build `macs3=3.1.0=py312h9639c01_0` with Python 3.12. This step is CPU-only. It uses the full insertion stores and requires scratch space for MACS3. The scheduler estimates memory per chromosome including temporary pileups. Tune the worker count and budget to the host.

```bash
AGING_URL=$(awk '/GSM8774005_Liver_peak_count.h5ad$/' "$AGING/raw/manifests/h5ad_urls.txt")
PYTHONPATH="$AGING/script:$PYTHONPATH" "$PY" scripts/extract_aging_peaks.py "$AGING_URL" "$W/aging.bed"
conda create -y -p "$W/macs-env" -c conda-forge -c bioconda python=3.12 macs3=3.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" scripts/development_summits.py --development "$DEV" --macs-python "$W/macs-env/bin/python" \
  --workers 4 --memory-mb 20000 --out "$W/calls"
"$PY" scripts/build_peak_union.py --development "$DEV_CSV" --development-summits "$W/calls" \
  --aging "$W/aging.bed" --chrom-sizes "$DEV/raw/reference/mm10.chrom.sizes" --out "$W/mm10-union"
gzip -dc "$ATLAS_BED" | cmp - "$W/mm10-union/joint-peaks.bed"
```

An interrupted call can resume with the same command and source manifest. Each completed chromosome is an atomic NPZ file in `calls/<subtype_uid>/`. Its `calls` array contains the MACS3 start, end, summit, pileup, −log10(p) and −log10(q) in that order. The merge checks the complete set of chromosome outputs against the insertion totals for every L3 profile. Keep the BED, metadata and all downstream feature matrices on the same version. The launcher checks the union hash before mixed-cohort training.

| Output under `mm10-union/` | Contents |
| --- | --- |
| `development-summits.bed.gz` | One base per recovered MACS3 summit with its L3 store ID in column four |
| `development-501.bed.gz` | Full-width candidates with summits inside published developmental intervals, before removing overlaps. Repeated coordinates across profiles are expected. |
| `development-additions.bed.gz` | Final developmental BED3 additions after competition |
| `joint-peaks.bed` | Sorted non-overlapping aging and developmental coordinates, ready for motif scoring and ATAC recounting |
| `winning-calls.tsv.gz` | Winning L3 type, original call, summit position, scores and published interval for each addition |
| `development-intervals.tsv.gz` | Candidate and addition counts by published developmental interval, including intervals with zero calls |
| `profile-audit.tsv` and `summary.json` | Per-profile dispositions, parameters, hashes and totals |

The [summit workflow](reference-workflow.md#how-developmental-summits-are-recovered) explains the analysis choices. The older `--development-centers` option is retained for reproducing the historical pooled-window build. Its coordinates and derived arrays are incompatible with this release.

## 2. Score motifs and pool ATAC

For production, stage the complete compressed BED and tabix index locally. The mm10 release lists approximately 8.9 GB for the BED. The index belongs beside it. Use the **archetype** track, version 1.0. The exporter checks the exact upstream order file hash. It assumes the supplied BED and track belong to the declared assembly. [Vierstra release](https://resources.altius.org/~jvierstra/projects/motif-clustering/releases/v1.0/)

```bash
BASE=https://resources.altius.org/~jvierstra/projects/motif-clustering/releases/v1.0
TRACK="$W/mm10.archetype_motifs.v1.0.bed.gz"
curl -fL --retry 3 "$BASE/mm10.archetype_motifs.v1.0.bed.gz" -o "$TRACK"
curl -fL --retry 3 "$BASE/mm10.archetype_motifs.v1.0.bed.gz.tbi" -o "$TRACK.tbi"
"$PY" -m mouse_get.reference --assembly mm10 --peaks "$PEAKS" \
  --track "$TRACK" --cluster-order "$ORDER" --contexts "$W/contexts.tsv" "${PARENT_ARGS[@]}" \
  --out "$W/mm10-reference"
```

For the pilot only, the exact same scores can be obtained by fetching one bounding interval per chromosome with tabix remote access. Execute this in place of the two full-track download lines, then run the same exporter with the resulting indexed file. The bounds file is named with a .bed suffix so tabix interprets it as zero-based, half-open BED. Keep the source URL, bounds and index together with the export.

```bash
set -o pipefail
TRACK="$W/mm10.pilot.archetypes.bed.gz"
awk 'BEGIN{OFS="\t"} {if (!($1 in lo) || $2<lo[$1]) lo[$1]=$2; if ($3>hi[$1]) hi[$1]=$3} END{for (c in lo) print c,lo[c],hi[c]}' \
  "$PEAKS" | sort -k1,1V > "$W/bounds.bed"
(cd "$W" && tabix -R bounds.bed "$BASE/mm10.archetype_motifs.v1.0.bed.gz") | bgzip -c > "$TRACK"
tabix -p bed "$TRACK"
```

For both mouse atlases, the exporter pools all stores for each context and computes `score = log10(1 + 100000 × count / T)`. The denominator `T` sums insertions over all 1,493,934 joint peaks, even when `--peaks` selects a small panel. Keep only **score > 0.05**, setting all other entries to zero. Divide by the full-catalogue maximum before selecting the export panel. A pilot limits motif scoring and output size but still reads the genome-wide insertion profiles. The upstream binary loader drops the zeros and sets channel 283 to one.

Within each new output directory, `regions.zarr/data` is the raw score matrix. `peak_names` and `motif_names` label both axes. `atpm/<encoded-context>` is the peak-aligned ATAC vector. `contexts.tsv` records the number of component stores, panel insertions (`peak_insertions`), full-catalogue insertions (`total_union_insertions`), passing panel peaks (`accessible_peaks`) and the encoding for context IDs. `provenance.json` records the scoring rule and file hashes. For storage planning, the uncompressed raw motif matrix is 1,128 bytes per peak independent of the number of contexts.

## 3. Build strand labels and validate input parity

For production fine-tuning, place the reviewed RNA pairings at `$W/aging_pairs.tsv`. Each row contains the selected ATAC `context_id`, the PanSci `h5ad` path and its exact `rna_main_type`. Pretraining uses the ATAC store from section 2 and needs no RNA pairs. [RNA pairing format](data.md)

```bash
"$PY" -m mouse_get.reference_rna --reference "$W/mm10-reference" \
  --contexts "$W/contexts.tsv" --gff "$GFF" \
  --development-expression "$DEV_RNA/expression_summary.h5" \
  --development-mapping "$DEV_RNA/rna_to_atac_mapping.tsv" \
  --aging-pairs "$W/aging_pairs.tsv" --reduction mean --out "$W/mm10-expression"
tar -czf "$W/mouse-get-reference.tar.gz" -C "$W" mm10-reference mm10-expression
```

The supervised store contains matched contexts, `expression_positive`, `expression_negative`, two-column `tss` arrays and a one-to-many peak/gene table. The input `contexts.tsv` must be identical between the two export commands. Pass just the development pair of arguments or just `--aging-pairs` to produce cohort-specific stores. Build an additional output with `--reduction sum` for the paper's collision rule.

The included coordinate fixtures reproduce the independent score check. Run once for mm10 and once for hg38 by setting `ASM` and `CHECK_TRACK` to the corresponding local indexed release. The helper needs the upstream tutorial dependencies including gcell and PyRanges, plus command-line bedtools and tabix. It runs in a temporary directory because the upstream functions use fixed output filenames.

```bash
ASM=mm10
CHECK_TRACK="$TRACK"
"$PY" -m mouse_get.reference --assembly "$ASM" --peaks "tests/reference/$ASM.bed" \
  --track "$CHECK_TRACK" --cluster-order "$ORDER" --out "$W/$ASM-fixture"
"$PY" scripts/check_reference_motifs.py --assembly "$ASM" --get-source "$W/get_model" \
  --peaks "tests/reference/$ASM.bed" --track "$CHECK_TRACK" --store "$W/$ASM-fixture"
```

## 4. Check the inputs

Follow the [GPU host setup](genome-pretraining.md#install-and-check-the-inputs) and set `W` to the directory containing the ATAC and expression exports from sections 2 and 3. Omit the third command for ATAC-only data.

```bash
python -m mouse_get.reference_run --stage pretrain --store "$W/mm10-reference"
python -m mouse_get.reference_run --stage pretrain --store "$W/mm10-reference" --forward
python -m mouse_get.reference_run --stage finetune --store "$W/mm10-expression" --forward
```

The default command inspects training and validation windows. The `--forward` command checks predictions, targets and loss on CPU without taking an optimizer step. Pretraining ignores placeholder expression. Expression fine-tuning requires matched RNA. For the earlier three-context fixture, set `MOUSE_GET_REFERENCE_PILOT` to its extracted directory and run `python -m unittest discover -s tests -p test_reference_windows.py`.

## 5. Train a separate organ-level model when the roster and stores are available

The following commands start optimization. Use the verified 386-parent roster for organ-level aging. To train on the existing 265 profiles, use [the pooled pretraining command](genome-pretraining.md#launch-on-a-gpu-host) instead. [Parameter sources and schedules](reference-workflow.md#training-arguments-and-their-sources)

```bash
OUT="$PWD/runs"
python -m mouse_get.reference_run --fit --stage pretrain --store "$W/mm10-reference" \
  --name pretrain-batac --output "$OUT"
```

Use `last.ckpt` from the completed 800-epoch mouse pretraining run to match the released human checkpoint milestone. The fine-tuning launcher accepts checkpoints tagged by the mouse pretraining launcher and checks the upstream revision, feature order, peak union, accessibility mode, window size, sampling step and chromosome split. It copies the shared projection, encoder and CLS parameters. Use `--contexts` with URL-encoded keys from the store's `contexts.tsv`. Below is an aging-only example. For development, select its matched keys and use a separate run name.

```bash
python -m mouse_get.reference_run --fit --stage finetune --store "$W/mm10-expression" \
  --contexts 'aging%2FLiver%2FHepatocytes' --name aging-batac --output "$OUT" \
  --mouse-checkpoint "$OUT/mouse-get/pretrain-batac/checkpoints/last.ckpt"
```

The launcher saves `best.ckpt` by validation loss and `last.ckpt` independently at the end of each epoch. Check the saved step of [older checkpoints](genome-pretraining.md#access-the-staged-project) before resuming. To continue the same submission, repeat its original arguments and add `--resume /path/to/last.ckpt`. Match precision, batch size and contexts when resuming. Only pretraining can explicitly extend the stopping epoch while preserving the schedule. The reference fit uses one GPU. Use `--epochs` to stop earlier along the same archived LR schedule. The default PC microbatch is eight. An explicit `--batch-size` must divide the global batch of 256. The launcher adjusts accumulation automatically. Set `--quantitative` consistently in both stages for the quantitative ATAC comparison.

## 6. Score the reserved chromosome

Select the checkpoint on chr10, then run the final chr11 evaluation.

```bash
python -m mouse_get.reference_run --stage finetune --store "$W/mm10-expression" \
  --contexts 'aging%2FLiver%2FHepatocytes' --name aging-batac --output "$OUT" \
  --evaluate-checkpoint "$OUT/mouse-get/aging-batac/checkpoints/best.ckpt"
```

The evaluator writes `held-out/promoters.tsv` and `metrics.tsv` under the run directory. It averages repeated predictions for the same context, peak and strand before calculating correlations and R². For masked reconstruction, use `--stage pretrain`, the ATAC store and its matching checkpoint to produce per-feature `reconstruction.tsv`. Use identical test masks, seeds and evaluation unit across arms. Cross-cell-type, gene-level, bootstrap and assay comparisons follow the analysis plan.
