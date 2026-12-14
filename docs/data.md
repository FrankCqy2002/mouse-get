# Prepare the individual-PWM baseline

For the 282-cluster GET model, use the [genome-wide pretraining guide](genome-pretraining.md). This page reproduces the earlier 1,245-PWM experiment.

Run preparation on the machine with the original projects, an indexed UCSC mm10 FASTA, and the existing BPCells Python reader. The two local stores were produced on mm10 (GRCm38), with chromosomes chr1–chr19 and chrX. The RNA annotation here is [GENCODE M25](https://www.gencodegenes.org/mouse/release_M25.html). Use plain FASTA with a `.fai` or BGZF FASTA with both `.fai` and `.gzi`.

The existing aging project environment includes the verified BPCells reader, MOODS, pysam, SciPy, h5py, NumPy and pandas. From a source checkout with the two project folders next to it:

```bash
DEV=../mouse_development
AGING=../mouse_aging
PY="$AGING/script/.venv/bin/python"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
FASTA=/mnt/storage/get_data/mm10.fa
MOTIFS="$DEV/raw/reference/p53_downstream/hocomoco14"
CANDIDATES="$DEV/processed/p53_atac_v14_atlas_union_cpm1_in3_2026-11-23/candidate_sources"
```

To recreate the baseline panel with 16 development L3 contexts, 16 aging subtypes across six tissues, and four pooled aging liver contexts:

```bash
scripts/prepare_baseline_panel.sh "$DEV" "$AGING" "$FASTA" data/baseline_panel
```

The script writes the local input manifests, pooled expression targets and a transferable `data/baseline_panel.tar.gz` archive.

In a different environment, install `.[prepare]` and the BPCells reader compatible with the project stores. The reader used here is [BPCells at dd29e49](https://github.com/bnprks/BPCells/tree/dd29e494471cd7fa25cca88213f486bddc0fc0df).

## ATAC contexts and common regions

The development catalog yields L3 cell types pooled across developmental stages. The historical aging inputs provide tissue-specific L2 groups pooled across available mice, ages and sexes. The baseline panel script explicitly selects subtypes for its six-tissue comparison. For aging RNA matches, `--aging-level main` adds raw insertions and library sizes across selected subtypes in a tissue and main-type group. Each store can occur at most once in a bundle. This lets you combine native subtypes from some tissues and pooled main types from others.

```bash
"$PY" -m mouse_get catalog --development-root "$DEV" --aging-root "$AGING" \
  --output data/contexts.tsv
```

With the historical organ-specific input release, that command includes tissue-specific L2 aging pseudobulks with at least 1,000 observed ATAC nuclei. To reproduce subtype grouping on that release, pass `--aging-level subtype`. For an aging liver L2 panel, add `--aging-tissue Liver`, and provide a reviewed RNA mapping as shown below. The current aging release supplies cross-tissue collapsed profiles. Use `--max-contexts-per-cohort` to cap the number of contexts by observed nuclei.

```bash
"$PY" -m mouse_get prepare --contexts data/contexts.tsv \
  --chrom-sizes "$DEV/raw/reference/mm10.chrom.sizes" \
  --gff "$AGING/raw/reference/gencode.vM25.basic.annotation.gff3.gz" \
  --fasta "$FASTA" --pwms "$MOTIFS/H14CORE-MOUSE_pwms.txt" \
  --thresholds "$MOTIFS/H14CORE-MOUSE_standard_thresholds.tsv" \
  --peaks "$CANDIDATES/atlas_L3.bed" "$CANDIDATES/SCREEN.bed" \
  --output data/atlas
```

`atlas_L3.bed` and `SCREEN.bed` are the genome-wide developmental peak and mouse ENCODE candidate sets. Use these candidate sources from the named directory. BED intervals are centered to 256 bp by default and deduplicated by exact coordinates. Protein-coding GENCODE gene boundaries supply strand-aware TSS windows, with one TSS per gene. Additional coordinate-compatible mouse ATAC peak BEDs can be included with `--peaks`. BED follows zero-based half-open coordinates.

Sequence features are both-strand motif hit counts from the [HOCOMOCO v14 mouse PWMs](https://hocomoco14.autosome.org/) at the supplied 0.0001 threshold. Each distinct start contributes one hit per motif. Accessibility is `log1p(1e6 * region insertions / pooled library insertions)`. The shared region list can include overlapping intervals. All overlapping regions stay in their chromosome's split. For a small panel, `--max-regions-per-chrom` samples contiguous blocks distributed across each chromosome. Keep at least three chromosomes for train, validation and test.

## RNA targets

Development uses the author-derived `expression_summary.h5` and the existing `rna_to_atac_mapping.tsv`. Only unambiguous one-to-one matches are used. The target is the log1p of the author mean expression averaged across developmental time points, weighted by approximate contributing cell counts. Development joins RNA genes to the GENCODE catalog on unique gene symbols.

Aging uses tissue-specific PanSci H5AD files from `mouse_aging/rna_seq/h5ad`. Review a TSV with the columns `context_id`, `h5ad`, and `rna_main_type`. Paths in the TSV may be absolute or relative to the TSV. For example, from a checkout next to the two data directories:

```bash
printf '%s\t%s\t%s\n' context_id h5ad rna_main_type \
  'aging/Liver/Hepatocytes' \
  "$(realpath "$AGING/rna_seq/h5ad/GSE247719_PanSci_04_Liver_adata.h5ad")" \
  'Hepatocytes' > data/aging_pairs.tsv
```

The aging adapter pools the matched tissue and author main type across the H5AD and reads raw RNA counts in chunks. The target is log1p RNA CPM, joined by unique Ensembl gene ID with version suffixes stripped. ATAC and RNA match at the annotated population level. They are separate assays, and the pooled observations cannot support stage-, age-, sex-, or donor-specific inference. Missing expression values stay missing.

```bash
RNA="$DEV/processed/p53_rna_2026-11-23"
"$PY" -m mouse_get prepare-rna --bundle data/atlas \
  --development-expression "$RNA/expression_summary.h5" \
  --development-mapping "$RNA/rna_to_atac_mapping.tsv" \
  --aging-pairs data/aging_pairs.tsv --output data/rna
```

For a native-subtype-only aging input, omit `--aging-pairs`. Those contexts can participate in masked ATAC pretraining. Review `pairs.tsv` for the available expression contexts before submitting expression training.

## Bundle format and evaluation

| File | Row and column order |
| --- | --- |
| `atlas/regions.tsv` | Chromosome-sorted BED coordinates |
| `atlas/motifs.tsv` | Ordered PWM IDs |
| `atlas/contexts.tsv` | Ordered ATAC context IDs, cohort and library sizes |
| `atlas/genes.tsv` | Ordered gene IDs, TSS and promoter region row |
| `atlas/motif_counts.npy` | Region × motif, uint16 |
| `atlas/atac_logcpm.npy` | Context × region, float32 |
| `rna/expression.npy` | Context × gene, float32 with NaN for missing targets |

Pack `atlas` and `rna` together for transfer. The bundle identifier ties the expression matrix and checkpoints to their exact export. Preparation creates new output directories. Rebuilding therefore produces a new bundle and requires a new pretraining run.

Masked reconstruction samples both cohorts in equal proportion during training. Same-chromosome windows contain up to 128 regions by default. The encoder predicts masked motif log-counts and quantitative ATAC, with a zero-prediction reference loss. Fine-tuning predicts expression at the promoter token using neighboring regions within 500 kb of the TSS, and reports a training-mean reference error. Evaluation holds out complete chromosomes in both stages. Because the region catalog includes atlas-wide candidate peaks, the test measures prediction at held-out genomic locations given the predefined candidate set. All prepared cell types and tissues can contribute examples across the chromosome splits.
