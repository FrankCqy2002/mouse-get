# Which aging main types belong in mouse GET?

The requested starting population is the **386 main types** in Lu et al.’s subtype analysis. Membership comes before an ATAC depth cutoff or a check for an available BPCells store. The paper reports 1,828 fine subtypes in these parents. The row-level membership of all 386 is unresolved in the sources below. The previous 398 was the number of fragment-qualified groups across the entire 536-group atlas.

## What the authors released

| Source | Unit and count | What it establishes |
| --- | --- | --- |
| Journal Table S2 | 536 organ-level identifiers and their 144 collapsed labels | The canonical tissue-specific and cross-tissue names. Every row maps one-to-one to a parent in the 21 GEO annotation files. |
| Results and supplementary Fig. S11C | 1,828 subtypes from 386 parents | The cohort size. Panel C contains distributions of cells per subtype, subtypes per parent and sample coverage. It has no row-level list of parent identities. |
| Journal Table S4 | 499 significant subtype rows from 228 analysis-tissue/parent pairs | Direct evidence for listed parents. At the source-file resolution used by the insertion stores, the 228 pairs correspond to 225 S2 identifiers. Absence from this table gives no membership decision. |
| GEO annotations | 536 source-tissue/main-type pairs, 179 literal main-label strings, 1,982 tissue/parent/subtype combinations | Per-cell labels. Counting parents with two or more distinct subtype IDs yields 382 parents and 1,828 child rows. Matching the paper's child count does not establish a 386-parent roster. |
| Local barcode and store audits | 398 of 536 pass the depth cutoff, 342 have stores and pass | Input availability. Of the 225 S4-supported S2 parents, 215 pass the cutoff with stores at source-file resolution. The final training count depends on the remaining parent identities. |

The authors describe reclustering main types with more than 200 cells and manually merging clusters after examining UMAP and gene accessibility. Applying just the 200-cell condition to the released annotations yields **470** parents. Neither that filter nor the local two-subcluster selection reproduces a named 386-parent cohort. The Methods identify five populations that underwent separate subclustering by sex and describe separate differential abundance analyses for quadriceps and gastrocnemius. Neither detail establishes which additional parents to choose. [Published Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#S3) · [Subclustering Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#S19) · [Differential abundance Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#S20) · [Supplementary figures, Fig. S11C](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#SD1)

The local aging preprocessing script creates its own `selected` field by counting distinct `Subcluster_id` values within each tissue and `Main_cell_type`, then testing whether that count exceeds one (`mouse_aging/script/prepare_metadata.py`, lines 31–34). BPCells construction follows this local selection. The published Methods describe manual merging after reclustering. GEO does not supply the local `selected` field.

## Resolving the difference between 382 and 386

One arithmetic explanation is visible in the GEO subtype IDs. Within the 382 multi-subtype parents, two muscle parents have subtypes that nest cleanly inside the following site and sex groups. We checked the site against `Tissue` for every constituent barcode and the sex-specific labels against `Gender`. Each subtype belongs to exactly one row. [GEO release](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288730)

| Published S2 parent | Group indicated by the GEO subtype IDs | Distinct subtypes | Annotated cells |
| --- | --- | ---: | ---: |
| Muscle.Type IIA_IIX myonuclei | Gastrocnemius | 2 | 5,965 |
| Muscle.Type IIA_IIX myonuclei | Quadriceps | 6 | 32,440 |
| Muscle.Type IIB myonuclei | Female, gastrocnemius | 3 | 5,839 |
| Muscle.Type IIB myonuclei | Female, quadriceps | 5 | 80,134 |
| Muscle.Type IIB myonuclei | Male, gastrocnemius | 4 | 6,389 |
| Muscle.Type IIB myonuclei | Male, quadriceps | 7 | 83,802 |

Counting those six groups individually would give **382 − 2 + 6 = 386** parents with the same 1,828 subtype IDs. The Methods describe sex-specific subclustering in several other populations too. Whether the authors counted any of these strata as parents is still open. At the present GET cutoff, pooling by the 382 S2 parents yields 342 eligible profiles. Using precisely the proposed muscle split would yield 346. Both numbers describe the local data under the specified grouping. [Subclustering Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#S19)

The publication provides an independent check. The authors report a median of **1,610 cells per subtype**. The local 1,828 have a median of **851.5** under either parent grouping. Even taking the 1,828 most populous of *all* 1,982 released tissue/parent/subtype rows gives a median of only **910.5**. Hence selection of 1,828 intact GEO rows alone cannot recover that statistic. Also, 1,647 of our 1,828 subtypes (90.1%) occur in more than ten distinct GEO `Sample` values within a source tissue. The paper reports 93.4%. Checking the denominator, sample unit and version of the figure input would distinguish possible explanations. [Published Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#S3)

The missing evidence is the row-level input to Fig. S11C or the authors' grouping code and matching input version. The most useful columns are tissue or muscle site, parent analysis ID, corresponding S2 identifier, subtype ID, sex stratum if used, and cell count. Compare these rows to GEO before applying GET depth filters. In particular, check whether one S2 parent maps to several analysis IDs, whether every subtype's cells are assigned once and whether the cell totals use the same denominator. If the source uses 386 strata over fewer S2 labels, the export will need that explicit membership mapping. A list constrained to 386 distinct S2 identifiers would discard the distinction. The atlas lists Ziyu Lu as its contact. [EpiAge](https://epiage.net/)

Run the comparison on the preprocessing host with the following command. It reads the GEO observation cache and the existing BPCells QC counts.

```bash
../mouse_aging/script/.venv/bin/python scripts/check_aging_parent_counts.py --aging-root ../mouse_aging
```

## Label reconciliation

* **Agreement between GEO assays.** We matched all 6,839,086 cell barcodes across the 21 paired peak-count and gene-activity H5AD files. Both file types give identical `Tissue`, `Main_cell_type`, `Subcluster_id` and `Subcluster_name` for every barcode. Each comparison column in the report counts disagreements. [Per-tissue barcode check](aging-geo-assay-check.tsv)
* **EpiAge.** The authors’ gene-accessibility viewer returns 536 tissue/type choices across its 21 tissue menus. Exactly 534 identifiers match Table S2 literally. The two other choices carry the GEO skin names described below. The viewer therefore corroborates the source annotations across the whole atlas. [EpiAge gene-accessibility viewer](https://epiage.net/gene_accessibility)
* **Ovary/Uterus** is the journal’s tissue field for 22 rows. Their S2 identifiers start with `Ovary.`, and GEO distributes them in the Ovary file. The catalog retains the journal tissue and identifier alongside the GEO tissue used to find the insertion store and match the RNA organ field.
* **Skin.Inner bulge cells** maps to GEO `Inner bulge cells Krt6a+`. **Skin.Upper HF** maps to GEO `Upper HF cells`. These are the only two S2 tissue-specific cell names that require explicit aliases after using the organ prefix in the S2 identifier. In a 3,000-peak export, the corrected names recovered the six inner-bulge stores (3,995 cells) and seven upper-HF stores (9,116 cells).
* **Collapsed cell type** comes directly from S2. The training unit is the organ-level identifier. Some distinct types within one organ share a collapsed label.
* **Muscle** has one GEO source file. Fibro–adipogenic progenitors, T cells and neuromuscular junction myonuclei each occur in both sampled muscles in S4. This accounts for the difference between 228 S4 analysis pairs and 225 S2 identifiers. A pooled BPCells profile cannot be assigned separately to each muscle site without verifying or rebuilding its constituent stores.
* **Subtype spellings** also differ. Of 499 S4 rows, 492 subtype IDs match GEO literally. All 499 join within the correct parent after the documented spelling aliases. The marker-annotation text matches literally for 473 rows. The audit retains both strings for each row. The journal S4 attachment retains the preprint worksheet name S5.

[Complete 536-row crosswalk](../src/mouse_get/resources/aging-paper-labels.tsv) · [499-row subtype comparison](aging-s4-subtypes.tsv) · [Fragment and store coverage by article label](aging-l2-coverage.tsv) · [Journal Table S2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#SD3) · [Journal Table S4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13711641/#SD5) · [GEO release GSE288730](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288730)

## Reproduce the audit and select a cohort

Download the published S2 and S4 XLSX files. With pandas and openpyxl installed, run the following from this checkout. The script checks the journal-file SHA-256 digests, compares every S2 row to the observed GEO catalog and joins each S4 subtype by tissue, parent and subtype ID. The authors’ open preprint archive also contains byte-identical copies of these two workbooks under the names `TableS2.xlsx` and `TableS5.xlsx`. [Authors’ supplemental archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC12132170.1/media-1.zip)

```bash
python scripts/reconcile_aging_labels.py \
  --s2 "$S2_XLSX" --s4 "$S4_XLSX" \
  --geo-catalog ../mouse_aging/processed/metadata/subtype_catalog.tsv \
  --crosswalk /tmp/aging-paper-labels.tsv --subtype-audit /tmp/aging-s4-subtypes.tsv
diff -u src/mouse_get/resources/aging-paper-labels.tsv /tmp/aging-paper-labels.tsv
diff -u docs/aging-s4-subtypes.tsv /tmp/aging-s4-subtypes.tsv
```

To repeat the cell-by-cell comparison, use the neighboring aging project's metadata readers and its checksummed gene-activity annotation cache. The script uses bounded HTTP range reads of the published peak-count H5AD observation fields.

```bash
AGING=$(realpath ../mouse_aging)
PYTHONPATH="$AGING/script" "$AGING/script/.venv/bin/python" scripts/check_aging_geo_annotations.py \
  --aging-root "$AGING" --output /tmp/aging-geo-assay-check.tsv
diff -u docs/aging-geo-assay-check.tsv /tmp/aging-geo-assay-check.tsv
```

For a roster with one record per S2 organ-level parent, supply the 386 parent IDs in a TSV headed `paper_id`. The catalog checks identity, uniqueness and coverage of S4-supported parents before applying the mouse GET cell cutoff. The exporter checks the same roster against the selected contexts and includes a copy plus its SHA-256 digest over the sorted IDs. The ATAC and RNA stores retain the published identifier and the original GEO fields in their context tables. These checks validate a **supplied** roster. Its scientific provenance must come from an author list or row-level source for Fig. S11C. If that source subdivides a single S2 parent by muscle site or sex, preserve those rows and reconcile the corresponding counts before fitting. The existing three-context pilot remains usable for inspection and inference-only checks. [Commands](reference-runbook.md)
