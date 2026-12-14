#!/usr/bin/env bash
set -euo pipefail
umask 077

if (($# != 4)); then
  echo "Usage: $0 DEVELOPMENT_ROOT AGING_ROOT MM10_FASTA OUTPUT_DIR" >&2
  exit 2
fi

development=$(realpath "$1")
aging=$(realpath "$2")
fasta=$(realpath "$3")
output=$(realpath -m "$4")
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mouse_python="${MOUSE_GET_PYTHON:-$aging/script/.venv/bin/python}"
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$(dirname "$output")"
if [[ -e "$output" || -e "$output.tar.gz" ]]; then
  echo "Choose a new output directory and archive name" >&2
  exit 1
fi
stage=$(mktemp -d "$(dirname "$output")/.baseline-panel-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
candidates="$development/processed/p53_atac_v14_atlas_union_cpm1_in3_2026-11-23/candidate_sources"
motifs="$development/raw/reference/p53_downstream/hocomoco14"
dev_rna="$development/processed/p53_rna_2026-11-23"
liver_rna="$aging/rna_seq/h5ad/GSE247719_PanSci_04_Liver_adata.h5ad"

"$mouse_python" -m mouse_get catalog --development-root "$development" --aging-root "$aging" \
  --aging-level subtype --min-cells 100 --aging-tissue Heart Lung Kidney Muscle Pancreas BoneMarrow --max-contexts-per-cohort 16 \
  --output "$stage/subtypes.tsv"
"$mouse_python" -m mouse_get catalog --aging-root "$aging" --aging-level main --min-cells 100 --aging-tissue Liver \
  --max-contexts-per-cohort 4 --output "$stage/liver_main_types.tsv"

"$mouse_python" - "$stage" "$liver_rna" <<'PY'
import sys
from pathlib import Path
import pandas as pd

stage = Path(sys.argv[1])
tables = [pd.read_csv(stage / name, sep="\t", keep_default_na=False)
          for name in ("subtypes.tsv", "liver_main_types.tsv")]
manifest = pd.concat(tables).sort_values(["context_id", "store"])
manifest.to_csv(stage / "panel_contexts.tsv", sep="\t", index=False)
labels = ["Hepatic stellate cells", "Hepatocytes", "Vascular endothelial cells"]
pairs = pd.DataFrame({"context_id": [f"aging/Liver/{label}" for label in labels],
                      "h5ad": sys.argv[2], "rna_main_type": labels})
pairs.to_csv(stage / "aging_pairs.tsv", sep="\t", index=False)
PY

"$mouse_python" -m mouse_get prepare --contexts "$stage/panel_contexts.tsv" \
  --chrom-sizes "$development/raw/reference/mm10.chrom.sizes" \
  --gff "$aging/raw/reference/gencode.vM25.basic.annotation.gff3.gz" \
  --fasta "$fasta" --pwms "$motifs/H14CORE-MOUSE_pwms.txt" \
  --thresholds "$motifs/H14CORE-MOUSE_standard_thresholds.tsv" \
  --peaks "$candidates/atlas_L3.bed" "$candidates/SCREEN.bed" \
  --max-regions-per-chrom 2560 --output "$stage/atlas"

"$mouse_python" -m mouse_get prepare-rna --bundle "$stage/atlas" \
  --development-expression "$dev_rna/expression_summary.h5" \
  --development-mapping "$dev_rna/rna_to_atac_mapping.tsv" \
  --aging-pairs "$stage/aging_pairs.tsv" --output "$stage/rna"

tar -czf "$stage/panel.tar.gz" -C "$stage" atlas rna
mv -T -- "$stage" "$output"
mv -- "$output/panel.tar.gz" "$output.tar.gz"
