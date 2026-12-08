import argparse
from pathlib import Path

from .io import MM10_CHROMS
from .prepare import MIN_ATAC_NUCLEI


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return number


def ratio(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("expected a number between zero and one")
    return number


def paths(parser, *names):
    for name in names:
        parser.add_argument(f"--{name}", type=Path, required=True)


def add_run_args(parser):
    paths(parser, "bundle", "output")
    parser.add_argument("--validation-chrom", nargs="+", required=True)
    parser.add_argument("--test-chrom", nargs="+", required=True)
    parser.add_argument("--epochs", type=positive, default=10)
    parser.add_argument("--batch-size", type=positive, default=16)
    parser.add_argument("--steps", type=positive, default=1000, help="Maximum batches per training epoch")
    parser.add_argument("--eval-steps", type=positive, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=positive, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate splits and run forward checks without training")


def main():
    parser = argparse.ArgumentParser(description="Mouse GET-style atlas modeling")
    sub = parser.add_subparsers(dest="command", required=True)
    catalog = sub.add_parser("catalog", help="Generate a manifest from the local ATAC projects")
    paths(catalog, "output")
    catalog.add_argument("--development-root", type=Path)
    catalog.add_argument("--aging-root", type=Path)
    catalog.add_argument("--min-cells", type=positive, default=MIN_ATAC_NUCLEI,
                         help="Minimum observed ATAC nuclei after pooling (default %(default)s)")
    catalog.add_argument("--max-contexts-per-cohort", type=positive)
    catalog.add_argument("--aging-level", choices=["collapsed", "L2", "main", "subtype"],
                         help="Defaults to the available collapsed catalog, or L2 for organ-level inputs. "
                              "L2 pools Main_cell_type within tissue (main is an alias).")
    catalog.add_argument("--aging-tissue", nargs="+")
    catalog.add_argument("--aging-parents", type=Path,
                         help="Starting cohort of 386 author parent IDs, before ATAC filtering (TSV: paper_id)")

    prep = sub.add_parser("prepare", help="Scan mm10 motifs and export ATAC from BPCells")
    paths(prep, "contexts", "chrom-sizes", "gff", "fasta", "pwms", "thresholds", "output")
    prep.add_argument("--peaks", nargs="+", type=Path, required=True, help="One or more mm10 BED files")
    prep.add_argument("--chromosomes", nargs="+", default=MM10_CHROMS)
    prep.add_argument("--width", type=positive, default=256)
    prep.add_argument("--threshold-column", default="0.0001")
    prep.add_argument("--max-regions-per-chrom", type=positive)

    rna = sub.add_parser("prepare-rna", help="Build aligned developmental and/or aging expression targets")
    paths(rna, "bundle", "output")
    rna.add_argument("--development-expression", type=Path)
    rna.add_argument("--development-mapping", type=Path)
    rna.add_argument("--aging-pairs", type=Path, help="Reviewed context_id, h5ad, rna_main_type TSV")
    rna.add_argument("--rna-min-cells", type=positive, default=25)
    rna.add_argument("--rna-chunk-rows", type=positive, default=2048)

    pretrain = sub.add_parser("pretrain", help="Start from random weights and reconstruct masked mouse regions")
    add_run_args(pretrain)
    pretrain.add_argument("--regions", type=positive, default=128)
    pretrain.add_argument("--width", type=positive, default=128, help="Transformer hidden dimension")
    pretrain.add_argument("--layers", type=positive, default=4)
    pretrain.add_argument("--heads", type=positive, default=4)
    pretrain.add_argument("--mask-ratio", type=ratio, default=0.15)
    pretrain.add_argument("--atac-weight", type=float, default=1.0)

    finetune = sub.add_parser("finetune", help="Fit a gene expression head from a mouse pretraining checkpoint")
    add_run_args(finetune)
    paths(finetune, "rna")
    finetune.add_argument("--pretrained", type=Path, help="Required unless using --dry-run")
    finetune.add_argument("--flank-bp", type=positive, default=500_000)
    finetune.add_argument("--cohort", choices=["development", "aging"])

    predict = sub.add_parser("predict", help="Write chromosome-held-out gene predictions as TSV")
    paths(predict, "bundle", "rna", "checkpoint", "output")
    predict.add_argument("--split", choices=["validation", "test"], default="test")
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    predict.add_argument("--batch-size", type=positive, default=16)
    predict.add_argument("--threads", type=positive, default=2)

    args = parser.parse_args()
    try:
        if args.command in {"catalog", "prepare"}:
            from . import prepare
            getattr(prepare, args.command)(args)
        elif args.command == "prepare-rna":
            from .rna import prepare_rna
            prepare_rna(args)
        else:
            from . import train
            getattr(train, args.command)(args)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"mouse-get {args.command}: {exc}\n")
