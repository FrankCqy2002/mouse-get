"""Convert the two local ATAC catalogs and mm10 references into a portable bundle."""
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .io import MM10_CHROMS, open_text, read_tsv, staged_directory, write_json, write_tsv

CONTEXT_FIELDS = ["context_id", "cohort", "tissue", "label", "level"]
COORDS = ["chrom", "start", "end"]


def catalog(args):
    rows = []
    if args.development_root:
        root = args.development_root.resolve()
        source = read_tsv(root / "processed/metadata/level3_catalog.tsv")
        for item in source.itertuples(index=False):
            rows.append((f"development/{item.subtype_uid}", "development", "", item.celltype_L3,
                         "L3", str(root / "processed/bpcells" / item.subtype_uid), item.expected_cells))
    if args.aging_root:
        root = args.aging_root.resolve()
        source = read_tsv(root / "processed/metadata/subtype_catalog.tsv")
        source = source[source["selected"].astype(str).str.lower().eq("true")]
        if args.aging_tissue:
            source = source[source["source_tissue"].isin(args.aging_tissue)]
        for item in source.itertuples(index=False):
            if args.aging_level == "main":
                label = item.Main_cell_type
                key = f"{item.source_tissue}/{label}"
            else:
                label = item.Subcluster_id
                key = item.subtype_uid
            rows.append((f"aging/{key}", "aging", item.source_tissue, label, args.aging_level,
                         str(root / "processed/bpcells" / item.subtype_uid), item.cells))
    table = pd.DataFrame(rows, columns=CONTEXT_FIELDS + ["store", "expected_cells"])
    chosen = (
        table.groupby(["cohort", "context_id"], as_index=False)["expected_cells"].sum()
        .sort_values(["cohort", "expected_cells", "context_id"], ascending=[True, False, True])
    )
    chosen = chosen[chosen.expected_cells >= args.min_cells]
    if args.max_contexts_per_cohort:
        chosen = chosen.groupby("cohort", sort=False).head(args.max_contexts_per_cohort)
    table = table[table.context_id.isin(chosen.context_id)].sort_values(["context_id", "store"])
    requested = {name for name in ("development", "aging") if getattr(args, f"{name}_root")}
    if set(table.cohort) != requested or not requested:
        raise ValueError("Provide a data root for each desired cohort and check the context filters")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(table, args.output)
    print(table.groupby("cohort").context_id.nunique().to_string())


def read_genes(path, sizes):
    records = []
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, kind, start, end, _, strand, _, text = line.rstrip().split("\t")
            if kind != "gene" or chrom not in sizes:
                continue
            attrs = dict(pair.split("=", 1) for pair in text.split(";") if "=" in pair)
            if attrs.get("gene_type") != "protein_coding":
                continue
            if strand not in {"+", "-"} or not 1 <= int(start) <= int(end) <= sizes[chrom]:
                raise ValueError(f"Invalid gene coordinates at {chrom}:{start}-{end}")
            tss = int(start) - 1 if strand == "+" else int(end) - 1
            records.append((attrs["gene_id"].split(".")[0], attrs["gene_name"], chrom, tss, strand))
    genes = pd.DataFrame(records, columns=["gene_id", "symbol", "chrom", "tss", "strand"])
    if genes.empty or genes.gene_id.duplicated().any():
        raise ValueError("Expected unique protein-coding IDs in a GENCODE mm10 GFF3")
    return genes


def chromosome_sizes(path, chroms):
    with open_text(path) as handle:
        sizes = {row.split()[0]: int(row.split()[1]) for row in handle if row.strip()}
    if any(chrom not in sizes for chrom in chroms):
        raise ValueError("Missing selected chromosome in mm10 chromosome sizes")
    return {chrom: sizes[chrom] for chrom in chroms}


def canonical_loci(peak_paths, sizes, genes, width, cap):
    def centered(chrom, position):
        return min(max(0, position - width // 2), sizes[chrom] - width)

    loci = {chrom: set() for chrom in sizes}
    for path in peak_paths:
        with open_text(path) as handle:
            for row in handle:
                if not row.strip() or row.startswith(("#", "track ", "browser ")):
                    continue
                chrom, start, end = row.split()[:3]
                if chrom in sizes:
                    start, end = int(start), int(end)
                    if not 0 <= start < end <= sizes[chrom]:
                        raise ValueError(f"Invalid BED interval in {path}: {row.rstrip()}")
                    loci[chrom].add(centered(chrom, (start + end) // 2))
    if not any(loci.values()):
        raise ValueError("No BED intervals on selected chromosomes")
    gene_keys = [(g.chrom, centered(g.chrom, g.tss)) for g in genes.itertuples(index=False)]
    for chrom, start in gene_keys:
        loci[chrom].add(start)
    order = {c: i for i, c in enumerate(sizes)}
    keys = [(chrom, start) for chrom in sizes for start in select_loci(sorted(loci[chrom]), cap)]
    regions = pd.DataFrame([(c, s, s + width) for c, s in keys], columns=COORDS)
    index = dict(zip(keys, range(len(keys))))
    genes = (genes.assign(region=[index.get(key, -1) for key in gene_keys])
             .query("region >= 0").copy())
    genes["chrom_order"] = genes.chrom.map(order)
    genes = genes.sort_values(["chrom_order", "tss", "gene_id"]).drop(columns="chrom_order")
    return regions, genes


def select_loci(positions, cap):
    if cap is None or len(positions) <= cap:
        return positions
    blocks = (cap + 127) // 128
    edges = np.linspace(0, len(positions), blocks + 1, dtype=int)
    selected = []
    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        width = min(128, cap - index * 128)
        center = (left + right) // 2
        start = min(max(left, center - width // 2), right - width)
        selected.extend(positions[start:start + width])
    return selected


def parse_motifs(pwm_file, threshold_file, column):
    names, weights = [], []
    with open_text(pwm_file) as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith(">"):
                names.append(line[1:].split()[0])
                weights.append([])
            elif line:
                weights[-1].append([float(value) for value in line.split()])
    thresholds = read_tsv(threshold_file).set_index("Model")[column]
    if (not names or len(set(names)) != len(names) or thresholds.index.has_duplicates
            or set(names) != set(thresholds.index)):
        raise ValueError("PWM and threshold tables must contain the same unique motif IDs")
    matrices = [np.asarray(matrix, dtype=float).T for matrix in weights]
    scores = thresholds.loc[names].to_numpy(float)
    if any(matrix.shape[0] != 4 or not np.isfinite(matrix).all() for matrix in matrices):
        raise ValueError("Expected position-by-four A/C/G/T PWM rows")
    if not np.isfinite(scores).all():
        raise ValueError("Motif thresholds must be finite")
    return names, matrices, scores


def score_motifs(fasta_path, sizes, regions, matrices, thresholds, output):
    import MOODS.scan
    import MOODS.tools
    import pysam

    widths = np.array([m.shape[1] for m in matrices])
    gap = int(widths.max())
    forward = [m.tolist() for m in matrices]
    reverse = [MOODS.tools.reverse_complement(m) for m in forward]
    widths = np.tile(widths, 2)
    scanner = MOODS.scan.Scanner(7)
    scanner.set_motifs(forward + reverse, bg=[0.25] * 4, thresholds=np.tile(thresholds, 2).tolist())
    width = int(regions.end.iloc[0] - regions.start.iloc[0])
    pitch = width + gap
    with pysam.FastaFile(str(fasta_path)) as fasta:
        for chrom, size in sizes.items():
            if fasta.get_reference_length(chrom) != size:
                raise ValueError(f"FASTA and mm10 chromosome sizes disagree at {chrom}")
        for first in range(0, len(regions), 512):
            part = regions.iloc[first:first + 512]
            sequence = ("N" * gap).join(
                fasta.fetch(c, s, e).upper() for c, s, e in part.itertuples(index=False, name=None)
            )
            forward_positions = [()] * len(matrices)
            for motif, hits in enumerate(scanner.scan(sequence)):
                if hits:
                    pos = np.fromiter((hit.pos for hit in hits), dtype=np.int64)
                    within = pos % pitch + widths[motif] <= width
                    # A feature counts each unique start once, including palindromic hits.
                    channel = motif % len(matrices)
                    if motif < len(matrices):
                        output[first:first + len(part), channel] = np.bincount(
                            pos[within] // pitch, minlength=len(part)
                        )
                        forward_positions[motif] = pos[within]
                    else:
                        # The reverse-strand pass adds starts absent on the forward strand.
                        difference = np.setdiff1d(pos[within], forward_positions[channel], assume_unique=False)
                        output[first:first + len(part), channel] += np.bincount(
                            difference // pitch, minlength=len(part)
                        ).astype(output.dtype)


def write_atac(reader, source, contexts, regions, output):
    for index, context in enumerate(contexts.itertuples(index=False)):
        paths = source.loc[source.context_id.eq(context.context_id), "store"]
        counts = np.zeros(len(regions), dtype=np.int64)
        library = 0
        for path in paths:
            attrs = Path(path) / "attrs.json"
            with attrs.open() as handle:
                assembly = json.load(handle).get("assembly")
            if assembly != "mm10":
                raise ValueError(f"Expected an mm10 BPCells store at {path}, found {assembly}")
            matrix = reader(path)
            if matrix.shape[0] != 1 or len(matrix.library_size) != 1:
                raise ValueError(f"Expected one pooled row with library size at {path}")
            library += int(matrix.library_size[0])
            for first in range(0, len(regions), 8192):
                part = regions.iloc[first:first + 8192]
                counts[first:first + len(part)] += matrix.get_counts(part).sum(axis=(1, 2), dtype=np.int64)
        if library <= 0 or counts.min() < 0:
            raise ValueError(f"Invalid ATAC counts or library size for {context.context_id}")
        output[index] = np.log1p(counts * (1e6 / library))
        contexts.loc[index, "library_size"] = library
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(contexts):
            print(f"ATAC contexts exported {index + 1}/{len(contexts)}", flush=True)
    contexts["library_size"] = contexts.library_size.astype("int64")


def prepare(args):
    from bpcells.experimental.fragments import PrecalculatedInsertionMatrix

    chroms = tuple(c for c in MM10_CHROMS if c in args.chromosomes)
    if set(chroms) != set(args.chromosomes):
        raise ValueError("Use mm10 chromosomes chr1–chr19 and chrX")
    sizes = chromosome_sizes(args.chrom_sizes, chroms)
    if args.width > min(65535, min(sizes.values())):
        raise ValueError("Region width exceeds chromosome length")
    genes = read_genes(args.gff, sizes)
    regions, genes = canonical_loci(args.peaks, sizes, genes, args.width, args.max_regions_per_chrom)
    source = read_tsv(args.contexts)
    if source.empty or source.store.duplicated().any() or (source.context_id == "").any():
        raise ValueError("Provide a nonempty ATAC manifest with unique store paths")
    contexts = source[CONTEXT_FIELDS].drop_duplicates().reset_index(drop=True)
    if contexts.context_id.duplicated().any() or not set(contexts.cohort) <= {"development", "aging"}:
        raise ValueError("Each context needs a consistent cohort, tissue, label and level")
    contexts["n_stores"] = contexts.context_id.map(source.context_id.value_counts())
    contexts["library_size"] = np.int64(0)
    names, matrices, thresholds = parse_motifs(args.pwms, args.thresholds, args.threshold_column)
    with staged_directory(args.output) as stage:
        motifs = np.lib.format.open_memmap(stage / "motif_counts.npy", mode="w+", dtype="uint16",
                                           shape=(len(regions), len(names)))
        score_motifs(args.fasta, sizes, regions, matrices, thresholds, motifs)
        motifs.flush()
        print(f"Scanned {len(regions):,} regions against {len(names)} mouse PWMs", flush=True)
        atac = np.lib.format.open_memmap(stage / "atac_logcpm.npy", mode="w+", dtype="float32",
                                         shape=(len(contexts), len(regions)))
        write_atac(PrecalculatedInsertionMatrix, source, contexts, regions, atac)
        atac.flush()
        write_tsv(regions, stage / "regions.tsv")
        write_tsv(genes, stage / "genes.tsv")
        write_tsv(contexts, stage / "contexts.tsv")
        write_tsv(pd.DataFrame({"motif_id": names}), stage / "motifs.tsv")
        refs = [args.contexts, args.chrom_sizes, args.gff, args.pwms, args.thresholds, *args.peaks]
        write_json(stage / "bundle.json", {
            "schema": 1, "bundle_id": str(uuid.uuid4()), "assembly": "mm10", "width": args.width,
            "chromosomes": list(sizes), "threshold_column": args.threshold_column,
            "max_regions_per_chrom": args.max_regions_per_chrom, "fasta": args.fasta.name,
            "input_sha256": [{"file": path.name, "sha256": file_hash(path)} for path in refs],
        })


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
