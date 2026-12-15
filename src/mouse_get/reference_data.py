"""Validate prepared inputs and construct chromosome-disjoint GET datasets."""
from collections import Counter
from functools import partial
import hashlib
import json
import warnings

import numpy as np
import zarr

from .aging_labels import LABELS, read_parents, roster_digest
from .io import read_tsv
from .masking import mask_transform
from .prepare import MIN_ATAC_NUCLEI
from .reference import ATAC_CUTOFF, ATLAS_ACCESSIBILITY, ORDER_SHA256, UNION_SUMMARY


def get_dataset(args, cfg, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown chromosome split: {split}")
    if getattr(args, "loader", None) == "shared":
        from .shared import SharedPretrainDataset
        if args.stage != "pretrain":
            raise ValueError("The shared ATAC loader is for pretraining only")
        ds = SharedPretrainDataset(args, cfg, split)
        check_size(ds, cfg, split)
        return ds

    from get_model.dataset.zarr_dataset import RegionMotifDataset

    state = np.random.get_state()
    np.random.seed(args.seed)
    try:
        settings = dict(cfg.dataset)
        if args.stage == "pretrain" and cfg.training.mask_sampling == "fixed_count":
            settings.update(mask_ratio=0, transform=partial(mask_transform, ratio=cfg.dataset.mask_ratio))
        ds = RegionMotifDataset(**settings, is_train=split == "train")
    finally:
        np.random.set_state(state)
    allowed = {}
    for key, rm in ds.region_motifs.items():
        chrom = rm.peaks.Chromosome.to_numpy()
        training = (chrom != args.val_chrom) & (chrom != args.test_chrom)
        held_out = args.test_chrom if split == "test" else args.val_chrom
        allowed[key] = (chrom, training if split == "train" else chrom == held_out)
        if len(chrom):
            # GET's division is undefined only for a motif absent from a whole context.
            absent = rm.data.max(axis=0) == 0
            if absent.any():
                with np.errstate(invalid="ignore"):
                    rm.normalized_data[:, absent] = 0
        if args.stage == "finetune" and not hasattr(rm, "expression_positive"):
            raise ValueError(f"Missing observed expression in {key}")
    keep = []
    for key, start, stop in ds.sample_indices:
        chrom, eligible = allowed[key]
        if eligible[start] and chrom[start] == chrom[stop - 1]:
            keep.append((key, start, stop))
    ds.sample_indices = keep
    if args.stage == "finetune" and split == "val":
        batches_end = len(keep) - len(keep) % cfg.machine.batch_size
        usable = False
        for context, start, stop in keep[:batches_end]:
            rm = ds.region_motifs[context]
            labels = (rm.expression_positive[start:stop], rm.expression_negative[start:stop])
            if any(np.any((label > 0) & (rm.tss[start:stop, i] > 0)) for i, label in enumerate(labels)):
                usable = True
                break
        if not usable:
            raise ValueError("No expressed validation TSS in a complete batch for checkpoint selection")
    check_size(ds, cfg, split)
    return ds


def microbatches_per_rank(windows, cfg):
    # DistributedSampler pads to equal ranks, then GET drops incomplete microbatches.
    devices = cfg.machine.num_devices
    return ((windows + devices - 1) // devices) // cfg.machine.batch_size


def check_size(ds, cfg, split):
    if not len(ds) or (split != "test" and not microbatches_per_rank(len(ds), cfg)):
        raise ValueError(f"{split} has too few eligible windows ({len(ds)}) for the selected devices and batch")


def inspect(ds, stage):
    counts = Counter(key for key, _, _ in ds.sample_indices)
    first = {}
    for i, (key, _, _) in enumerate(ds.sample_indices):
        first.setdefault(key, i)
    for i in first.values():
        item = ds[i]
        x = item["region_motif"]
        if x.shape != (ds.num_region_per_sample, 283) or not np.isfinite(x).all():
            raise ValueError("Invalid GET motif and accessibility input")
        y = item["exp_label"]
        if y.shape != (ds.num_region_per_sample, 2) or not np.isfinite(y).all():
            raise ValueError("Expected finite strand labels")
        if stage == "finetune" and item["mask"].shape != y.shape:
            raise ValueError("TSS flags must align to both strand labels")
    return counts


def uses_collapsed_labels(stage, keys):
    """Identify Table S2 metadata for validation without partitioning the training set."""
    aging = [key for key in keys if key.startswith("aging%2F")]
    return (stage == "pretrain" and bool(aging)
            and all(key.startswith("aging%2Fcollapsed%2F") for key in aging))


def resolve_inputs(a):
    """Resolve the loader and cohort, enforcing the atlas invariants for both CLIs."""
    if (a.devices is not None and a.devices < 1) or (a.workers is not None and a.workers < 1):
        raise ValueError("Devices and persistent workers must be positive")
    if a.devices and a.devices > 1 and a.stage != "pretrain":
        raise ValueError("Distributed execution is supported for pretraining")
    if a.loader == "auto":
        shared = (a.store / "shared" / "manifest.json").is_file()
        a.loader = "shared" if shared and a.stage == "pretrain" else "upstream"
    if a.loader == "shared" and (a.stage != "pretrain" or not (a.store / "shared" / "manifest.json").is_file()):
        raise ValueError("Use a pretraining store prepared with python -m mouse_get.shared --store STORE")
    if getattr(a, "fixed_eval_masks", False) and a.loader != "shared":
        raise ValueError("Fixed evaluation masks require the shared ATAC loader")
    if getattr(a, "score_splits", False) and (a.loader != "shared" or not a.fixed_eval_masks):
        raise ValueError("Split scoring requires the shared loader and fixed evaluation masks")
    if a.val_chrom == a.test_chrom or (a.batch_size is not None and a.batch_size < 2):
        raise ValueError("Use distinct held-out chromosomes and a batch size of at least two")
    if a.resume and not a.fit:
        raise ValueError("Use --resume only to continue a fit")
    if a.stage == "pretrain" and a.mouse_checkpoint:
        raise ValueError("Pretraining starts from random initialization")
    if a.fit and a.stage == "finetune" and not (a.mouse_checkpoint or a.resume):
        raise ValueError("Supply --mouse-checkpoint for expression fine-tuning")
    if a.fit and not a.resume and (a.output / "mouse-get" / a.name / "checkpoints").exists():
        raise ValueError("Choose a new run name or resume the matching mouse checkpoint")
    provenance = json.loads((a.store / "provenance.json").read_text())
    if provenance["assembly"] != "mm10" or provenance["cluster_order_sha256"] != ORDER_SHA256:
        raise ValueError("Expected an mm10 export with the pinned GET vocabulary")
    if a.loader == "shared":
        from .shared import shared_axes
        names, available, chromosomes = shared_axes(a.store, provenance["n_peaks"])
    else:
        if not (a.store / "regions.zarr").is_dir():
            raise ValueError("The upstream loader needs regions.zarr. Use --loader shared for the portable pretraining export.")
        root = zarr.open_group(str(a.store / "regions.zarr"), mode="r")
        names = root["motif_names"][:].tolist()
        available = sorted(root["atpm"].array_keys())
        chromosomes = {name.split(":")[0] for name in root["peak_names"][:]}
    if hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest() != ORDER_SHA256:
        raise ValueError("Unexpected motif columns or order")
    keys = a.contexts.split(",") if a.contexts else available
    if not keys or not set(keys).issubset(available) or len(keys) != len(set(keys)):
        raise ValueError("Select distinct context keys from the store")
    if not {a.val_chrom, a.test_chrom}.issubset(chromosomes):
        raise ValueError("The store must include the chosen validation and test chromosomes")
    cohorts = {key.split("%2F")[0] for key in keys}
    collapsed = uses_collapsed_labels(a.stage, keys)
    if (a.collapsed_aging or a.collapsed_aging_pilot) and not collapsed:
        raise ValueError("Collapsed aging requires pretraining with Table S2 collapsed aging contexts")
    if a.collapsed_aging_pilot and a.epochs is None:
        a.epochs = 2
    a.aging_mode = ("collapsed" if collapsed else "organ") if "aging" in cohorts else None
    mouse_atlas = cohorts & {"aging", "development"}
    if mouse_atlas and provenance.get("accessibility") != ATLAS_ACCESSIBILITY:
        message = f"Re-export mouse ATAC with the {ATAC_CUTOFF} cutoff on the full atlas before scaling"
        if a.fit or collapsed or a.evaluate_checkpoint:
            raise ValueError(message)
        warnings.warn(f"Inspecting a legacy store. {message} before training.")
    if (a.fit or collapsed) and mouse_atlas:
        contexts = read_tsv(a.store / "contexts.tsv").set_index("zarr_key", verify_integrity=True)
        if "observed_nuclei" not in contexts or not set(keys) <= set(contexts.index):
            raise ValueError("Re-export with observed nuclei counts to verify the ATAC depth cutoff")
        if not contexts.loc[keys, "observed_nuclei"].ge(MIN_ATAC_NUCLEI).all():
            raise ValueError(f"A selected ATAC context has fewer than {MIN_ATAC_NUCLEI} observed nuclei")
        if collapsed:
            if not {"label", "level"} <= set(contexts):
                raise ValueError("Re-export with Table S2 collapsed aging labels")
            selected_aging = contexts.loc[[key for key in keys if key.startswith("aging%2F")]]
            if not (selected_aging.level.eq("collapsed") &
                    selected_aging.label.isin(read_tsv(LABELS).collapsed_label)).all():
                raise ValueError("Aging context labels must match the collapsed main types in Table S2")
    if a.fit and "aging" in cohorts and not collapsed:
        roster = a.store / "aging-parents.tsv"
        if provenance.get("aging_parent_count") != 386 or not roster.is_file():
            raise ValueError("Use the 386-parent starting roster for catalog and export before fitting an aging store")
        if roster_digest(read_parents(roster, read_tsv(LABELS))) != provenance.get("aging_parents_sha256"):
            raise ValueError("The starting roster differs from the cohort recorded at export")
    if (a.fit or collapsed) and {"development", "aging"} <= cohorts:
        if provenance.get("atlas_union_sha256") != json.loads(UNION_SUMMARY.read_text())["joint_bed_sha256"]:
            raise ValueError("Re-export the mixed-cohort store from the development–aging union before training")
    return keys, provenance
