"""Prepare one memory-mapped mm10 motif matrix for GET pretraining on a GPU host."""
import argparse
import json
from pathlib import Path

import numpy as np

from .io import MM10_CHROMS, read_tsv, staged_directory, write_json
from .masking import fixed_count_mask
from .prepare import file_hash
from .reference import ATLAS_ACCESSIBILITY, ORDER_SHA256


def build_shared(store):
    """Build a read-only acceleration cache from a finished ATAC Zarr export."""
    import zarr

    store = Path(store)
    meta = json.loads((store / "provenance.json").read_text())
    if (meta["assembly"] != "mm10" or meta["cluster_order_sha256"] != ORDER_SHA256
            or meta["accessibility"] != ATLAS_ACCESSIBILITY):
        raise ValueError("Expected the current mouse atlas and GET motif vocabulary")
    source = zarr.open_group(str(store / "regions.zarr"), mode="r")
    keys = sorted(source["atpm"].array_keys())
    passing = read_tsv(store / "contexts.tsv").set_index("zarr_key", verify_integrity=True).accessible_peaks
    if not keys or set(keys) != set(passing.index) or "expression_positive" in source:
        raise ValueError("Use an ATAC-only export with one context record per accessibility vector")
    n, width = source["data"].shape
    if (n, width) != (meta["n_peaks"], 282):
        raise ValueError("Wrong motif matrix dimensions")
    with staged_directory(store / "shared") as dest:
        def allocate(name, shape, dtype):
            return np.lib.format.open_memmap(dest / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)

        motifs = allocate("motifs", (n, width), np.float32)
        coords = allocate("coords", (n, 3), np.int32)
        rank = {c: i for i, c in enumerate(MM10_CHROMS)}
        for lo in range(0, n, 32768):
            block = source["data"][lo:lo + 32768]
            if not np.isfinite(block).all():
                raise ValueError("Non-finite motif scores")
            motifs[lo:lo + len(block)] = block
        for i, name in enumerate(source["peak_names"][:]):
            chrom, interval = name.split(":")
            start, end = interval.split("-")
            coords[i] = rank[chrom], int(start), int(end)
        if (np.diff(coords[:, 0]) < 0).any():
            raise ValueError("Expected chromosome-sorted peaks")
        offsets = np.r_[0, np.cumsum(passing.loc[keys].to_numpy(dtype=np.int64))]
        rows = allocate("rows", (int(offsets[-1]),), np.int32)
        scores = allocate("atpm", rows.shape, np.float32)
        scale = allocate("scale", (len(keys), width), np.float32)
        for i, key in enumerate(keys):
            signal = source["atpm"][key][:]
            index = np.flatnonzero(signal)
            if (not len(index) or len(index) != passing[key] or signal.shape != (n,)
                    or not np.isfinite(signal).all() or (signal < 0).any()):
                raise ValueError(f"Invalid ATAC vector for {key}")
            rows[offsets[i]:offsets[i+1]] = index
            scores[offsets[i]:offsets[i+1]] = signal[index]
            # GET scales over all passing peaks for this context before the chromosome split.
            maximum = np.full(width, -np.inf, dtype=np.float32)
            for lo in range(0, len(index), 8192):
                np.maximum(maximum, motifs[index[lo:lo+8192]].max(axis=0), out=maximum)
            scale[i] = np.where(maximum == 0, 1, maximum)
        for arr in (motifs, coords, rows, scores, scale):
            arr.flush()
        write_json(dest / "manifest.json", {
            "schema": 1, "keys": keys, "offsets": offsets.tolist(),
            "names": source["motif_names"][:].tolist(),
            "provenance_sha256": file_hash(store / "provenance.json"),
            "contexts_sha256": file_hash(store / "contexts.tsv"),
        })
    print(f"Prepared {n:,} motif rows for {len(keys)} profiles and {offsets[-1]:,} passing entries")


def window_starts(coords, rng, length, step):
    """Vectorize the pinned RegionMotifDataset.setup loop, including its next-peak span test."""
    chrom = coords[:, 0]
    cuts = np.r_[0, 1 + np.flatnonzero(chrom[1:] != chrom[:-1]), len(chrom)]
    offsets = np.concatenate([np.arange(i, j - 1, step) for i, j in zip(cuts, cuts[1:])])
    first = np.maximum(0, offsets + rng.randint(-step // 2, step // 2, len(offsets)))
    first = first[first + length < len(coords)]
    span = coords[first + length, 2] - coords[first, 1]
    return first[(span >= 0) & (span <= 5_000_000) & (chrom[first] == chrom[first + length - 1])]


def read_manifest(store):
    manifest = json.loads((store / "shared/manifest.json").read_text())
    if (manifest["schema"] != 1
            or file_hash(store / "provenance.json") != manifest["provenance_sha256"]
            or file_hash(store / "contexts.tsv") != manifest["contexts_sha256"]):
        raise ValueError("Shared files and export metadata differ. Rebuild the shared directory.")
    return manifest


def shared_axes(store, n_peaks):
    """Check the shared export and read its axes without a second copy in Zarr."""
    meta = read_manifest(store)
    keys = meta["keys"]
    profiles = read_tsv(store / "contexts.tsv").set_index("zarr_key", verify_integrity=True)
    expected = np.r_[0, profiles.loc[keys, "accessible_peaks"].cumsum()]
    if keys != sorted(profiles.index) or not np.array_equal(meta["offsets"], expected):
        raise ValueError("Profile keys or accessibility counts differ from the shared export")
    n_rows = int(expected[-1])
    sizes = {"motifs": (n_peaks, 282), "scale": (len(keys), 282), "rows": (n_rows,),
             "atpm": (n_rows,), "coords": (n_peaks, 3)}
    for name, shape in sizes.items():
        data = np.load(store / "shared" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        dtype = np.int32 if name in {"coords", "rows"} else np.float32
        if data.shape != shape or data.dtype != dtype:
            raise ValueError(f"Invalid shared {name} array")
        if name == "coords":
            ranks = np.unique(data[:, 0])
            if np.any((ranks < 0) | (ranks >= len(MM10_CHROMS))):
                raise ValueError("Unexpected chromosome in shared coordinates")
            chromosomes = {MM10_CHROMS[i] for i in ranks}
    return meta["names"], keys, chromosomes


class SharedPretrainDataset:
    """Keep only window indices in process memory. All large arrays are file-backed."""

    def __init__(self, args, cfg, split):
        self.folder = Path(args.store) / "shared"
        manifest = read_manifest(self.folder.parent)
        self.motif_names = manifest["names"]
        self.position = {key: i for i, key in enumerate(manifest["keys"])}
        self.offsets = manifest["offsets"]
        self.num_region_per_sample = cfg.dataset.num_region_per_sample
        self.quantitative_atac = cfg.dataset.quantitative_atac
        self.mask_ratio = cfg.dataset.mask_ratio
        self.mask_sampling = cfg.training.mask_sampling
        # Training remains stochastic. Each evaluation window has the same mask
        # regardless of worker scheduling, rank count or validation pass.
        self.mask_seed = None
        if getattr(args, "fixed_eval_masks", False) and (split != "train" or getattr(args, "score_splits", False)):
            self.mask_seed = (args.seed, {"train": 0, "val": 1, "test": 2}[split])
        self.sample_indices = []
        self._open()
        rng = np.random.RandomState(args.seed)
        folds = np.array(["val" if c == args.val_chrom else "test" if c == args.test_chrom
                          else "train" for c in MM10_CHROMS])
        length = self.num_region_per_sample
        for key in cfg.dataset.celltypes.split(","):
            i = self.position[key]
            peaks = self.coords[self.rows[self.offsets[i]:self.offsets[i+1]]]
            starts = window_starts(peaks, rng, length, cfg.dataset.sampling_step)
            self.sample_indices.extend((key, j, j + length)
                                       for j in starts[folds[peaks[starts, 0]] == split].tolist())

    def _open(self):
        for name in ("motifs", "coords", "atpm", "rows", "scale"):
            setattr(self, name, np.load(self.folder / (name + ".npy"), mmap_mode="r", allow_pickle=False))

    def __getstate__(self):
        # Spawned workers reopen files instead of serializing entire memmaps.
        return {k: v for k, v in vars(self).items() if not isinstance(v, np.memmap)}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, index):
        key, start, stop = self.sample_indices[index]
        i = self.position[key]
        offset = self.offsets[i]
        subset = slice(offset + start, offset + stop)
        pos = self.rows[subset]
        peaks = self.coords[pos]
        signal = self.atpm[subset].copy()
        motif = self.motifs[pos] / self.scale[i]
        np.minimum(motif, 1, out=motif)
        values = np.empty((len(pos), motif.shape[1] + 1), dtype=np.float32)
        values[:, :-1] = motif
        values[:, -1] = signal / signal.max() if self.quantitative_atac else 1
        rng = np.random if self.mask_seed is None else np.random.default_rng((*self.mask_seed, index))
        if self.mask_sampling == "fixed_count":
            mask = fixed_count_mask(len(pos), self.mask_ratio, rng)
        elif self.mask_seed is None:
            mask = np.random.choice([0, 1], size=len(pos), p=[1 - self.mask_ratio, self.mask_ratio])
        else:
            mask = (rng.random(len(pos)) < self.mask_ratio).astype(np.int64)
        return {
            "region_motif": values, "mask": mask, "atpm": signal[:, None],
            "chromosome": MM10_CHROMS[peaks[0, 0]], "peak_coord": peaks[:, 1:].astype(np.int64),
            "exp_label": np.zeros((len(pos), 2), dtype=np.float32), "celltype": key,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    build_shared(parser.parse_args().store)
