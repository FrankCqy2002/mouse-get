import numpy as np
from torch.utils.data import Dataset


def chromosome_splits(bundle, validation, test):
    chromosomes = bundle.regions.chrom.unique().tolist()
    valid = set(validation)
    holdout = set(test)
    available = set(chromosomes)
    if not valid or not holdout or valid & holdout or not (valid | holdout) <= available:
        raise ValueError("Validation and test chromosomes must be disjoint and present in the bundle")
    train = available - valid - holdout
    if not train:
        raise ValueError("At least one chromosome must remain for training")
    return {split: [chrom for chrom in chromosomes if chrom in group]
            for split, group in (("train", train), ("validation", valid), ("test", holdout))}


class RegionInputs:
    def __init__(self, bundle, length):
        self.bundle = bundle
        self.length = length
        coord = bundle.regions
        self.centers = ((coord.start.to_numpy() + coord.end.to_numpy()) // 2).astype(np.int64)
        self.chrom_ranges = {chrom: (int(idx[0]), int(idx[-1]) + 1)
                             for chrom, idx in coord.groupby("chrom", sort=False).indices.items()}

    def window(self, context, first, last, anchor):
        ix = slice(first, last)
        n = last - first
        features = np.zeros((self.length, len(self.bundle.motifs) + 1), dtype=np.float32)
        features[:n, :-1] = np.log1p(self.bundle.motif_counts[ix].astype(np.float32))
        features[:n, -1] = self.bundle.atac[context, ix]
        offsets = np.zeros(self.length, dtype=np.float32)
        offsets[:n] = np.arcsinh((self.centers[ix] - anchor) / 1000.0)
        padding = np.arange(self.length) >= n
        return features, offsets, padding

    def gene_windows(self, flank):
        genes = self.bundle.genes
        result = []
        for gene in genes.itertuples(index=False):
            chrom_start, chrom_end = self.chrom_ranges[gene.chrom]
            centers = self.centers[chrom_start:chrom_end]
            limits = np.searchsorted(centers, [gene.tss - flank, gene.tss + flank + 1])
            left, right = limits + chrom_start
            if not left <= gene.region < right:
                raise ValueError(f"TSS context excludes its promoter for {gene.gene_id}; increase --flank-bp")
            first = max(left, min(gene.region - self.length // 2, right - self.length))
            last = min(first + self.length, right)
            result.append((int(first), int(last), int(gene.region - first)))
        return result


class MaskedRegions(Dataset):
    def __init__(self, inputs, chromosomes, ratio, seed, limit, training):
        self.inputs = inputs
        self.ratio = ratio
        self.seed = seed
        self.windows = []
        for chrom in chromosomes:
            first, last = inputs.chrom_ranges[chrom]
            breaks = np.flatnonzero(np.diff(inputs.centers[first:last]) >= 1_000_000) + first + 1
            boundaries = [first, *breaks, last]
            for left, right in zip(boundaries, boundaries[1:]):
                for start in range(left, right, inputs.length):
                    end = min(start + inputs.length, right)
                    if end - start >= 2:
                        self.windows.append((start, end))
        if not self.windows:
            raise ValueError(f"No windows with two regions for {chromosomes}")
        rng = np.random.default_rng(seed)
        n_contexts = len(inputs.bundle.contexts)
        total = n_contexts * len(self.windows)
        n = min(total, limit)
        if training:
            # Each cohort receives equal expected weight independent of ATAC catalog size.
            groups = list(inputs.bundle.contexts.groupby("cohort").indices.values())
            contexts = np.concatenate([rng.choice(group, len(ix))
                                       for group, ix in zip(groups, np.array_split(np.arange(n), len(groups)))])
            windows = rng.integers(len(self.windows), size=n)
            self.pairs = np.column_stack((contexts, windows))[rng.permutation(n)]
        else:
            encoded = rng.choice(total, size=n, replace=False)
            self.pairs = np.column_stack(divmod(encoded, len(self.windows)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        context, window = self.pairs[index]
        first, last = self.windows[window]
        x, offsets, padding = self.inputs.window(context, first, last, self.inputs.centers[first])
        n = last - first
        count = min(n - 1, max(1, round(n * self.ratio)))
        mask = np.zeros(self.inputs.length, dtype=bool)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
        mask[rng.choice(n, count, replace=False)] = True
        return x, offsets, padding, mask


class GeneTargets(Dataset):
    def __init__(self, inputs, expression, chromosomes, cohort, windows, seed=0, limit=None):
        self.inputs = inputs
        self.expression = expression
        self.windows = windows
        genes = np.flatnonzero(inputs.bundle.genes.chrom.isin(chromosomes))
        contexts = np.flatnonzero(inputs.bundle.contexts.cohort.eq(cohort))
        obs, targets = np.where(np.isfinite(expression[np.ix_(contexts, genes)]))
        self.pairs = np.column_stack((contexts[obs], genes[targets]))
        if not len(self.pairs):
            raise ValueError(f"No {cohort} expression targets for {chromosomes}")
        if limit is not None and limit < len(self.pairs):
            rng = np.random.default_rng(seed)
            self.pairs = self.pairs[rng.choice(len(self.pairs), size=limit, replace=False)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        context, gene = self.pairs[index]
        first, last, promoter = self.windows[gene]
        anchor = int(self.inputs.bundle.genes.tss.iat[gene])
        x, offsets, padding = self.inputs.window(context, first, last, anchor)
        return x, offsets, padding, promoter, self.expression[context, gene], context, gene
