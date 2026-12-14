"""Build a common mm10 BED for both atlases and audit the widths and source intervals."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mouse_get.io import ATLAS_PEAK_WIDTH, MM10_CHROMS, staged_directory, write_json
from mouse_get.prepare import file_hash

BED = ["chrom", "start", "end"]
LEFT_FLANK = ATLAS_PEAK_WIDTH // 2
# BED end is exclusive. Include the center base in an odd-width interval.
END_OFFSET = ATLAS_PEAK_WIDTH - LEFT_FLANK


def read_native(path, source, sizes):
    peaks = pd.read_csv(path, sep="\t", usecols=[0, 1, 2], header=None, names=BED,
                        dtype={"chrom": "category", "start": np.int64, "end": np.int64})
    keep = peaks.chrom.isin(MM10_CHROMS)
    dropped = int((~keep).sum())
    peaks = peaks.loc[keep].copy()
    if peaks.empty or peaks.duplicated().any():
        raise ValueError(f"Expected unique native peaks on primary chromosomes in {path}")
    chrom = pd.Categorical(peaks.chrom, categories=MM10_CHROMS, ordered=True)
    if ((peaks.start < 0) | (peaks.end <= peaks.start) |
        (peaks.end.to_numpy() > sizes.loc[list(MM10_CHROMS)].to_numpy()[chrom.codes])).any():
        raise ValueError(f"Peak exceeds mm10 bounds in {path}")
    peaks["chrom"] = chrom
    peaks["source"] = pd.Categorical([source] * len(peaks), categories=["development", "aging"])
    return peaks, dropped


def width_stats(table):
    width = table.end - table.start
    q = width.quantile([.25, .5, .75, .95, .99])
    return {"regions": len(table), "min": int(width.min()), "p25": float(q[.25]),
            "median": float(q[.5]), "p75": float(q[.75]), "p95": float(q[.95]),
            "p99": float(q[.99]), "max": int(width.max()), "over_5000_bp": int((width > 5000).sum())}


def select_peaks(aging, development, size):
    """Greedily keep published aging summits, followed by signal-ranked development centers."""
    native = pd.concat([aging, development], ignore_index=True)
    centers = native.center.to_numpy(dtype=np.int64)
    if ((centers < LEFT_FLANK) | (centers + END_OFFSET > size)).any():
        raise ValueError(f"A centered {ATLAS_PEAK_WIDTH}-bp window would cross a chromosome boundary")
    bins = {}
    owners = []
    for center in centers:
        key = int(center) // ATLAS_PEAK_WIDTH
        hits = [bins[k] for k in (key - 1, key, key + 1)
                if k in bins and abs(center - bins[k]) < ATLAS_PEAK_WIDTH]
        if hits:
            # Every discarded row has a direct overlapping representative.
            winner = min(hits, key=lambda s: (abs(center-s), s))
        else:
            winner = int(center)
            bins[key] = winner
        owners.append(winner)
    native["winning_center"] = owners
    native["kept"] = ~native.duplicated("winning_center")
    if not native.iloc[:len(aging)].kept.all():
        raise ValueError("Expected a non-overlapping published aging consensus")
    return native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["development", "aging", "chrom-sizes", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--development-summits", type=Path, help="Per-L3 results from development_summits.py")
    group.add_argument("--development-centers", type=Path, help="Reproduce the historical pooled-window estimate")
    a = p.parse_args()
    sizes = pd.read_csv(a.chrom_sizes, sep="\t", names=["chrom", "size"]).set_index("chrom")["size"]
    dev = pd.read_csv(a.development, usecols=["chr","start","end"]).rename(columns={"chr":"chrom"})
    omitted_dev = int((~dev.chrom.isin(MM10_CHROMS)).sum())
    dev = dev[dev.chrom.isin(MM10_CHROMS)].copy()
    age, omitted_age = read_native(a.aging, "aging", sizes)
    if not (age.end-age.start).eq(501).all():
        raise ValueError("Expected the summit-centered 501-bp aging atlas intervals")
    # The published aging intervals span 501 bp independently of the model width.
    age["center"] = (age.start + age.end) // 2
    age["signal"] = pd.array([pd.NA]*len(age), dtype="Int64")
    summary = dict(assembly="mm10", width_bp=ATLAS_PEAK_WIDTH, coordinate_system="zero-based half-open",
                   sources={"development": dict(file=a.development.name, sha256=file_hash(a.development),
                          excluded_nonprimary=omitted_dev, width_bp=width_stats(dev)),
                            "aging": dict(file=a.aging.name, sha256=file_hash(a.aging),
                          excluded_nonprimary=omitted_age, width_bp=width_stats(age))})
    if a.development_summits:
        if __package__:
            from .summit_union import build_from_summits
        else:
            from summit_union import build_from_summits
        return build_from_summits(a, dev, age, sizes, summary)

    provenance = json.loads((a.development_centers/"sources.json").read_text())
    if provenance["source_sha256"] != summary["sources"]["development"]["sha256"]:
        raise ValueError("Center estimates belong to a different developmental atlas")
    summary["sources"]["development"]["center_estimation"] = provenance
    summary.update(method="Historical pooled-window estimate. Preserve aging MACS3 summits, then greedily retain development centers ranked by peak 200-bp pooled insertion count.",
                   overlap_policy=f"Direct overlap of half-open {ATLAS_PEAK_WIDTH}-bp windows. Age anchors first. Development ties: smaller center, native start, then native end.",
                   center_ties="Highest 200-bp insertion sum, closest window to native midpoint, then leftmost. Zero signal uses the same tie rule.")
    total_age = total_dev = shared = no_signal = 0
    with staged_directory(a.out) as out:
        bed = out/"joint-peaks.bed"
        with bed.open("w") as coord, gzip.open(out/"native-members.tsv.gz", "wt") as members:
            members.write("chrom\tstart\tend\tsource\tcenter\tsignal\twinning_center\tkept\n")
            for c in MM10_CHROMS:
                g = pd.read_csv(a.development_centers/f"{c}.tsv", sep="\t", names=BED+["center","signal"])
                expected = dev.loc[dev.chrom.eq(c), BED].sort_values(BED).reset_index(drop=True)
                if not g[BED].equals(expected) or expected.duplicated().any():
                    raise ValueError(f"Development centers do not match native calls on {c}")
                if ((g.start<0) | (g.end>sizes[c]) | (g.center<g.start) | (g.center>=g.end) | (g.signal<0)).any():
                    raise ValueError(f"Invalid development call on {c}")
                g["source"] = "development"
                no_signal += int(g.signal.eq(0).sum())
                g = g.sort_values(["signal","center","start","end"], ascending=[False,True,True,True])
                a_chr = age[age.chrom.eq(c)].sort_values("center")
                rows = select_peaks(a_chr, g, sizes[c])
                rows[BED+["source","center","signal","winning_center","kept"]].to_csv(
                    members, sep="\t", index=False, header=False, na_rep=".")
                keep = rows.loc[rows.kept].sort_values("center")
                coords = pd.DataFrame(dict(chrom=c, start=keep.center - LEFT_FLANK,
                                           end=keep.center + END_OFFSET))
                coords.to_csv(coord, sep="\t", index=False, header=False)
                total_age += len(a_chr)
                total_dev += len(keep)-len(a_chr)
                shared += len(set(rows.loc[rows.source.eq("development"),"winning_center"]) & set(a_chr.center))
        summary.update(joint_bed_sha256=file_hash(bed), peaks=total_age+total_dev,
                       aging_summits=total_age, added_development_centers=total_dev,
                       aging_summits_assigned_development_calls=shared, development_zero_signal=no_signal)
        write_json(out/"summary.json", summary)
        print(f"{total_age:,} aging + {total_dev:,} development = {total_age+total_dev:,} peaks")


if __name__ == "__main__":
    main()
