"""Intersect per-L3 MACS3 summits with the published master and add to the aging BED."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mouse_get.io import ATLAS_PEAK_WIDTH, MM10_CHROMS, staged_directory, write_json
from mouse_get.prepare import file_hash

LEFT = ATLAS_PEAK_WIDTH // 2
RIGHT = ATLAS_PEAK_WIDTH - LEFT
FIELDS = ["call_start", "call_end", "center", "pileup", "pscore", "qscore"]
STATUS = ["outside_master", "boundary", "overlaps_aging", "overlaps_development", "added"]


def assign_summits(calls, master, aging, size):
    """Input is one chromosome. Master intervals and aging centers are sorted and disjoint."""
    s, e = master.start.to_numpy(), master.end.to_numpy()
    if (not len(s) or (s < 0).any() or (e > size).any() or (e <= s).any()
            or (s[1:] < e[:-1]).any()):
        raise ValueError("Invalid or overlapping published developmental intervals")
    aging = np.asarray(aging, dtype=np.int64)
    if len(aging) and (aging[0] < LEFT or aging[-1] + RIGHT > size
                       or (np.diff(aging) < ATLAS_PEAK_WIDTH).any()):
        raise ValueError("Invalid or overlapping aging anchors")
    c = calls.center.to_numpy(dtype=np.int64)
    # Membership uses the summit base, before expansion. A long interval can
    # contribute several independent summits, or none if no call was recovered.
    interval = np.searchsorted(s, c, side="right") - 1
    inside = (interval >= 0) & (c < e[interval])
    valid = inside & (c >= LEFT) & (c + RIGHT <= size)
    status = np.where(inside, 1, 0)
    status[valid] = 3
    if len(aging):
        i = np.searchsorted(aging, c)
        left = aging[np.maximum(i - 1, 0)]
        right = aging[np.minimum(i, len(aging) - 1)]
        distance = np.minimum(abs(left - c), abs(right - c))
        status[valid & (distance < ATLAS_PEAK_WIDTH)] = 2
    # Rank by MACS3 -log10(p) with -log10(q) and position as tie breakers.
    # Profile IDs are the lexicographic ranks of the L3 store names.
    idx = np.flatnonzero(status == 3)
    order = np.lexsort((calls.profile.to_numpy()[idx], c[idx],
                        -calls.qscore.to_numpy()[idx], -calls.pscore.to_numpy()[idx]))
    occupied = {}
    for i in idx[order]:
        center = int(c[i])
        key = center // ATLAS_PEAK_WIDTH
        if any(k in occupied and abs(center - occupied[k]) < ATLAS_PEAK_WIDTH
               for k in (key - 1, key, key + 1)):
            continue
        occupied[key] = center
        status[i] = 4
    return status, np.where(inside, interval, -1)


def read_calls(directory, uids, chrom, size, totals):
    parts = []
    for i, uid in enumerate(uids):
        with np.load(directory / uid / f"{chrom}.npz") as data:
            raw = data["calls"]
            total = int(data["insertions"])
        if (raw.ndim != 2 or raw.shape[1] != len(FIELDS) or not np.isfinite(raw).all()
                or (raw[:, :3] != np.floor(raw[:, :3])).any()
                or (raw[:, 0] < 0).any() or (raw[:, 1] > size).any()
                or (raw[:, 2] < raw[:, 0]).any() or (raw[:, 2] >= raw[:, 1]).any()
                or (raw[:, 3] <= 0).any() or (raw[:, 5] < 1).any() or total <= 0):
            raise ValueError(f"Invalid MACS3 output for {uid} {chrom}")
        part = pd.DataFrame(raw, columns=FIELDS)
        part["profile"] = i
        totals[i] += total
        parts.append(part)
    calls = pd.concat(parts, ignore_index=True)
    for col in FIELDS[:3]:
        calls[col] = calls[col].astype(np.int64)
    return calls.sort_values(["center", "profile"], ignore_index=True)


def write_bed(handle, chrom, centers, flank, names=None):
    bed = pd.DataFrame(dict(chrom=chrom, start=centers - flank, end=centers + flank + 1))
    if names is not None:
        bed["subtype_uid"] = names
    bed.to_csv(handle, sep="\t", header=False, index=False)


def build_from_summits(a, dev, age, sizes, summary):
    directory = a.development_summits
    meta = json.loads((directory/"sources.json").read_text())
    uids = sorted(meta["stores"])
    receipt = pd.read_csv(directory/"profiles.tsv", sep="\t").set_index("subtype_uid").sort_index()
    if (not uids or receipt.index.tolist() != uids or
            meta["sizes"] != {c: int(sizes[c]) for c in MM10_CHROMS} or
            meta["caller"] != file_hash(Path(__file__).with_name("macs3_summits.py"))):
        raise ValueError("Inconsistent profiles, mm10 chromosome sizes or MACS3 caller")
    counts = np.zeros((len(uids), len(STATUS)), dtype=np.int64)
    totals = np.zeros(len(uids), dtype=np.int64)
    recovered = multi = 0
    summary.update(
        method="Per-L3 MACS3 summits inside the published development master. Preserve aging coordinates.",
        overlap_policy="Aging first. Rank development by decreasing -log10(p), then decreasing -log10(q), smaller summit, lexicographic subtype UID. Reject direct overlaps only.",
        summit_calling=meta)
    with staged_directory(a.out) as out:
        bed = out/"joint-peaks.bed"
        with (bed.open("w") as joint,
              gzip.open(out/"development-summits.bed.gz", "wt", compresslevel=1) as raw,
              gzip.open(out/"development-501.bed.gz", "wt", compresslevel=1) as trimmed,
              gzip.open(out/"development-additions.bed.gz", "wt") as additions,
              gzip.open(out/"winning-calls.tsv.gz", "wt") as winners,
              gzip.open(out/"development-intervals.tsv.gz", "wt") as intervals):
            for chrom in MM10_CHROMS:
                master = dev.loc[dev.chrom.eq(chrom)].sort_values("start").reset_index(drop=True)
                anchors = np.sort(age.loc[age.chrom.eq(chrom), "center"].to_numpy())
                calls = read_calls(directory, uids, chrom, sizes[chrom], totals)
                status, interval = assign_summits(calls, master, anchors, sizes[chrom])
                profiles = calls.profile.to_numpy()
                names = np.asarray(uids, dtype=object)[profiles]
                centers = calls.center.to_numpy()
                valid, keep = status >= 2, status == 4
                np.add.at(counts, (profiles, status), 1)
                write_bed(raw, chrom, centers, 0, names)
                write_bed(trimmed, chrom, centers[valid], LEFT, names[valid])
                write_bed(additions, chrom, centers[keep], LEFT)
                write_bed(joint, chrom, np.sort(np.r_[anchors, centers[keep]]), LEFT)
                detail = calls.loc[keep, FIELDS].copy()
                detail.insert(0, "chrom", chrom)
                detail["subtype_uid"] = names[keep]
                detail["master_start"] = master.start.to_numpy()[interval[keep]]
                detail["master_end"] = master.end.to_numpy()[interval[keep]]
                detail.to_csv(winners, sep="\t", index=False, header=chrom == MM10_CHROMS[0])
                master["summits"] = np.bincount(interval[valid], minlength=len(master))
                master["added"] = np.bincount(interval[keep], minlength=len(master))
                master.to_csv(intervals, sep="\t", index=False, header=chrom == MM10_CHROMS[0])
                recovered += int((master.summits > 0).sum())
                multi += int((master.added > 1).sum())
                print(chrom, len(calls), int(keep.sum()), flush=True)
        expected = [meta["stores"][uid]["library"] for uid in uids]
        if (not np.array_equal(totals, expected) or not np.array_equal(totals, receipt.insertions)
                or not np.array_equal(counts.sum(axis=1), receipt.summits)):
            raise ValueError("MACS3 calls or insertion totals differ from the profile receipts")
        receipt[STATUS] = counts
        receipt.to_csv(out/"profile-audit.tsv", sep="\t")
        added = int(receipt.added.sum())
        summary.update(joint_bed_sha256=file_hash(bed), peaks=len(age)+added, aging_summits=len(age),
                       added_development_centers=added, development_profiles=len(uids),
                       development_insertions=int(totals.sum()), development_summits=int(counts.sum()),
                       development_outcomes={key:int(receipt[key].sum()) for key in STATUS},
                       master_intervals_recovered=recovered, master_intervals_without_summit=len(dev)-recovered,
                       master_intervals_with_multiple_additions=multi)
        write_json(out/"summary.json", summary)
        print(f"{len(age):,} aging + {added:,} development = {len(age)+added:,} peaks")
