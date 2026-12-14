"""Call MACS3 on one chromosome of an L3 profile from streamed int32 insertion sites."""
import argparse
import logging
import sys

import numpy as np
from MACS3.Signal.CallPeakUnit import CallerFromAlignments
from MACS3.Signal.FixWidthTrack import FWTrack
from MACS3.Utilities.Constants import EFFECTIVEGS, MACS_VERSION


def call(chrom, size, library, stream):
    if MACS_VERSION != "3.1.0":
        raise RuntimeError("Use MACS3 3.1.0 for the array-based FWTrack interface")
    track = FWTrack(fw=1, threads=1)
    strand = np.empty(0, np.int32)
    # Both ends have already been converted to genomic insertion positions.
    # With symmetric extension, the choice of the FWTrack strand has no effect.
    last = -1
    while block := stream.read(4 * 1024 * 1024):
        sites = np.frombuffer(block, dtype="<i4")
        if sites[0] < last or sites[-1] >= size or np.any(sites[1:] < sites[:-1]):
            raise ValueError("Invalid or unsorted insertion coordinates")
        last = sites[-1]
        track.add_loc_arrays(chrom, sites, strand)
    track.finalize()
    if not 0 < track.total <= library:
        raise ValueError("Empty or inconsistent insertion track")
    track.set_rlengths({chrom: size})
    # MACS3 PeakDetect without control, --nomodel --shift -100 --extsize 200,
    # --keep-dup all. Use full L3 depth for the global background, even though
    # q-values are calculated independently per chromosome.
    caller = CallerFromAlignments(track, None, d=200, end_shift=-100, threads=1,
                                  lambda_bg=200 * library / EFFECTIVEGS["mm"],
                                  ctrl_d_s=[10000], ctrl_scaling_factor_s=[0.02])
    try:
        peaks = caller.call_peaks(["q"], [1.0], min_length=200, max_gap=50)
        cols = ["start", "end", "summit", "pileup", "pscore", "qscore"]
        data = np.asarray([[p[k] for k in cols] for p in peaks.get_data_from_chrom(chrom)],
                          dtype=np.float64).reshape(-1, len(cols))
        return track.total, data
    finally:
        caller.destroy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chrom")
    p.add_argument("size", type=int)
    p.add_argument("library", type=int)
    p.add_argument("out")
    a = p.parse_args()
    logging.disable(logging.INFO)
    total, calls = call(a.chrom.encode(), a.size, a.library, sys.stdin.buffer)
    with open(a.out, "wb") as out:
        np.savez(out, insertions=total, calls=calls)
