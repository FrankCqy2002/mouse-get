"""Recover MACS3 summits independently for all published developmental L3 profiles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from mouse_get.io import MM10_CHROMS, write_json
from mouse_get.prepare import file_hash

CALLER = Path(__file__).with_name("macs3_summits.py").resolve()
BLOCK = 4_000_000


def scan(job):
    from bpcells.experimental.fragments import PrecalculatedInsertionMatrix
    path, chrom, size, library, target, python = job
    matrix = PrecalculatedInsertionMatrix(str(path))
    tmp = target.with_suffix(".tmp")
    observed = 0
    with subprocess.Popen([python, CALLER, chrom, str(size), str(library), tmp],
                          stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for start in range(0, size, BLOCK):
                end = min(size, start + BLOCK)
                query = pd.DataFrame(dict(chrom=[chrom], start=[start], end=[end]))
                counts = matrix.get_counts(query)[0, 0]
                pos = np.flatnonzero(counts)
                sites = np.repeat(pos.astype("<i4") + start, counts[pos])
                stream.write(sites)
                observed += len(sites)
        if proc.wait():
            raise RuntimeError(f"MACS3 failed for {path.name} {chrom}")
    with np.load(tmp) as data:
        if int(data["insertions"]) != observed:
            raise ValueError("MACS3 input count mismatch")
        n = len(data["calls"])
    tmp.replace(target)
    return observed, n


def schedule(jobs, workers, budget):
    # Limit concurrent dense chromosomes. Estimates include MACS3 scratch on tmpfs.
    pending = []
    genome_length = sum(job[2] for job in jobs if job[0] == jobs[0][0])
    for job in jobs:
        _, _, size, library, target, _ = job
        if target.exists():
            continue
        millions = size / 1e6
        depth = library / genome_length
        mb = int(260 + millions * min(74, 130 * depth))
        pending.append((job, mb))
    if any(mb > budget for _, mb in pending):
        raise ValueError("Increase --memory-mb for the largest chromosome")
    running = {}
    completed = len(jobs) - len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or running:
            while pending and len(running) < workers:
                # Spread workers over profiles so deep profiles progress alongside smaller ones.
                used = {job[0] for job, _ in running.values()}
                k = next((i for i, (job, mb) in enumerate(pending)
                          if job[0] not in used and mb <= budget), None)
                if k is None:
                    k = next((i for i, (_, mb) in enumerate(pending) if mb <= budget), None)
                if k is None:
                    break
                job, mb = pending.pop(k)
                budget -= mb
                running[pool.submit(scan, job)] = (job, mb)
            for fut in wait(running, return_when=FIRST_COMPLETED).done:
                job, mb = running.pop(fut)
                budget += mb
                observed, n = fut.result()
                completed += 1
                print(completed, job[0].name, job[1], observed, n, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--macs-python", default=sys.executable)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--memory-mb", type=int, default=20000)
    a = p.parse_args()
    if a.workers < 1 or a.memory_mb < 1:
        p.error("Require a positive worker count and memory budget")
    sizes = pd.read_csv(a.development / "raw/reference/mm10.chrom.sizes", sep="\t", header=None).set_index(0)[1]
    offsets, length = {}, 0
    for chrom in MM10_CHROMS:
        offsets[chrom] = length
        length += int(sizes[chrom])
    catalog = pd.read_csv(a.development / "processed/metadata/level3_catalog.tsv", sep="\t")
    if not catalog.subtype_uid.is_unique or catalog.empty:
        raise ValueError("Expected unique L3 profiles")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs, sources = [], {}
    for uid in sorted(catalog.subtype_uid):
        path = a.development / "processed/bpcells" / uid
        meta = json.loads((path / "attrs.json").read_text())
        qc = json.loads((path / "validation.json").read_text())
        library, = json.loads((path / "library_size.json").read_text())["library_sizes"]
        if (meta["assembly"] != "mm10" or meta["celltypes"] != [uid] or
                json.loads((path / "chrom_offsets.json").read_text()) != offsets or
                qc["shape"] != [1, length] or qc["subtype_uid"] != uid or
                library != qc["insertions"] or not qc["direct_window_match"]):
            raise ValueError(f"Invalid profile {uid}")
        sources[uid] = dict(completion=file_hash(path/"completion.json"), library=library)
        (a.out/uid).mkdir(exist_ok=True)
        for chrom in MM10_CHROMS:
            jobs.append((path, chrom, int(sizes[chrom]), library, a.out/uid/f"{chrom}.npz", a.macs_python))
    meta = dict(stores=sources, sizes={c:int(sizes[c]) for c in MM10_CHROMS},
                caller=file_hash(CALLER), macs3="3.1.0", shift=-100, extsize=200, local_bp=10000,
                genome_size=2652783500, min_length=200, max_gap=50, q=0.1, q_scope="L3 by chromosome")
    manifest = a.out/"sources.json"
    if not manifest.exists() and any(a.out.glob("*/*.npz")):
        raise ValueError("Cached chromosome calls lack a source manifest")
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Source or peak caller changed. Use a new output directory.")
    write_json(manifest, meta)
    jobs.sort(key=lambda job: -job[3])
    schedule(jobs, a.workers, a.memory_mb)
    report = []
    for uid, info in sources.items():
        total = n = 0
        for chrom in MM10_CHROMS:
            with np.load(a.out/uid/f"{chrom}.npz") as data:
                total += int(data["insertions"])
                n += len(data["calls"])
        if total != info["library"]:
            raise ValueError(f"Library total mismatch for {uid}")
        report.append((uid, total, n))
    pd.DataFrame(report, columns=["subtype_uid", "insertions", "summits"]).to_csv(
        a.out/"profiles.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
