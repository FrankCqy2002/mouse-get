# Genome-wide mouse GET pretraining

The prepared input is `data/genome-265-ac05/mm10-reference` on the preprocessing host. Its contents are sufficient for ATAC pretraining from random weights. The archive, Zarr arrays, raw data and runs stay out of Git. No GPU job or optimization step was run to prepare it.

## What enters training

Use **one integrated mouse atlas** for one pretraining run. All 265 qualifying profiles (10,611,469 observed nuclei) share the same ordered 1,493,934 peaks and the same 282-column motif matrix. A peak is eligible in any profile regardless of which source contributed its coordinates.

The 1,000-nucleus cutoff retains 265 of 284 profiles. Across those profiles, **1,320,769 distinct peaks** pass the accessibility cutoff at least once, yielding **37,500,486 peak–profile pairs**. The other 173,165 peaks remain in the coordinate reference and count denominator. No profile selects them as model inputs.

| Split | Chromosomes | Windows |
| --- | --- | ---: |
| Training | chr1–chr9, chr12–chr19, chrX | 245,543 |
| Validation | chr10 | 14,893 |
| Reserved test | chr11 | 25,197 |

All 265 profiles contribute to every split at seed 0. These are [window counts before batching](genome-windows.tsv). Each example contains 200 accessible peaks on the same chromosome, with 282 motif clusters and one binary ATAC feature. GET constructs each window within a single profile, then shuffles the training windows together. Profiles contribute in proportion to their eligible window counts. The source labels identify the original measurements and support annotation checks. They supply no feature, sampling weight or batch quota. Split construction uses the current GET Zarr sampler’s jittered step of 100 and 5 Mb span check. The [comparison with human GET](reference-workflow.md#which-reconstruction-loss-and-sampler-run) explains the differences in masking, reconstruction targets and sampling.

The [joint mm10 BED](../src/mouse_get/resources/mm10-development-aging.bed.gz) contains non-overlapping 501-bp regions. For each profile separately, filter at `log10(1 + 100000 × peak insertions / total insertions in the joint BED) > 0.05` before scaling. Sum overlapping mm10 Vierstra archetype BED scores in the 282-column order fixed by GET. Compute each profile’s column maxima over its passing peaks before chromosome splitting, as in the released loader. RNA pairing is only needed for expression fine-tuning.

## How human GET allocated compute

| Evidence | Pretraining | Expression fine-tuning |
| --- | --- | --- |
| [Training scheme](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec23) | About one week on 16 NVIDIA V100 GPUs | About 8 hours on 8 A100 GPUs, 100 epochs |
| [Training details](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec25) | 16 V100s or 8 A100s, 800 epochs in about one week | [About one day on 8 A100s](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec26), 100 epochs |
| [Released checkpoint arguments](../src/mouse_get/resources/human-get-region-args.json) | 16 processes × 16 windows = 256 | Binary ATAC used 4 × 64. Quantitative ATAC used 16 × 16. Both give 256. |

One week on 16 V100s translates to about 2,688 V100 GPU-hours. The paper gives no separate measured timing for each pretraining platform. The differing fine-tuning durations and process counts refer to different descriptions or artifacts. The checkpoint metadata alone cannot identify the GPU model, VRAM, number of nodes or host RAM.

All three saved argument sets specify CUDA, distributed execution, NCCL, 10 loader workers and pinned memory. The [historical driver](https://github.com/GET-Foundation/get_model/blob/72f0b57006df510990c082e6759ef51e9dd3f36a/pretrain.py#L260-L311) uses distributed sampling and data parallelism. The [verification script](../scripts/check_reference_args.py) checks the archived metadata without loading checkpoint weights. The [current PC tutorial](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/config/machine/pc.yaml) defaults to one device, eight examples and two workers. Its [region loaders](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/run_region.py#L79-L96) use persistent workers and drop incomplete batches. Its [trainer](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/utils.py#L41-L128) selects Lightning distributed data parallelism on multiple GPUs.

## Pilot on Insomnia

Use [insomnia_pilot.sbatch](../scripts/insomnia_pilot.sbatch) for the ten-epoch pilot from random weights. It uses the full integrated 265-profile store with 245,543 training windows. The pilot requests one GPU, six CPU cores and 32 GiB of host RAM for up to 12 hours. It uses the `pmg` account, group partition `pmg1` and requests `h168` QoS. The scheduler may assign `h012` for a 12-hour request. The live partition advertised A6000 and R6000 GPUs when checked. The [Insomnia GPU examples](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145126/Insomnia%2B-%2BJob%2BExamples) describe `--gres=gpu:1`. Device assignment, GPU memory use and runtime will be known when the pilot runs.

The pilot uses eight windows per microbatch and 32 accumulation steps per full update, giving 960 updates per epoch including a partial final group. All 9,600 planned updates fall within the 40-epoch warmup. Use the pilot to measure GPU memory, throughput, loss stability and checkpoint writing. It is too short to assess convergence.

### Access the staged project

The project directory is `/insomnia001/depts/pmg/users/$USER/mouse_get`. The batch script uses the project's `.venv` when present. The following example uses the configured `pcssh` jump host and the [official Insomnia hostname](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145140/Insomnia%3A%2BGetting%2BStarted).

```bash
ssh -J pcssh "$USER@insomnia.rcs.columbia.edu"
# On Insomnia
cd "/insomnia001/depts/pmg/users/$USER/mouse_get"
source .venv/bin/activate
```

For a fresh deployment, stage the source and integrated input archive described [below](#install-and-check-the-inputs) and install the pinned GET release. Keep large data operations and Python checks on a compute node. The pilot requires no access to the raw ATAC stores. The prepared Insomnia environment uses Python 3.13.6 and CUDA-enabled PyTorch. The resolved packages are recorded in `environment-insomnia.txt` in the cluster project.

Activate the same environment for the checks and submission. The script reads `data/genome-265-ac05/mm10-reference` and writes to `runs/` relative to the checkout by default. The first command below checks the inputs and runs CPU inference. The second checks Slurm scheduling without queuing a job.

```bash
bash scripts/insomnia_pilot.sbatch --check
sbatch --test-only scripts/insomnia_pilot.sbatch --fit
```

**Only submit when ready to start optimization.** Run this from the checkout on the Insomnia submit node.

```bash
sbatch scripts/insomnia_pilot.sbatch --fit
```

Inspect `mouse-get-pilot-<jobid>.log` and `runs/mouse-get/mouse-265-pilot/checkpoints/`. To continue an interrupted pilot from an existing checkpoint, append `--resume "$PWD/runs/mouse-get/mouse-265-pilot/checkpoints/last.ckpt"` to the submission command. The epoch argument sets the total stopping epoch. Resuming a completed two-epoch run with the ten-epoch script adds eight epochs. Pretraining can extend an explicit stopping epoch while retaining the original optimizer state, LR schedule, dataset, split, seed and batch configuration. Keep the pilot and full-length run names distinct.

### Monitor loss

The [monitor](../scripts/pilot_loss.py) reads Lightning's CSV files across restarts and writes `loss-trend.tsv` in the run directory. It reports one-based epochs, with the original zero-based logged step. Use this command to view the latest measurements, including a partial epoch.

```bash
python scripts/pilot_loss.py runs/mouse-get/mouse-265-pilot
```

The training mean and median use logged loss samples every 25 updates. The last-five mean describes recent behavior within that epoch. Validation runs on chr10 twice per epoch, so compare the final validation losses of completed epochs. Evaluate the trend across multiple samples. The monitor writes warnings to the Slurm log on non-finite loss or three consecutive increases and leaves the optimization parameters unchanged. The reserved test chromosome stays out of monitoring.

## Choose a mouse allocation

For full pretraining, select resources after measuring the Insomnia pilot. The [generic four-GPU Slurm template](../scripts/pretrain.sbatch) requests six CPU cores per rank, two persistent workers per rank for each of the training and validation loaders, and 64 GiB of host RAM in total. These are planning choices. GPU memory, throughput and run time remain unmeasured. A one-process CPU inference check peaked near 2 GiB of resident memory. Backpropagation, optimizer state and distributed execution require additional resources.

| GPUs on one host | Windows per GPU | Accumulation | Full batch | Updates per epoch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 32 | 256 | 960 |
| 4 | 16 | 4 | 256 | 959 |
| 8 | 16 | 2 | 256 | 959 |
| 16 | 16 | 1 | 256 | 959 |

The launcher requires devices × per-device batch to divide 256. It adjusts accumulation automatically. For four GPUs, the distributed sampler pads to 61,386 examples per rank. Dropping incomplete microbatches leaves 3,836 batches of 16 per rank and 959 updates per epoch, or **767,200 planned updates** in 800 epochs. A final partial accumulation group also causes an update when present. Matching the effective batch does not make different layouts numerically identical.

The default pretraining schedule uses AdamW, peak LR 0.00015, a 40-epoch warmup and a 1,600-epoch cosine horizon. It stops at epoch 800 to match the released zero-based epoch 799 checkpoint. The tutorial pretraining precision defaults to FP32. Use `--fp16` only as an explicit change. [All training settings](reference-workflow.md#training-arguments-and-their-sources)

## Install and check the inputs

Run from the repository root in a Python environment with CUDA-enabled PyTorch on the GPU host. Install the pinned GET revision. Some of its transitive dependencies follow moving Git branches, so save the resolved environment.

```bash
python -m pip install -e '.[reference]' \
  'get_model @ git+https://github.com/GET-Foundation/get_model.git@fb05735325350d83c104b5020e50b8ae8ebf13cb'
python -m pip check
python -m pip freeze > mouse-get-environment.txt
```

The host’s `data/genome-265-ac05/` contains the unpacked store and a transferable `mm10-265.tar.gz` archive of about 1.6 GiB. For another host, copy the archive and `inputs.sha256` to that same relative directory. Verify and extract it once into an empty destination.

```bash
(cd data/genome-265-ac05 && sha256sum -c inputs.sha256 && tar -xzf mm10-265.tar.gz)
```

The complete store uses about 3.2 GiB. Insomnia uses a smaller pretraining copy containing `contexts.tsv`, `provenance.json` and the complete `shared/` subdirectory. This copy has identical input arrays and requires no duplicate Zarr data. Keep the full store on the preprocessing host for Zarr comparisons, rebuilding the shared files or attaching RNA.

To reproduce the compact pretraining transfer from a verified complete store, run the following in its parent directory. Transfer both files, verify the checksum at the destination with `sha256sum -c shared.sha256`, then extract with `tar --zstd -xf shared.tar.zst` into a fresh directory.

```bash
tar -cf - mm10-reference/shared mm10-reference/provenance.json mm10-reference/contexts.tsv | \
  zstd -T5 -10 -o shared.tar.zst
sha256sum shared.tar.zst > shared.sha256
```

Local SSD storage can reduce random I/O. These commands only inspect the splits and perform a CPU forward pass with the requested per-device batch size.

```bash
export MOUSE_GET_STORE="$PWD/data/genome-265-ac05/mm10-reference"
export MOUSE_GET_OUTPUT="$PWD/runs"
ARGS=(--stage pretrain --store "$MOUSE_GET_STORE" --loader shared
      --devices 4 --batch-size 16 --workers 2 --name mouse-265 --output "$MOUSE_GET_OUTPUT")
python -m mouse_get.reference_run "${ARGS[@]}"
python -m mouse_get.reference_run "${ARGS[@]}" --forward
```

## Launch on a GPU host

For the Insomnia pilot, use [the one-GPU script above](#pilot-on-insomnia). The following commands start full training on a suitable GPU host. Choose a single launch method. For direct execution, reuse the Bash variables above. On one GPU, change `--devices 4 --batch-size 16` in `ARGS` to `--devices 1 --batch-size 8` before the checks.

```bash
python -m mouse_get.reference_run "${ARGS[@]}" --fit
```

For Slurm, activate the installed environment, export the same store and output variables, and submit from the checkout. Set the account, partition and time limit for the allocation. The template uses one task per GPU on one node. Each task needs visibility of all four GPUs so Lightning can use its local rank.

```bash
sbatch --account="$ACCOUNT" --partition="$PARTITION" --time="$LIMIT" scripts/pretrain.sbatch
```

The template defines its own device and batch settings. Checkpoints go under `$MOUSE_GET_OUTPUT/mouse-get/mouse-265/checkpoints`. The trainer keeps the best validation checkpoint and `last.ckpt`. To resume, append `--resume "$MOUSE_GET_OUTPUT/mouse-get/mouse-265/checkpoints/last.ckpt"` to the original launch command with identical settings. Use a separate name for an independent run. The [earlier 40-profile pilot](atac-pilot.md) remains a regression fixture.

## Rebuild from the two mouse atlases

Skip this section when using the existing export. Run the preprocessing commands with the neighboring BPCells environment or a compatible installation as described in the [data guide](data.md). The checked-in BED contains all joint peaks, so these commands do not call peaks again. Run each build into a fresh destination.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=../mouse_aging/script/.venv/bin/python
W="$PWD/data/genome-rebuild"
mkdir -p "$W"
REV=fb05735325350d83c104b5020e50b8ae8ebf13cb
ORDER="$W/human_motif_cluster_id"
curl -fL --retry 3 "https://raw.githubusercontent.com/GET-Foundation/get_model/$REV/tutorials/human_motif_cluster_id" -o "$ORDER"
BASE=https://resources.altius.org/~jvierstra/projects/motif-clustering/releases/v1.0
TRACK="$W/mm10.archetype_motifs.v1.0.bed.gz"
curl -fL --retry 3 "$BASE/mm10.archetype_motifs.v1.0.bed.gz" -o "$TRACK"
curl -fL --retry 3 "$BASE/mm10.archetype_motifs.v1.0.bed.gz.tbi" -o "$TRACK.tbi"
"$PY" -m mouse_get catalog --aging-root ../mouse_aging --development-root ../mouse_development \
  --aging-level collapsed --min-cells 1000 --output "$W/catalog.tsv"
"$PY" -m mouse_get.reference --assembly mm10 --contexts "$W/catalog.tsv" \
  --cluster-order "$ORDER" --track "$TRACK" --score-workers 14 --out "$W/mm10-reference"
"$PY" -m mouse_get.shared --store "$W/mm10-reference"
```

This example reads the original insertion stores. The prepared build reused the same full-atlas insertions via `--atac-audit data/cell-type-accessibility-501bp` on the `mouse_get.reference` command. This option checks the joint peak axis, context and store identity, total counts and the exact accessibility mask against the existing audit before reuse. Worker count controls CPU parallelism during motif export. One worker uses the original interval scorer, which also supports overlapping input BEDs.

The complete mm10 motif track has SHA-256 `2dbd7ce29d9fb4f8a7f19fa53995ec8fbd48e314ab74a2e1b5dc0ecb13128edc`. The [shared loader](../src/mouse_get/shared.py) memory-maps the raw float32 motif matrix once from disk and stores each profile's positive row indices, ATAC scores and scaling factors separately. Each process reads the same files, which the OS can cache. Keeping raw per-profile copies for the 37.5 million accessible pairs would occupy about 39.4 GiB per split before normalization or process replication.

## Verify the finished export

Run these checks in the pinned GET environment. `--track` adds a serial rescore of 128 peaks on each of 20 chromosomes. Add `--pilot data/pilot-1000-macs3-501bp-ac05/mm10-reference` when the independent pilot is present.

```bash
python scripts/check_shared_atlas.py --store "$W/mm10-reference" --track "$TRACK" --output "$W/windows.tsv"
cmp "$W/windows.tsv" docs/genome-windows.tsv
```

The complete cache matched Zarr for every motif row, accessibility vector and per-profile scaling factor. All 2,560 rescored rows and the independently prepared 30,000 pilot rows × 282 motifs and 40 pilot accessibility vectors matched exactly. For the pilot, both binary and quantitative loaders matched the pinned GET reader on all 1,538 windows, including mask draws. The largest profile by observed nuclei in each cohort also matched the pinned reader across all 1,334 training windows when loaded together genome-wide. Simulated four-way PyTorch sampling with two workers checked the first batch of each rank on CPU for both training and validation. This check does not exercise GPU communication or backpropagation.
