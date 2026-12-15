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

All 265 profiles contribute to every split at seed 0. These are [window counts before batching](genome-windows.tsv). Each example contains 200 accessible peaks on the same chromosome, with 282 motif clusters and one binary ATAC feature. GET constructs each window within a single profile, then shuffles the training windows together. Profiles contribute in proportion to their eligible window counts. The source labels identify the original measurements and support annotation checks. They supply no feature, sampling weight or batch quota. Split construction uses the current GET Zarr sampler’s jittered step of 100 and 5 Mb span check. New runs use [historical GET targets](experiments.md#historical-pretraining-objective) and mask exactly 100 rows. The [comparison with human GET](reference-workflow.md#which-reconstruction-loss-and-sampler-run) covers the remaining sampling differences.

The [joint mm10 BED](../src/mouse_get/resources/mm10-development-aging.bed.gz) contains non-overlapping 501-bp regions. For each profile separately, filter at `log10(1 + 100000 × peak insertions / total insertions in the joint BED) > 0.05` before scaling. Sum overlapping mm10 Vierstra archetype BED scores in the 282-column order fixed by GET. Compute each profile’s column maxima over its passing peaks before chromosome splitting, as in the released loader. RNA pairing is only needed for expression fine-tuning.

## How human GET allocated compute

| Evidence | Pretraining | Expression fine-tuning |
| --- | --- | --- |
| [Training scheme](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec23) | About one week on 16 NVIDIA V100 GPUs | About 8 hours on 8 A100 GPUs, 100 epochs |
| [Training details](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec25) | 16 V100s or 8 A100s, 800 epochs in about one week | [About one day on 8 A100s](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754112/#Sec26), 100 epochs |
| [Released checkpoint arguments](../src/mouse_get/resources/human-get-region-args.json) | 16 processes × 16 windows = 256 | Binary ATAC used 4 × 64. Quantitative ATAC used 16 × 16. Both give 256. |

One week on 16 V100s translates to about 2,688 V100 GPU-hours. The paper gives no separate measured timing for each pretraining platform. The differing fine-tuning durations and process counts refer to different descriptions or artifacts. The checkpoint metadata alone cannot identify the GPU model, VRAM, number of nodes or host RAM.

All three saved argument sets specify CUDA, distributed execution, NCCL, 10 loader workers and pinned memory. The [historical driver](https://github.com/GET-Foundation/get_model/blob/72f0b57006df510990c082e6759ef51e9dd3f36a/pretrain.py#L260-L311) uses distributed sampling and data parallelism. The [verification script](../scripts/check_reference_args.py) checks the archived metadata without loading checkpoint weights. The [current PC tutorial](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/config/machine/pc.yaml) defaults to one device, eight examples and two workers. Its [region loaders](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/run_region.py#L79-L96) use persistent workers and drop incomplete batches. Its [trainer](https://github.com/GET-Foundation/get_model/blob/fb05735325350d83c104b5020e50b8ae8ebf13cb/get_model/utils.py#L41-L128) selects Lightning distributed data parallelism on multiple GPUs.

### Comparing work across species

Both the human pretraining checkpoint and the mouse pilot checkpoint contain 85,484,059 model parameters. A window has 200 regions × 283 input features. Both runs mask 50% of regions on average. Compare training windows processed per second or optimizer updates at the same global batch. Epochs alone represent different amounts of work.

The [checkpoint verifier](../scripts/check_reference_args.py) checks the SHA-256 digest of the human checkpoint metadata and reads the optimizer counters and model tensor shapes. Run it from the project root with the three [released checkpoint directories](../src/mouse_get/resources/human-get-region-args.json) under the specified parent.

```bash
python scripts/check_reference_args.py /mnt/storage/get_demo/checkpoints/regulatory_inference_checkpoint_fetal_adult
```

All 164 Adam states in `pretrain_fetal_adult/checkpoint-799.pth` record 224,000 updates. Epoch 799 is zero-based. That gives an average of 280 updates per completed epoch. The [historical driver](https://github.com/GET-Foundation/get_model/blob/72f0b57006df510990c082e6759ef51e9dd3f36a/pretrain.py#L260-L311) distributes full batches over 16 processes. Assuming 256 windows per update, the checkpoint represents 57,344,000 training windows, counting repeated passes.

For the human throughput estimate, assume the paper's approximate week on 16 V100s corresponds to that checkpoint. Dividing 57,344,000 by 604,800 seconds gives about 95 windows/s across the cluster, or 5.9 per V100. The paper does not link the timing to that exact checkpoint. The checkpoint names several additional cohorts and has no elapsed-time log. Its optimizer counters cannot measure skipped batches or restarts. The estimate is suitable for planning, with substantial uncertainty.

## Pilot on Insomnia

Use [the distributed pilot guide](experiments.md#four-gpu-pilot-on-insomnia) for three epochs of multi-GPU pretraining and frozen-checkpoint scoring. The timing and losses below describe the earlier ten-epoch single-GPU pilot. Both completed pilots used loader-scaled targets. New launches use [standardized targets](experiments.md#historical-pretraining-objective) and distinct output paths.

Use [insomnia_pilot.sbatch](../scripts/insomnia_pilot.sbatch) for the ten-epoch pilot from random weights. It uses the full integrated 265-profile store with 245,543 training windows. The pilot requests one GPU, six CPU cores and 32 GiB of host RAM for up to 12 hours. It uses the `pmg` account, group partition `pmg1` and requests `h168` QoS. The scheduler may assign `h012` for a 12-hour request. The live partition advertised A6000 and R6000 GPUs when checked. The [Insomnia GPU examples](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145126/Insomnia%2B-%2BJob%2BExamples) describe `--gres=gpu:1`.

The pilot uses eight windows per microbatch and 32 accumulation steps per full update, giving 960 updates per epoch including a partial final group. All 9,600 planned updates fall within the 40-epoch warmup. Use the pilot to measure GPU memory, throughput, loss stability and checkpoint writing. It is too short to assess convergence.

### Measured single-GPU throughput

The ten-epoch pilot completed on 14 December 2026. The two Slurm allocations lasted 4,409 and 18,576 seconds, both on a single RTX A6000. The total was **6 h 23 min 05 s** for 9,600 updates in the final training history. The first allocation is useful for timing uninterrupted training. The combined run includes a partial replay in epoch 2, so its effective rate counts those windows only once.

The initial two epochs on Insomnia took **4,409 seconds** of Slurm allocation time on one RTX A6000. This includes startup, four chr10 validations and checkpoint writes. It excludes queue time and the subsequent restart. Of 245,543 training windows per epoch, the loader processed 245,536 in 30,692 batches of eight. After 959 full optimizer updates, four remaining microbatches supplied a final update of 32 windows. The throughput denominator includes validation time and the numerator counts training windows only.

| Pretraining metric | Human GET, inferred | Mouse, first two epochs | Mouse, ten epochs including recovery |
| --- | ---: | ---: | ---: |
| Hardware | 16 V100s | 1 RTX A6000 | 1 RTX A6000 |
| Ranks × windows per rank × accumulation | 16 × 16 × 1 | 1 × 8 × 32 | 1 × 8 × 32 |
| Training windows per epoch | ~71,680 | 245,536 | 245,536 |
| Updates per epoch | ~280 | 960 | 960 |
| Minutes per epoch | ~12.6 | 36.7 | 38.3 |
| Updates per second | ~0.370 | 0.435 | 0.418 |
| Training windows per second, all GPUs | ~94.8 | 111.4 | 106.8 |
| GPU-hours per million training windows | ~46.9 | 2.49 | 2.60 |

Across both jobs the pilot averaged **1.13× the estimated aggregate human throughput** (2,455,360 training windows divided by 22,985 seconds). Dividing by allocated GPUs yields a nominal 18× difference per GPU. That ratio combines different systems, historical timing and a checkpoint-based estimate. It cannot establish a hardware speedup or relative utilization. The [target normalization and mask sampling](reference-workflow.md#which-reconstruction-loss-and-sampler-run), software, distributed overhead and evaluation schedules also differ. The human release contains no comparable utilization trace.

During a 15-second training sample, `nvidia-smi` on the assigned GPU reported 96–99% GPU utilization (mean 97.7%), 3,028 of 49,140 MiB device memory in use and mean power of 299 W. Slurm reported 11.9 and 16.6 GiB peak host RSS for the two training steps. The GPU sample measures time running kernels during that interval. It cannot establish peak memory or the fraction of theoretical FLOPs achieved.

At these two measured rates, 224,000 updates take about **6 days** on one A6000. The 800-epoch mouse schedule calls for **768,000 updates**, about **490–511 GPU-hours or 20–21 days** on one A6000, excluding queue time. Finishing 800 mouse epochs in a week would require about 325 training windows/s. Four comparable devices would need about 73% parallel efficiency relative to the uninterrupted measurement. Benchmark distributed throughput before relying on that projection.

### Ten-epoch loss and checkpoint results

[Loss figure (PDF)](insomnia-pilot.pdf) · [Per-epoch measurements (TSV)](insomnia-pilot.tsv)

The first logged training loss was 1.324 at update 25. Across epochs 2–10 the mean of the logged samples in each epoch stayed between 0.002411 and 0.002450. The lowest chr10 masked MSE was **0.002472** at the midpoint of epoch 10. The final validation loss was **0.002647**, 3.8% higher than at the end of epoch 1. The midpoint check was better than the endpoint in each of epochs 2–10.

As a simple baseline, predict the training mean of each of the 283 input features at every masked peak. Average the scaled inputs over all 245,543 training windows and all 200 positions per window, counting repeated appearances. The binary accessibility channel always equals one. Score those constant predictions over all positions in the 14,888 retained chr10 windows to estimate expected loss under uniform random masking. This gives MSE **0.002514**. The best check beat this baseline by 1.66%, while the last check was 5.28% worse. Random masks vary between validation passes. The ten epochs fall within warmup, and the pilot provides limited evidence of learning beyond the means. Check this pattern with fixed validation masks and inspect the final partial update before scaling up. Chr11 remained reserved.

Both original jobs used the combined checkpoint callback described below. The best and last files both contain global step **9,119**. The last logged step is 9,599 (zero-based) and represents the 9,600th update. The weights after that update were not saved. The first epoch 2 endpoint (0.002706) appears separately in the figure. The table follows the resumed path (0.002666).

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

Inspect `mouse-get-pilot-<jobid>.log` and `runs/mouse-get/mouse-265-standardized-pilot/checkpoints/`. To continue an interrupted standardized pilot from a matching checkpoint, append `--resume "$PWD/runs/mouse-get/mouse-265-standardized-pilot/checkpoints/last.ckpt"` to the submission command. The epoch argument sets the total stopping epoch. Resuming a completed two-epoch checkpoint with the ten-epoch script adds eight epochs. Pretraining can extend an explicit stopping epoch while retaining the original optimizer state, LR schedule, dataset, split, seed and batch configuration. Keep the pilot and full-length run names distinct.

The launcher saves `best.ckpt` on validation improvement and independently writes `last.ckpt` at each epoch boundary. Check older files before resuming. With the original combined callback in Lightning 2.6.1, both files could still point to the best validation within an unfinished epoch. In the initial pilot the first job finished 1,920 updates, but the saved state was at update 1,439. The continuation repeated roughly half an epoch. The shuffled loader cannot restore the exact mid-epoch data order. The monitor keeps the resumed measurements and removes superseded later steps from its summary. Original CSV files remain available by run version.

### Monitor loss

The [monitor](../scripts/pilot_loss.py) reads Lightning's CSV files across restarts and writes `loss-trend.tsv` in the run directory. It reports one-based epochs, with the original zero-based logged step. Use this command to view the latest measurements, including a partial epoch.

```bash
python scripts/pilot_loss.py runs/mouse-get/mouse-265-standardized-pilot
```

The training mean and median use logged loss samples every 25 updates. The last-five mean describes recent behavior within that epoch. Validation runs on chr10 twice per epoch, so compare the final validation losses of completed epochs. Evaluate the trend across multiple samples. The monitor writes warnings to the Slurm log on non-finite loss or three consecutive increases and leaves the optimization parameters unchanged. The reserved test chromosome stays out of monitoring.

## Choose a mouse allocation

The [generic four-GPU Slurm template](../scripts/pretrain.sbatch) requests six CPU cores per rank, two persistent workers per rank for each of the training and validation loaders, and 64 GiB of host RAM in total. These are planning choices. The [four-GPU pilot](ddp-pilot.md) measured throughput and peak memory on RTX PRO 6000 Blackwell GPUs. Recheck memory use when resuming or changing hardware.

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
ARGS=(experiment=pretrain machine=distributed data.loader=shared)
python -m mouse_get.experiment "${ARGS[@]}"
python -m mouse_get.experiment "${ARGS[@]}" action=forward
```

## Launch on a GPU host

For the Insomnia pilot, use [the one-GPU script above](#pilot-on-insomnia). The following commands start full training on a suitable GPU host. Choose a single launch method. For direct execution, reuse the Bash variables above. On one GPU, select `machine=single` in `ARGS` before the checks.

```bash
python -m mouse_get.experiment "${ARGS[@]}" action=fit
```

For Slurm, activate the installed environment, export the same store and output variables, and submit from the checkout. Set the account, partition and time limit for the allocation. The template uses one Slurm task on one node. Torchrun creates one rank per GPU with the allocation’s original device mask.

```bash
sbatch --account="$ACCOUNT" --partition="$PARTITION" --time="$LIMIT" scripts/pretrain.sbatch
```

The template reads the distributed machine preset and matches the device count to the GPUs allocated on the node. Checkpoints go under `$MOUSE_GET_OUTPUT/mouse-get/mouse-265/checkpoints`. The trainer keeps the best validation checkpoint and `last.ckpt`. To resume, append `"resume=$MOUSE_GET_OUTPUT/mouse-get/mouse-265/checkpoints/last.ckpt"` to the original launch command with identical settings. Use a separate name for an independent run. The [earlier 40-profile pilot](atac-pilot.md) remains a regression fixture.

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
