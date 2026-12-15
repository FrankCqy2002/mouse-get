# Working on mouse GET

Use the [installation guide](docs/genome-pretraining.md#install-and-check-the-inputs) and [Hydra experiment guide](docs/experiments.md). Keep large arrays, raw sequencing data, checkpoints, host-specific paths and job logs outside Git.

## Where changes belong

| Concern | Location |
| --- | --- |
| Published labels, peak coordinates, features and RNA export | `aging_labels.py`, `reference.py`, `reference_rna.py` and preprocessing scripts in `scripts/` |
| Machine and experiment choices | `src/mouse_get/conf/` and `configuration.py` |
| Historical target normalization and exact-count masks | `historical.py` and `masking.py` |
| Atlas validation, chromosome splits and memory-mapped input arrays | `reference_data.py` and `shared.py` |
| Optimizer, Lightning hooks and checkpoint recovery | `reference_run.py` |
| Distributed consistency checks and aggregate scores | `distributed.py` |
| Frozen reconstruction controls and distance probe | `diagnose.py` and `position_probe.py` |
| Per-feature or promoter-level held-out evaluation | `reference_eval.py` |
| Scheduler requests and environment setup | `scripts/*.sbatch` |

Module paths above are relative to `src/mouse_get/`. Preserve the pinned GET revision, release metadata and compatibility commands unless the change explicitly updates them. Document changes to data eligibility, masking, split membership or schedules with their comparison implications.

## Validation

Run the CPU tests from the project root. Without the optional fixtures, tests requiring the prepared GET stores are skipped. Gloo tests need local process communication.

```bash
python -m unittest discover -s tests -v
for script in scripts/*.sbatch; do bash -n "$script" || exit 1; done
git diff --check
```

On the preprocessing host, enable the upstream and shared-loader integration tests.

```bash
export MOUSE_GET_REFERENCE_PILOT="$PWD/data/reference-audit"
export MOUSE_GET_SHARED_PILOT="$PWD/data/genome-265-ac05/parallel-pilot"
python -m unittest discover -s tests -v
python -m mouse_get.experiment experiment=pilot machine=distributed action=forward
```

The first fixture contains both `mm10-reference` and `mm10-expression`. The second contains `regions.zarr` and `shared/` with identical inputs. Use a separate Slurm job and output directory for GPU validation. Record the commit, resolved configuration, successful update count, all-rank checksum agreement, checkpoint used and held-out results in the run report.
