"""Verify the packaged human run arguments against metadata in the authors' checkpoint ZIPs."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import pickle
from zipfile import ZipFile


class OmittedValue:
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


class MetadataReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Retain tensor dimensions for parameter counts, without allocating weights.
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, *args: tuple(size)
        if (module, name) == ("argparse", "Namespace"):
            return argparse.Namespace
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return OmittedValue

    def persistent_load(self, storage):
        return None


def pretrain_workload(saved):
    states = saved["optimizer"]["state"]
    steps = {state["step"] for state in states.values()}
    if len(steps) != 1 or len(states) != len(saved["model"]):
        raise ValueError("Expected one consistent Adam step count for all pretraining tensors")
    step, = steps
    epochs = saved["epoch"] + 1
    batch = saved["args"].world_size * saved["args"].batch_size
    parameters = sum(prod(shape) for shape in saved["model"].values())
    print(f"pretrain: {parameters:,} parameters, {len(states)} Adam states at step {step:,}, "
          f"{epochs} completed epochs, global batch {batch}")
    print(f"pretrain: {step / epochs:,.2f} mean updates/epoch, "
          f"{step * batch / epochs:,.2f} nominal windows/epoch, "
          f"{step * batch:,} nominal training windows in total")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory regulatory_inference_checkpoint_fetal_adult")
    records = Path(__file__).resolve().parents[1] / "src/mouse_get/resources/human-get-region-args.json"
    args = parser.parse_args()
    for stage, record in json.loads(records.read_text()).items():
        path = args.root.joinpath(*record["checkpoint"].split("/")[-2:])
        with ZipFile(path) as checkpoint:
            name, = (name for name in checkpoint.namelist() if name.endswith("/data.pkl"))
            metadata = checkpoint.read(name)
        if sha256(metadata).hexdigest() != record["metadata_sha256"]:
            raise ValueError(f"Metadata differs from the pinned release in {path}")
        saved = MetadataReader(BytesIO(metadata)).load()
        actual = {name: vars(saved["args"])[name] for name in record["args"]}
        if actual != record["args"] or saved["epoch"] != record["saved_epoch"]:
            raise ValueError(f"Archived arguments differ from the extract for {stage}")
        print(f"{stage}: verified {len(actual)} arguments and checkpoint epoch {saved['epoch']}")
        if stage == "pretrain":
            pretrain_workload(saved)


if __name__ == "__main__":
    main()
