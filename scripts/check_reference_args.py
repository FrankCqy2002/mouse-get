"""Verify the packaged human run arguments against metadata in the authors' checkpoint ZIPs."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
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
        # Only the argument namespace and plain containers are needed.
        if (module, name) == ("argparse", "Namespace"):
            return argparse.Namespace
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return OmittedValue

    def persistent_load(self, storage):
        return None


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


if __name__ == "__main__":
    main()
