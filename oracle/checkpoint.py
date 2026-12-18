"""Writes the test data of the published checkpoint: `uv run --locked checkpoint.py` in this directory.

The script reads, from the repository of Qwen4-35B-A3B at the revision below, the configuration, the licence and
the headers of the files of the checkpoint. It reads each header with range requests, about 200 kilobytes in all,
and no weights. It writes into `crates/qwen4/tests/data/qwen4/`:

- `config.json` and `LICENSE`: the configuration and the licence, from that revision;
- `tensors.txt`: one line for each tensor of the checkpoint, sorted by name, after comment lines that start with
  `#`: `NAME DTYPE SHAPE`, separated by tabs, with the sizes of the shape separated by commas.
"""

import shutil
from pathlib import Path

from huggingface_hub import get_safetensors_metadata, hf_hub_download

REPOSITORY = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DATA = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "data" / "qwen4"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "LICENSE"):
        shutil.copyfile(hf_hub_download(REPOSITORY, name, revision=REVISION), DATA / name)

    metadata = get_safetensors_metadata(REPOSITORY, revision=REVISION)
    tensors = {}
    for file in metadata.files_metadata.values():
        tensors.update(file.tensors)
    assert set(tensors) == set(metadata.weight_map), "the headers and the index name the same tensors"

    files = len(metadata.files_metadata)
    source = f"From {REPOSITORY} at revision {REVISION}, by oracle/checkpoint.py"
    lines = [f"# {source}: the headers of its {files} files."]
    for name in sorted(tensors):
        tensor = tensors[name]
        lines.append(f"{name}\t{tensor.dtype}\t{','.join(map(str, tensor.shape))}")
    (DATA / "tensors.txt").write_text("\n".join(lines) + "\n")
    print(len(tensors), "tensors in", files, "files")


if __name__ == "__main__":
    main()
