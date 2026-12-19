"""Writes the test data of the published checkpoint: `uv run --locked checkpoint.py` in this directory.

The script reads, from the repository of Qwen4-35B-A3B at the revision below, the configuration, the licence and
the headers of the files of the checkpoint. It reads each header with range requests, about 200 kilobytes in all,
and no weights. It writes into `crates/qwen4/tests/data/qwen4/`:

- `config.json` and `LICENSE`: the configuration and the licence, from that revision;
- `tensors.txt`: one line for each tensor of the checkpoint, sorted by name, after comment lines that start with
  `#`: `NAME DTYPE SHAPE`, separated by tabs, with the sizes of the shape separated by commas.

It also reads the headers of one published pack in the EXL3 format, about 17 megabytes, and writes
`crates/qwen4/tests/data/pack/tensors.txt` in the same form, with two differences. It leaves out the tensors of the
vision tower and of the MTP layer. A line whose name has `experts.*.` stands for that tensor of each of the 256 experts
of the layer, which all have the same type and shape.
"""

import re
import shutil
from pathlib import Path

from huggingface_hub import get_safetensors_metadata, hf_hub_download, parse_safetensors_file_metadata

REPOSITORY = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DATA = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "data" / "qwen4"

PACK = "turboderp/Qwen4-35B-A3B-exl3"
# The branch `4.17bpw_h5_ng8`.
PACK_REVISION = "daa9b5fc34816312ed38e4e3602c59fc47a597d7"
# The index does not name the last file.
PACK_FILES = [f"model-{number:05}-of-00003.safetensors" for number in (1, 2, 3)]
PACK_FILES += ["mtp4.safetensors", "ngram_embedding.safetensors"]
EXPERTS = 256


def line(name: str, dtype: str, shape: tuple[int, ...]) -> str:
    return f"{name}\t{dtype}\t{','.join(map(str, shape))}"


def pack() -> None:
    lines, experts = set(), {}
    for file in PACK_FILES:
        for name, tensor in parse_safetensors_file_metadata(PACK, file, revision=PACK_REVISION).tensors.items():
            if name.startswith(("model.visual.", "mtp.")):
                continue
            name, count = re.subn(r"\.experts\.\d+\.", ".experts.*.", name)
            entry = line(name, tensor.dtype, tuple(tensor.shape))
            if count:
                experts[entry] = experts.get(entry, 0) + 1
            else:
                assert entry not in lines
                lines.add(entry)
    assert set(experts.values()) == {EXPERTS}, "the experts of a layer have the same types and shapes"
    source = f"From {PACK} at revision {PACK_REVISION}, by oracle/checkpoint.py"
    out = DATA.parent / "pack" / "tensors.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([f"# {source}.", *sorted(lines | set(experts))]) + "\n")
    print(len(lines) + EXPERTS * len(experts), "tensors of the text model in the pack")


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
        lines.append(line(name, tensor.dtype, tuple(tensor.shape)))
    (DATA / "tensors.txt").write_text("\n".join(lines) + "\n")
    print(len(tensors), "tensors in", files, "files")
    pack()


if __name__ == "__main__":
    main()
