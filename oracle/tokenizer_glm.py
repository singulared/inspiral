"""Writes the test data of GLM-5.3-Flash's tokenizer: `uv run --locked tokenizer_glm.py` in this directory.

The reference is the library Hugging Face tokenizers with the `tokenizer.json` of the model's repository at the revision
below. Text alone is encoded with the same file without its added tokens.

The script writes into `crates/tokenizer/tests/`:

- `data/glm/vocabulary.tiktoken`: the base tokens of `tokenizer.json`, each in base64 with its id, in the format of
  tiktoken. The file itself has 20 MB, most of it merges that follow from the ids, so it is not in this repository;
- `data/glm/LICENSE`: the model's licence;
- `fixtures/glm.txt`: lines as `tokenizer.py` writes them for Qwen4.

With a path as its argument, the script reads `tokenizer.json` there instead.
"""

import base64
import json
import random
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from tokenizer import TESTS, TEXTS, ids, is_utf8, long_pieces, random_texts

REPOSITORY = "zai-org/GLM-5.3-Flash"
REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"

GLM_TEXTS = [
    "[gMASK]<sop><|system|>\nReasoning Effort: High<|user|>\nhi<|assistant|>\n<think>",
    "<tool_call>read<arg_key>path</arg_key><arg_value>/tmp/a</arg_value></tool_call><|observation|>",
    "<|user|><|user <|user|><| user|>/nothink [MASK][sMASK]",
    "12 123 1234 12345 1234567 ٣٤٥٦ 1a23b456c7890",
]


def byte_of_character() -> dict[str, int]:
    visible = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [byte for byte in range(256) if byte not in visible]
    return {chr(byte): byte for byte in visible} | {chr(256 + n): byte for n, byte in enumerate(others)}


def repeated_pieces(rng: random.Random) -> list[str]:
    """Runs of one or a few characters, where the same join is possible in many places that overlap."""
    units = [*" =-_*/#.~\n\tax0", "ab", "aba", " =", "=-", "\n ", "  \n", "é", "中", "😀"]
    return [unit * count for unit in units for count in [*range(2, 20), 31, 33, 47, 65, 100, rng.randrange(100, 400)]]


def main() -> None:
    local = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    source = local or Path(hf_hub_download(REPOSITORY, "tokenizer.json", revision=REVISION))
    description = json.loads(source.read_text())
    whole = Tokenizer.from_str(json.dumps(description))
    text_only = Tokenizer.from_str(json.dumps(description | {"added_tokens": []}))

    byte = byte_of_character()
    base = sorted((i, bytes(byte[c] for c in token)) for token, i in description["model"]["vocab"].items())
    data = TESTS / "data" / "glm"
    data.mkdir(parents=True, exist_ok=True)
    lines = [f"{base64.b64encode(token).decode()} {i}\n" for i, token in base]
    (data / "vocabulary.tiktoken").write_text("".join(lines))
    if local is None:
        shutil.copyfile(hf_hub_download(REPOSITORY, "LICENSE", revision=REVISION), data / "LICENSE")

    lines = [f"# From {REPOSITORY} at revision {REVISION}, by oracle/tokenizer_glm.py."]
    lines += [f"control\t{added['id']}\t{added['content']}" for added in description["added_tokens"]]
    rng = random.Random(71)
    texts = TEXTS + GLM_TEXTS + long_pieces(random.Random(72)) + repeated_pieces(random.Random(73))
    texts += random_texts(rng, 300)
    for text in texts:
        ordinary = text_only.encode(text, add_special_tokens=False).ids
        with_controls = whole.encode(text, add_special_tokens=False).ids
        lines.append(f"# {text[:60]!r}")
        lines.append(f"text\t{text.encode().hex()}\t{ids(ordinary)}\t{ids(with_controls)}")

    partial = [i for i, token in base if not is_utf8(token)]
    count = len(base) + len(description["added_tokens"])
    for _ in range(200):
        pick = [lambda: rng.choice(partial), lambda: rng.randrange(len(base)), lambda: rng.randrange(len(base), count)]
        values = [rng.choices(pick, [4, 5, 1])[0]() for _ in range(rng.randrange(1, 12))]
        text = whole.decode(values, skip_special_tokens=False)
        lines.append(f"decode\t{ids(values)}\t{text.encode().hex()}")
    (TESTS / "fixtures" / "glm.txt").write_text("\n".join(lines) + "\n")
    print(len(texts), "texts,", len(lines), "lines,", len(partial), "partial tokens")


if __name__ == "__main__":
    main()
