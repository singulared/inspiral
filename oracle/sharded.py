"""Writes a small checkpoint in the layout of the published model, and its logits: `uv run --locked sharded.py` in
this directory.

The checkpoint, in `crates/qwen4/tests/fixtures/sharded/`, is a whole model as the published one is: a text model
with the sizes of `model.py`, a vision tower of one block, and a few tensors under `mtp.` that transformers does not
read. Its files are laid out as the published ones:

- `config.json`, with the text model's configuration in `text_config`;
- the tensors in three shards, and `model.safetensors.index.json`, which names the shard of each tensor;
- the experts of a layer in two tensors, and each n-gram table in `split_ngram_parts` parts, which divide its rows
  as `save_pretrained` would. Layer 1's table has 184 rows, in parts of 62, 62 and 60 rows in two shards; layer
  3's has 264 rows, the 258 rows of its heads made a multiple of 8, in parts of 88;
- most floating-point tensors as BF16 and a few as F32; the integers of the n-gram hash as I64.

Every value is a value of bf16, so the model that transformers reads as f32 has exactly the values of the files.
The script reads the checkpoint back with `from_pretrained`, and checks that it read every tensor and that each has
its value. In `crates/qwen4/tests/fixtures/sharded.safetensors`, it writes the logits of the model that transformers
read, for each sequence of `model.py` (`long` and `short`):

- `NAME.tokens` [tokens]: the token ids;
- `NAME.logits` [tokens, vocabulary]: the output of the model.
"""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from model import SEQUENCES, SIZES
from tiny import randomize, tiny_config

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"
OUT = FIXTURES / "sharded"

# 3 parts divide the 264 rows of layer 3's table, and not the 184 rows of layer 1's.
TEXT = dict(SIZES, split_ngram_parts=3)
VISION = dict(
    depth=1,
    hidden_size=16,
    intermediate_size=16,
    num_heads=2,
    out_hidden_size=SIZES["hidden_size"],
    num_position_embeddings=16,
)

# Tensors under `mtp.`, named as in the published checkpoint, with small shapes.
MTP = {
    "mtp.fc_hidden.weight": (16, 64),
    "mtp.pre_fc_norm_hidden.weight": (64,),
    "mtp.layers.0.mlp.experts.gate_up_proj": (4, 16, 16),
}

# The ends of the names of the tensors that are written as F32.
F32 = ("A_log", "dt_bias", "hyper_connection_mixer.hc_norm.weight")

SHARDS = 3
TABLE = "ple.ple_embedding.ngram_embedding."


def shard(name: str) -> int:
    """The shard of a tensor: the first has the embedding and layers 0 and 1 but the last parts of the n-gram table
    of layer 1, the second has those parts and layers 2 and 3, and the third has the rest."""
    if name == "model.language_model.embed_tokens.weight":
        return 0
    layer = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
    if layer is None:
        return 2
    index = int(layer[1])
    if index == 1 and TABLE in name and not name.endswith("shard_0.weight"):
        return 1
    return min(index // 2, 2)


def published(model: Qwen4MoeForConditionalGeneration) -> dict[str, torch.Tensor]:
    """The tensors of `model` with the names and types of the published checkpoint, and the tensors under `mtp.`."""
    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith(f"{TABLE}weight"):
            parts = torch.chunk(value, TEXT["split_ngram_parts"], dim=0)
            for number, part in enumerate(parts):
                tensors[name.replace(f"{TABLE}weight", f"{TABLE}shard_{number}.weight")] = part
        else:
            tensors[name] = value
    for name, shape in MTP.items():
        tensors[name] = torch.randn(shape).bfloat16()
    return {
        name: (value if not value.is_floating_point() or name.endswith(F32) else value.bfloat16()).contiguous()
        for name, value in tensors.items()
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(52)
    config = Qwen4MoeConfig(text_config=tiny_config(**TEXT), vision_config=VISION, tie_word_embeddings=False)
    model = Qwen4MoeForConditionalGeneration(config).eval()
    randomize(model)
    with torch.no_grad():
        for value in model.state_dict().values():
            if value.is_floating_point():
                value.copy_(value.bfloat16().float())

    tensors = published(model)
    files = [f"model-{number + 1:05}-of-{SHARDS:05}.safetensors" for number in range(SHARDS)]
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob("*.safetensors"):
        stale.unlink()
    weight_map = {name: files[shard(name)] for name in sorted(tensors)}
    for number, file in enumerate(files):
        names = [name for name, of in weight_map.items() if of == file]
        save_file({name: tensors[name] for name in names}, OUT / file, metadata={"format": "pt"})
        print(file, len(names), "tensors")
    total = sum(value.numel() * value.element_size() for value in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (OUT / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    config.save_pretrained(OUT)

    loaded, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        OUT, dtype=torch.float32, output_loading_info=True
    )
    loaded.eval()
    assert not any(info.values()), f"transformers did not read the checkpoint as written: {info}"
    read = loaded.state_dict()
    assert read.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(read[name], value), f"{name} has another value after the read"

    expected = {}
    for name, tokens in SEQUENCES.items():
        ids = torch.randint(2, loaded.config.text_config.vocab_size, (1, tokens))
        if tokens > 20:
            ids[0, 20] = loaded.config.text_config.eos_token_id
        with torch.no_grad():
            logits = loaded(input_ids=ids, use_cache=False).logits[0]
        expected[f"{name}.tokens"] = ids[0].clone()
        expected[f"{name}.logits"] = logits.clone()
        print(name, tuple(logits.shape), f"max |logit| {logits.abs().max():.4f}")
    save_file(expected, FIXTURES / "sharded.safetensors")


if __name__ == "__main__":
    main()
