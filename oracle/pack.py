"""Writes a small EXL3 pack in the layout of the published ones, and its logits: `uv run --locked pack.py` in this
directory. The decoders are those of `exl3.py`, which downloads them.

The pack, in `crates/qwen4/tests/fixtures/pack/`, is a text model of three layers whose quantized tensors are random
bits with random scales. Its files are laid out as those of `turboderp/Qwen4-35B-A3B-exl3`:

- `config.json`, with a `quantization_config` whose `quant_method` is `exl3`;
- the tensors in two shards, and `model.safetensors.index.json`, which names the shard of each tensor;
- `ngram_embedding.safetensors`, with the n-gram table and the tensors of its hash, which the index does not name;
- the matrices of each expert apart, and in place of each quantized `NAME.weight` the tensors `NAME.trellis`,
  `NAME.suh`, `NAME.svh` and `NAME.mul1`. The rates of the format follow one another, so each is used;
- the matrices that the published packs do not quantize, the norms and the convolutions as F16 or BF16. `o_proj` is
  F16 too, unlike in the published packs, so that one matrix that can be quantized is not.

The decoders give the dense weights of the pack, which the script loads into the model of transformers. In
`crates/qwen4/tests/fixtures/pack.safetensors`, it writes the logits of that model, for the sequences `long` and
`short`:

- `NAME.tokens` [tokens]: the token ids;
- `NAME.logits` [tokens, vocabulary]: the output of the model.
"""

import json
from itertools import cycle
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from exl3 import RATES, bits, decoders, dense, rings, scales
from sharded import VISION
from tiny import randomize, tiny_config

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"
OUT = FIXTURES / "pack"

# The inputs and the outputs of each quantized matrix are multiples of 128. The rows of the n-gram table have 16 values.
TEXT = tiny_config(
    hidden_size=128,
    vocab_size=256,
    num_hidden_layers=3,
    layer_types=["linear_attention", "linear_attention", "full_attention"],
    ple_layer_ids=[2],
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=64,
    linear_value_head_dim=32,
    hc_lowrank=4,
    indexer_head_dim=128,
    ple_embed_dim=64,
    heads_per_ngram=2,
    ngram_vocab_size_base=40,
    split_ngram_parts=3,
    output_gate_type="sigmoid",
)

ROOT = "model.language_model."
TABLE = f"{ROOT}layers.1.ple.ple_embedding."
EMBEDDING_RATE, TABLE_RATE = 6, 8

# The ends of the names of the linear layers that the published packs quantize, but for those of the experts.
QUANTIZED = (
    "in_proj_qkv.weight",
    "in_proj_z.weight",
    "linear_attn.out_proj.weight",
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "index_qk_proj.weight",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
    "lm_head.weight",
)
# The ends of the names of the tensors that the published packs have as BF16.
BF16 = (
    "A_log",
    "dt_bias",
    "linear_attn.conv1d.weight",
    "linear_attn.norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "layernorm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)

SEQUENCES = {"long": 40, "short": 3}


class Pack:
    """The tensors of the pack, and the values that the model of transformers must have."""

    def __init__(self, shapes: dict[str, torch.Size]):
        frac_reconstruct, self.codec = decoders()
        self.reconstruct = frac_reconstruct.reconstruct
        self.shapes = shapes
        self.rates = cycle(RATES)
        self.files = {}
        self.table = {}
        self.values = {}

    def linear(self, name: str, outputs: int, inputs: int) -> torch.Tensor:
        """Adds a quantized matrix, and returns its weight."""
        rate = next(self.rates)
        trellis, suh, svh = bits(inputs // 16, outputs // 16, int(16 * rate)), scales(inputs), scales(outputs)
        stem = name.removesuffix(".weight")
        self.files.update({f"{stem}.trellis": trellis, f"{stem}.suh": suh, f"{stem}.svh": svh})
        self.files[f"{stem}.mul1"] = torch.tensor(1, dtype=torch.int32)
        return dense(self.reconstruct, trellis, rate, suh, svh)

    def experts(self, prefix: str) -> None:
        experts, intermediate, hidden = self.shapes[f"{prefix}gate_up_proj"]
        intermediate //= 2
        gate_up, down = [], []
        for expert in range(experts):
            gate = self.linear(f"{prefix}{expert}.gate_proj.weight", intermediate, hidden)
            up = self.linear(f"{prefix}{expert}.up_proj.weight", intermediate, hidden)
            gate_up.append(torch.cat((gate, up)))
            down.append(self.linear(f"{prefix}{expert}.down_proj.weight", hidden, intermediate))
        self.values[f"{prefix}gate_up_proj"] = torch.stack(gate_up)
        self.values[f"{prefix}down_proj"] = torch.stack(down)

    def embedding(self, name: str) -> None:
        rows, width = self.shapes[name]
        assert width <= 256, "one ring for each row"
        trellis = rings(rows, 256, EMBEDDING_RATE)
        signs = (torch.randint(0, 2, (1, 256)) * 2 - 1).half()
        values = self.codec.dequant_rows(trellis, EMBEDDING_RATE, self.codec.mul1_codebook("cpu"), signs=signs[0])
        self.files[name.replace("weight", "trellis")] = trellis
        self.files[name.replace("weight", "signs")] = signs
        self.values[name] = values[:, :width].float()

    def ngram(self, state: dict[str, torch.Tensor]) -> None:
        """Adds the n-gram table and its hash, whose integers are those of the model."""
        rows, width = self.shapes[f"{TABLE}ngram_embedding.weight"]
        offsets = state[f"{TABLE}ngram_heads_offsets"]
        trellis = rings(rows, width, TABLE_RATE)
        bias = scales(len(offsets), width)
        heads = torch.searchsorted(offsets, torch.arange(rows), right=True) - 1
        codebook = self.codec.mul1_codebook("cpu")
        values = self.codec.dequant_rows(trellis, TABLE_RATE, codebook, bias[heads].float())
        self.values[f"{TABLE}ngram_embedding.weight"] = values.float()
        prefix = f"{TABLE}ngram_embedding."
        for number, part in enumerate(torch.chunk(trellis, TEXT["split_ngram_parts"])):
            self.table[f"{prefix}shard_{number}.trellis"] = part.contiguous()
        self.table[f"{prefix}head_bias"] = bias
        for name, published in (
            ("layer_multipliers", "layer_multipliers"),
            ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
            ("head_offsets", "ngram_heads_offsets"),
        ):
            value = state[f"{TABLE}{published}"]
            self.table[f"{prefix}{name}"] = value.clone()
            self.values[f"{TABLE}{published}"] = value

    def plain(self, name: str, value: torch.Tensor) -> None:
        value = value.to(torch.bfloat16 if name.endswith(BF16) else torch.float16)
        self.files[name] = value.contiguous()
        self.values[name] = value.float()


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(53)
    vision = dict(VISION, out_hidden_size=TEXT["hidden_size"])
    config = Qwen4MoeConfig(text_config=TEXT, vision_config=vision, tie_word_embeddings=False)
    model = Qwen4MoeForConditionalGeneration(config).eval()
    randomize(model)
    state = model.state_dict()

    pack = Pack({name: value.shape for name, value in state.items()})
    for name, value in state.items():
        if name.startswith(TABLE):
            continue
        if name == f"{ROOT}embed_tokens.weight":
            pack.embedding(name)
        elif name.endswith("experts.gate_up_proj"):
            pack.experts(name.removesuffix("gate_up_proj"))
        elif name.endswith("experts.down_proj"):
            # With `gate_up_proj`.
            continue
        elif name.endswith(QUANTIZED) and not name.startswith("model.visual."):
            pack.values[name] = pack.linear(name, *value.shape)
        else:
            pack.plain(name, value)
    pack.ngram(state)
    model.load_state_dict(pack.values, strict=True)
    # The reference skips the tensors of the MTP layer.
    pack.files["mtp.pre_fc_norm_hidden.weight"] = torch.randn(64).half()

    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob("*.safetensors"):
        stale.unlink()
    files = [f"model-{number + 1:05}-of-00002.safetensors" for number in range(2)]
    names = sorted(pack.files)
    weight_map = {name: files[2 * place // len(names)] for place, name in enumerate(names)}
    for file in files:
        save_file({name: pack.files[name] for name, of in weight_map.items() if of == file}, OUT / file)
    save_file(pack.table, OUT / "ngram_embedding.safetensors")
    total = sum(value.numel() * value.element_size() for value in pack.files.values())
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (OUT / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    config.save_pretrained(OUT)
    published = json.loads((OUT / "config.json").read_text())
    published["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1"}
    (OUT / "config.json").write_text(json.dumps(published, indent=2) + "\n")

    expected = {}
    for name, tokens in SEQUENCES.items():
        ids = torch.randint(2, TEXT["vocab_size"], (1, tokens))
        if tokens > 20:
            ids[0, 20] = TEXT["eos_token_id"]
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0]
        expected[f"{name}.tokens"] = ids[0].clone()
        expected[f"{name}.logits"] = logits.clone()
        print(name, tuple(logits.shape), f"max |logit| {logits.abs().max():.4f}")
    save_file(expected, FIXTURES / "pack.safetensors")


if __name__ == "__main__":
    main()
