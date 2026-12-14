"""Writes the fixtures of the n-gram embedding: `uv run --locked ngram_embedding.py` in this directory.

Each fixture holds, with shapes for one sequence:

- the parameters and the integer tables of the layer, under their names in the model (`ple_embedding.*` for the
  hash and its table, the others for the rest of the layer);
- `tokens` [tokens]: the token ids; `rows` [tokens, heads]: the rows of the table that the hash chose;
  `embedding` [tokens, embed]: what the table gave;
- `stream` [tokens, branches * hidden]: the stream that the layer receives; `output`: what the layer gives;
- in a case that runs the whole model, `next`: the stream that the gated residual of the attention receives.

The test gives the values of the configuration that are not in the shapes.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"

CASES = {
    # A whole model with the vocabulary size and the end-of-sequence token of the published model. The sequence
    # is long enough for every tap of the convolution.
    "ngram_embedding_a": dict(
        seed=41,
        tokens=12,
        whole_model=True,
        sizes=dict(vocab_size=250000, eos_token_id=248044, bos_token_id=248044),
    ),
    # 4-grams, a kernel of 3, two branches, and an embedding size that differs from the hidden size. Some token
    # ids are far above the vocabulary, so the products of the hash leave 64 bits and some hashes are negative.
    # The token 9 in the middle is the end-of-sequence token, which hides the tokens before it from later n-grams.
    "ngram_embedding_b": dict(
        seed=42,
        tokens=[5, 1 << 20, 123456789, 63, (1 << 40) + 17, 9, 100, 64, 7, 1 << 33, 3],
        sizes=dict(
            ngram_size=4,
            heads_per_ngram=4,
            ple_embed_dim=24,
            ple_conv_kernel_size=3,
            hidden_size=48,
            hc_count=2,
            eos_token_id=9,
        ),
    ),
    # A small stream, small keys and values and a large epsilon, so the place of the epsilon in each of the three
    # normalisations changes the output. The nine tokens do not reach the fourth tap of the convolution.
    "ngram_embedding_c": dict(seed=43, tokens=9, scale=0.03, sizes=dict(rms_norm_eps=1e-3)),
    # One token, so every earlier token of its n-grams is the padding.
    "ngram_embedding_d": dict(seed=44, tokens=1, sizes=dict()),
    # The smallest sizes: 2-grams, one head, a kernel of 1, and parts of the table so small that the hash takes
    # the first and the last row of a part. The end-of-sequence token 1 is the first token, the last token and
    # two tokens in a row.
    "ngram_embedding_e": dict(
        seed=45,
        tokens=[1, 5, 1, 1, 7, 1, 2, 3, 4, 5, 6, 8, 9, 1],
        edges=True,
        sizes=dict(ngram_size=2, heads_per_ngram=1, ple_conv_kernel_size=1, ngram_vocab_size_base=3, hc_count=3),
    ),
}


def run(case: dict) -> dict[str, torch.Tensor]:
    model = tiny_model(case["seed"], ple_layer_ids=[2], **case["sizes"])
    # The configuration counts the layers from 1: the n-gram embedding of `ple_layer_ids=[2]` is in `layers[1]`.
    layer = model.model.layers[1]
    ple = layer.ple
    scale = case.get("scale", 1.0)
    with torch.no_grad():
        ple.key_proj.weight.mul_(scale)
        ple.value_proj.weight.mul_(scale)

    if isinstance(case["tokens"], int):
        ids = torch.randint(2, model.config.vocab_size, (1, case["tokens"]))
    else:
        ids = torch.tensor([case["tokens"]])
    branches, hidden = model.config.hc_count, model.config.hidden_size

    seen = {}

    def keep(name, value):
        seen[name] = value[0].clone()

    def on_ple(module, args, output):
        keep("stream", args[0])
        keep("output", output)

    ple.ple_embedding.ngram_embedding.register_forward_hook(lambda module, args, output: keep("rows", args[0]))
    ple.ple_embedding.register_forward_hook(lambda module, args, output: keep("embedding", output))
    ple.register_forward_hook(on_ple)
    expected = {"rows", "embedding", "stream", "output"}
    with torch.no_grad():
        if case.get("whole_model"):
            layer.attn_hyper_connection.register_forward_hook(lambda module, args, output: keep("next", args[0]))
            model(input_ids=ids, use_cache=False)
            expected.add("next")
        else:
            # The layer alone, with the arguments that the model gives it for a sequence with no cache.
            stream = torch.randn(1, ids.shape[1], branches * hidden) * scale
            ple(stream, ids, None, conv_mask=None, output_router_logits=False)
    assert set(seen) == expected, sorted(expected - set(seen))

    if case.get("edges"):
        first = ple.ple_embedding.ngram_heads_offsets
        last = first + ple.ple_embedding.ngram_heads_vocab_sizes - 1
        assert (seen["rows"] == first).any() and (seen["rows"] == last).any(), "no row at the edge of a part"

    tensors = dict(seen)
    tensors["tokens"] = ids[0].clone()
    for key, value in ple.state_dict().items():
        tensors[key] = value.detach().contiguous()
    return tensors


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        tensors = run(case)
        save_file(tensors, OUT / f"{name}.safetensors")
        print(name, {key: tuple(value.shape) for key, value in sorted(tensors.items())})
        print(
            "  multipliers",
            tensors["ple_embedding.layer_multipliers"].tolist(),
            "max |stream|",
            f"{tensors['stream'].abs().max():.4f}",
            "max |output|",
            f"{tensors['output'].abs().max():.4f}",
        )


if __name__ == "__main__":
    main()
