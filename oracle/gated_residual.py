"""Writes the fixtures of the gated residual: `uv run --locked gated_residual.py` in this directory.

Each fixture comes from one forward pass of a small model and holds, with shapes for one sequence:

- `embedding` [tokens, hidden] and `start` [tokens, branches * hidden]: the token embeddings and the stream that
  the first layer receives;
- `residual.*`: the parameters of one gated residual of one layer, under their names in the model;
- `stream`: the stream that this gated residual receives; `input`: what it gives to its block; `inject`
  [tokens, branches]: its scales for the block's output; `output`: the block's output; `next`: the stream after it;
- `mixer.*`, `mixer_stream` and `mixer_output`: the same for the mixer after the last layer, which has no block.

The test gives the values of the configuration that are not in the shapes.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"

CASES = {
    # The published model's four branches, before a Gated DeltaNet. After the first layer the branches differ.
    "gated_residual_a": dict(seed=31, tokens=7, layer=1, block="attn", sizes=dict()),
    # Two branches, a rank that divides no size, another hidden size, before the MoE of a later layer.
    "gated_residual_b": dict(
        seed=32, tokens=9, layer=2, block="mlp", sizes=dict(hc_count=2, hc_lowrank=5, hidden_size=48)
    ),
    # Small embeddings and a large epsilon, so the place of the epsilon changes the output. This is the first
    # gated residual of the model, where every branch still holds the embedding.
    "gated_residual_c": dict(
        seed=33, tokens=6, layer=0, block="attn", embedding_scale=0.05, sizes=dict(hc_count=3, rms_norm_eps=1e-3)
    ),
    # One token, before the sparse attention.
    "gated_residual_d": dict(seed=34, tokens=1, layer=3, block="attn", sizes=dict()),
}


def residual_stream(model, ids: torch.Tensor, residual) -> torch.Tensor:
    """The second output of the gated residual, which is the stream that it passes on."""
    seen = []
    handle = residual.register_forward_hook(lambda module, args, output: seen.append(output[1][0].clone()))
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    handle.remove()
    return seen[0]


def run(case: dict) -> dict[str, torch.Tensor]:
    model = tiny_model(case["seed"], **case["sizes"])
    inner = model.model
    with torch.no_grad():
        inner.embed_tokens.weight.mul_(case.get("embedding_scale", 1.0))
    layer = inner.layers[case["layer"]]
    if case["block"] == "mlp":
        residual, block = layer.mlp_hyper_connection, layer.mlp
    else:
        residual = layer.attn_hyper_connection
        block = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
    # The stream after the gated residual of the attention is the input of the gated residual of the MoE. The
    # stream after that of the MoE is the layer's output.
    after = layer.mlp_hyper_connection if case["block"] == "attn" else layer

    seen = {}

    def keep(name, value):
        seen[name] = (value[0] if isinstance(value, tuple) else value)[0].clone()

    def on_residual(module, args, output):
        # The module gives the block's input, the stream as it received it, and the scales.
        keep("stream", args[0])
        keep("input", output[0])
        keep("inject", output[2])

    def on_after(module, args, output):
        if after is layer:
            keep("next", output)
        else:
            keep("next", args[0])

    def on_mixer(module, args, output):
        keep("mixer_stream", args[0])
        keep("mixer_output", output)

    inner.embed_tokens.register_forward_hook(lambda module, args, output: keep("embedding", output))
    inner.layers[0].register_forward_hook(lambda module, args, output: keep("start", args[0]))
    residual.register_forward_hook(on_residual)
    block.register_forward_hook(lambda module, args, output: keep("output", output))
    after.register_forward_hook(on_after)
    inner.hyper_connection_mixer.register_forward_hook(on_mixer)

    ids = torch.randint(2, model.config.vocab_size, (1, case["tokens"]))
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)

    expected = {"embedding", "start", "stream", "input", "inject", "output", "next", "mixer_stream", "mixer_output"}
    assert set(seen) == expected, sorted(expected - set(seen))
    assert torch.equal(seen["stream"], residual_stream(model, ids, residual)), "the module changed its stream"
    tensors = dict(seen)
    for prefix, module in (("residual", residual), ("mixer", inner.hyper_connection_mixer)):
        for key, value in module.state_dict().items():
            tensors[f"{prefix}.{key}"] = value.detach().contiguous()
    return tensors


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        tensors = run(case)
        save_file(tensors, OUT / f"{name}.safetensors")
        print(name, {key: tuple(value.shape) for key, value in sorted(tensors.items())})
        print("  max |stream|", f"{tensors['stream'].abs().max():.4f}", "inject", tensors["inject"][0].tolist())


if __name__ == "__main__":
    main()
