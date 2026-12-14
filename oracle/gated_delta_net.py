"""Writes the fixtures of Gated DeltaNet: `uv run --locked gated_delta_net.py` in this directory.

Each fixture holds the layer's parameters under their names in the model, an input `x` and the layer's output `y`,
both of shape [tokens, hidden]. The test gives the values of the configuration that are not in the shapes.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"

CASES = {
    # The published model's output gate, and two value heads for each key head.
    "gated_delta_net_a": dict(seed=11, tokens=12, scale=1.0, sizes=dict(output_gate_type="sigmoid")),
    # The default output gate, head sizes that differ between keys and values, one value head for each key head.
    "gated_delta_net_b": dict(
        seed=12,
        tokens=20,
        scale=1.0,
        sizes=dict(
            linear_num_key_heads=3,
            linear_num_value_heads=3,
            linear_key_head_dim=4,
            linear_value_head_dim=6,
        ),
    ),
    # Small inputs and a large epsilon, so the places of both epsilons change the output.
    "gated_delta_net_c": dict(
        seed=13, tokens=9, scale=1e-2, sizes=dict(output_gate_type="sigmoid", rms_norm_eps=1e-3)
    ),
    # A longer kernel of the convolution, and four value heads for the one key head.
    "gated_delta_net_d": dict(
        seed=14,
        tokens=9,
        scale=1.0,
        sizes=dict(
            hidden_size=48,
            linear_conv_kernel_dim=6,
            linear_num_key_heads=1,
            linear_num_value_heads=4,
            output_gate_type="sigmoid",
        ),
    ),
    # One token, so most taps of the convolution are before the sequence.
    "gated_delta_net_e": dict(seed=15, tokens=1, scale=1.0, sizes=dict(output_gate_type="sigmoid")),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        layer = tiny_model(case["seed"], **case["sizes"]).model.layers[0].linear_attn
        x = torch.randn(1, case["tokens"], layer.in_proj_qkv.weight.shape[1]) * case["scale"]
        with torch.no_grad():
            y = layer(x)
        tensors = {key: value.detach().contiguous() for key, value in layer.state_dict().items()}
        tensors.update({"x": x[0].contiguous(), "y": y[0].contiguous()})
        save_file(tensors, OUT / f"{name}.safetensors")
        print(name, {key: tuple(value.shape) for key, value in tensors.items()}, f"max |y| {y.abs().max():.4f}")


if __name__ == "__main__":
    main()
