"""Writes the fixtures of the MoE block: `uv run --locked moe.py` in this directory.

Each fixture holds the block's parameters under their names in the model, an input `x` of shape [tokens, hidden],
the router's choice (`router.indices`, `router.weights`) and the block's output `y`.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"

CASES = {
    "moe_a": dict(seed=1, tokens=10, sizes=dict()),
    "moe_b": dict(
        seed=2,
        tokens=33,
        sizes=dict(num_experts=16, num_experts_per_tok=4, moe_intermediate_size=12, shared_expert_intermediate_size=20),
    ),
    "moe_c": dict(seed=3, tokens=12, sizes=dict(num_experts_per_tok=1)),
    "moe_d": dict(seed=4, tokens=7, sizes=dict(hidden_size=64, num_experts=4, num_experts_per_tok=4)),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        block = tiny_model(case["seed"], **case["sizes"]).model.layers[0].mlp
        x = torch.randn(1, case["tokens"], block.gate.weight.shape[1])
        with torch.no_grad():
            y = block(x)
            logits, weights, indices = block.gate(x)
        # The tests compare the order of the chosen experts, so no two neighbours in that order may be near a tie.
        k = indices.shape[-1]
        ordered = logits.sort(dim=-1, descending=True).values[:, : k + 1]
        margin = (ordered[:, :-1] - ordered[:, 1:]).min().item()
        assert margin > 1e-3, f"{name}: the router's choice is too close to a tie ({margin})"
        tensors = {key: value.detach().contiguous() for key, value in block.state_dict().items()}
        tensors.update({"x": x[0].contiguous(), "y": y[0].contiguous(), "router.weights": weights, "router.indices": indices})
        save_file(tensors, OUT / f"{name}.safetensors")
        print(name, {key: tuple(value.shape) for key, value in tensors.items()}, f"margin {margin:.4f}")


if __name__ == "__main__":
    main()
