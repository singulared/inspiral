"""Writes the fixtures of the sparse attention: `uv run --locked sparse_attention.py` in this directory.

Each fixture comes from a full pass of a small model. It holds the parameters of the fourth layer's attention under
their names in the model, the attention's input `x` and output `y`, both of shape [tokens, hidden], and the
indexer's choice `indices` of shape [tokens, budget + block - 1]: for each token, the tokens that it attends to,
where -1 fills the unused places. The test gives the values of the configuration that are not in the shapes.

The fixture `rope` holds the cosines and sines of the model's rotation at some `positions`, up to the largest
position of the published model, with that model's sizes: 32 pairs and a base of 10,000,000.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"


def rope(factor: float, theta: float) -> dict:
    return dict(rope_parameters=dict(rope_type="default", rope_theta=theta, partial_rotary_factor=factor))


CASES = {
    # Every dimension of a head rotates. Two blocks of four tokens are chosen.
    "sparse_attention_a": dict(seed=21, tokens=40, sizes=dict()),
    # A part of each head rotates, with another base. Other numbers of heads, a block of three tokens.
    "sparse_attention_b": dict(
        seed=62,
        tokens=64,
        sizes=dict(
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=4,
            indexer_n_heads=3,
            indexer_head_dim=16,
            indexer_budget=12,
            indexer_compress_ratio=3,
            **rope(0.5, 100.0),
        ),
    ),
    # A large epsilon, so its place in the normalisations changes the output.
    "sparse_attention_c": dict(seed=23, tokens=24, sizes=dict(rms_norm_eps=0.1, **rope(0.5, 10000.0))),
    # A budget above the number of tokens, and one key head for each query head.
    "sparse_attention_d": dict(seed=24, tokens=10, sizes=dict(num_key_value_heads=4, indexer_budget=16)),
}


def run(model, ids):
    """One pass of the model. Returns the input, the output and the indexer's choice of the fourth layer."""
    attention = model.model.layers[3].self_attn
    indexer = attention.indexer
    seen, inner = {}, {}

    def chose(module, args, kwargs, out):
        seen.update(indices=out[0])
        inner.update(kwargs)

    hooks = [
        attention.register_forward_hook(lambda module, args, out: seen.update(x=args[0][0], y=out[0][0])),
        indexer.register_forward_hook(chose, with_kwargs=True),
        indexer.q_layernorm.register_forward_hook(lambda module, args, out: inner.update(queries=out[0])),
        indexer.k_layernorm.register_forward_hook(lambda module, args, out: inner.update(keys=out[0])),
    ]
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    for hook in hooks:
        hook.remove()
    return seen, margin(indexer, inner)


def margin(indexer, inner) -> float:
    """The smallest difference between two scores that are neighbours in the order of a token's chosen blocks.

    The tests compare the order of the chosen blocks, and the order of equal scores is not fixed. So this function
    computes the scores as the reference does, from the indexer's own normalised queries and keys, and the script
    refuses a fixture where two neighbours are near a tie. Blocks with a score of 0 are the usual tie.
    """
    cos, sin = (part[0].double() for part in inner["position_embeddings"])
    block, chosen = indexer.compress_ratio, indexer.token_budget // indexer.compress_ratio

    def rotated(vectors, cos, sin):
        pairs = cos.shape[-1] // 2
        a, b, rest = vectors[..., :pairs], vectors[..., pairs : 2 * pairs], vectors[..., 2 * pairs :]
        turned = torch.cat([-b, a], dim=-1) * sin
        return torch.cat([torch.cat([a, b], dim=-1) * cos + turned, rest], dim=-1)

    queries = rotated(inner["queries"].double(), cos[:, None], sin[:, None])
    starts = torch.arange(inner["keys"].shape[0]) * block
    keys = rotated(inner["keys"].double(), cos[starts], sin[starts])
    scores = torch.einsum("thd,bd->thb", queries, keys).clamp(min=0).sum(dim=1)
    smallest = float("inf")
    for token in range(queries.shape[0]):
        candidates = (token + 1) // block
        ordered = scores[token, :candidates].sort(descending=True).values[: chosen + 1]
        if len(ordered) > 1:
            smallest = min(smallest, (ordered[:-1] - ordered[1:]).min().item())
    return smallest


def rope_fixture() -> None:
    sizes = dict(head_dim=256, num_attention_heads=1, num_key_value_heads=1, indexer_head_dim=64, **rope(0.25, 1e7))
    rotation = tiny_model(20, **sizes).model.rotary_emb
    positions = torch.tensor([[0, 1, 2, 255, 4097, 65535, 999983, 1048575]])
    with torch.no_grad():
        cos, sin = rotation(torch.zeros(1, positions.shape[1], 32), positions)
    tensors = {"positions": positions[0].contiguous(), "cos": cos[0].contiguous(), "sin": sin[0].contiguous()}
    save_file(tensors, OUT / "rope.safetensors")
    print("rope", {key: tuple(value.shape) for key, value in tensors.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rope_fixture()
    for name, case in CASES.items():
        model = tiny_model(case["seed"], **case["sizes"])
        ids = torch.randint(2, model.config.vocab_size, (1, case["tokens"]))
        seen, smallest = run(model, ids)
        assert smallest > 1e-3, f"{name}: the indexer's choice is too close to a tie ({smallest})"
        attention = model.model.layers[3].self_attn
        tensors = {key: value.detach().contiguous() for key, value in attention.state_dict().items()}
        tensors.update({key: value.contiguous() for key, value in seen.items()})
        save_file(tensors, OUT / f"{name}.safetensors")
        shapes = {key: tuple(value.shape) for key, value in tensors.items()}
        print(name, shapes, f"max |y| {seen['y'].abs().max():.4f}", f"margin {smallest:.4f}")


if __name__ == "__main__":
    main()
