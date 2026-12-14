"""Writes the fixture of the whole model: `uv run --locked model.py` in this directory.

The fixture holds every parameter of one small model under its name in the model, and for each of its sequences
(`long` and `short`), with shapes for one sequence:

- `NAME.tokens` [tokens]: the token ids;
- `NAME.streams` [layers + 1, tokens, branches * hidden]: the stream before the first layer and after each layer;
- `NAME.mixed` [tokens, hidden]: what the mixer after the last layer gives to the output head;
- `NAME.logits` [tokens, vocabulary]: the output of the model.

The test gives the values of the configuration that are not in the shapes.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from tiny import tiny_model

OUT = Path(__file__).resolve().parent.parent / "crates" / "qwen4" / "tests" / "fixtures"

# Five layers: both kinds of attention twice in the order Gated DeltaNet, Gated DeltaNet, sparse attention, Gated
# DeltaNet, sparse attention. The second and the fourth layer have an n-gram embedding. The other sizes are small,
# so the file stays small.
SIZES = dict(
    hidden_size=16,
    num_hidden_layers=5,
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    ple_layer_ids=[2, 4],
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=8,
    shared_expert_intermediate_size=8,
    hc_lowrank=4,
    ple_embed_dim=16,
    heads_per_ngram=2,
    ngram_vocab_size_base=40,
    output_gate_type="sigmoid",
)

SEQUENCES = {
    # More tokens than the budget of the indexer, so the sparse attention drops blocks. The token 1 at place 20 is
    # the end-of-sequence token.
    "long": 40,
    "short": 3,
}


def run(model, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    seen = []
    handle = model.model.hyper_connection_mixer.register_forward_hook(
        lambda module, args, output: seen.append((args[0], output))
    )
    with torch.no_grad():
        output = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    handle.remove()
    assert len(seen) == 1, "the mixer ran once"
    last, mixed = seen[0]
    # The hidden states of transformers are the stream before each layer, then the output of the mixer. The stream
    # after the last layer is the input of the mixer.
    assert len(output.hidden_states) == model.config.num_hidden_layers + 1
    assert torch.equal(output.hidden_states[-1], mixed)
    return {
        "tokens": ids[0].clone(),
        "streams": torch.stack([stream[0] for stream in (*output.hidden_states[:-1], last)]),
        "mixed": mixed[0].clone(),
        "logits": output.logits[0].clone(),
    }


def main() -> None:
    model = tiny_model(51, **SIZES)
    tensors = {key: value.detach().contiguous() for key, value in model.state_dict().items()}
    for name, tokens in SEQUENCES.items():
        ids = torch.randint(2, model.config.vocab_size, (1, tokens))
        if tokens > 20:
            ids[0, 20] = model.config.eos_token_id
        for key, value in run(model, ids).items():
            tensors[f"{name}.{key}"] = value
            print(name, key, tuple(value.shape), f"max |value| {value.abs().max():.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(tensors, OUT / "model.safetensors")
    print("model", len(tensors), "tensors")


if __name__ == "__main__":
    main()
