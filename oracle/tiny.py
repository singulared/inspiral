"""A small random Qwen4 text model from Hugging Face transformers.

The sizes are small, so a fixture of one component is below 200 kilobytes. Each fixture script gives its own sizes
and seed. torch runs on one thread, because the last bits of its results change with the number of threads.
"""

import torch
from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig


def tiny_config(**sizes) -> dict:
    """The configuration of a small text model with the given sizes."""
    config = dict(
        hidden_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        vocab_size=64,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_lowrank=8,
        indexer_head_dim=8,
        indexer_budget=8,
        ple_embed_dim=32,
        ngram_vocab_size_base=1000,
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=8,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=1,
        dtype="float32",
    )
    config.update(sizes)
    return config


def randomize(model: torch.nn.Module) -> None:
    """Draws the parameters of `model` from a normal distribution with deviation 0.5."""
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                parameter.copy_(torch.randn_like(parameter) * 0.5)


def tiny_model(seed: int, **sizes) -> Qwen4MoeForCausalLM:
    """Builds a model with the given sizes. Parameters come from a normal distribution with deviation 0.5."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**tiny_config(**sizes))).eval()
    randomize(model)
    return model
