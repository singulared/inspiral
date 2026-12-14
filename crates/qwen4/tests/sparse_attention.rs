//! The sparse attention and its indexer against the outputs of Hugging Face transformers (fixtures from
//! `oracle/sparse_attention.py`).

mod common;

use common::{f32s, max_abs, read};
use inspiral_qwen4::rope::Rope;
use inspiral_qwen4::sparse_attention::{
    Indexer, IndexerConfig, IndexerWeights, Selection, SparseAttention, SparseAttentionWeights,
};
use ndarray::Array2;
use safetensors::{Dtype, SafeTensors};

/// The indexer's choice in the fixture: one row for each token, where -1 fills the unused places.
fn selection(file: &SafeTensors<'_>) -> Selection {
    let tensor = file.tensor("indices").unwrap();
    assert_eq!(tensor.dtype(), Dtype::I32);
    let values: Vec<i32> = tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| i32::from_le_bytes(bytes))
        .collect();
    let tokens = values
        .chunks(tensor.shape()[1])
        .map(|row| {
            row.iter()
                .filter(|&&token| token >= 0)
                .map(|&token| token as usize)
                .collect()
        })
        .collect();
    Selection { tokens }
}

struct Case {
    fixture: &'static str,
    block: usize,
    budget: usize,
    norm_eps: f32,
    rope: Rope,
}

fn check(case: Case) {
    let fixture = case.fixture;
    let bytes = read(fixture);
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let indexer_weights = IndexerWeights {
        qk: f32s(&file, "indexer.index_qk_proj.weight"),
        q_norm: f32s(&file, "indexer.q_layernorm.weight"),
        k_norm: f32s(&file, "indexer.k_layernorm.weight"),
    };
    let weights = SparseAttentionWeights {
        q: f32s(&file, "q_proj.weight"),
        k: f32s(&file, "k_proj.weight"),
        v: f32s(&file, "v_proj.weight"),
        o: f32s(&file, "o_proj.weight"),
        q_norm: f32s(&file, "q_norm.weight"),
        k_norm: f32s(&file, "k_norm.weight"),
    };
    let x: Array2<f32> = f32s(&file, "x");
    let expected: Array2<f32> = f32s(&file, "y");
    let expected_selection = selection(&file);

    let config = IndexerConfig {
        block: case.block,
        budget: case.budget,
        norm_eps: case.norm_eps,
    };
    let indexer = Indexer::new(indexer_weights, config, case.rope.clone()).unwrap();
    let chosen = indexer.select(x.view());
    for (token, (chosen, expected)) in chosen.tokens.iter().zip(&expected_selection.tokens).enumerate() {
        assert_eq!(chosen, expected, "{fixture}: the choice of token {token}");
    }
    assert_eq!(chosen.tokens.len(), expected_selection.tokens.len(), "{fixture}");

    let attention = SparseAttention::new(weights, case.norm_eps, case.rope).unwrap();
    let error = max_abs(&(attention.forward(x.view(), &chosen) - &expected));
    let scale = max_abs(&expected);
    assert!(
        error <= 1e-5 * scale,
        "{fixture}: the output differs by {error} at scale {scale}"
    );
}

#[test]
fn matches_transformers_when_every_value_of_a_head_rotates() {
    check(Case {
        fixture: "sparse_attention_a.safetensors",
        block: 4,
        budget: 8,
        norm_eps: 1e-6,
        rope: Rope::new(4, 10000.0),
    });
}

#[test]
fn matches_transformers_with_a_partial_rotation_and_blocks_of_3() {
    check(Case {
        fixture: "sparse_attention_b.safetensors",
        block: 3,
        budget: 12,
        norm_eps: 1e-6,
        rope: Rope::new(1, 100.0),
    });
}

#[test]
fn matches_transformers_with_a_large_epsilon() {
    check(Case {
        fixture: "sparse_attention_c.safetensors",
        block: 4,
        budget: 8,
        norm_eps: 0.1,
        rope: Rope::new(2, 10000.0),
    });
}

#[test]
fn matches_transformers_with_a_budget_above_the_tokens() {
    check(Case {
        fixture: "sparse_attention_d.safetensors",
        block: 4,
        budget: 16,
        norm_eps: 1e-6,
        rope: Rope::new(4, 10000.0),
    });
}
