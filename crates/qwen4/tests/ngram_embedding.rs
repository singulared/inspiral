//! The n-gram embedding against the outputs of Hugging Face transformers (fixtures from
//! `oracle/ngram_embedding.py`).

mod common;

use common::{f32s, i64s, max_abs, read};
use inspiral_qwen4::ngram_embedding::{
    NgramEmbedding, NgramEmbeddingConfig, NgramHash, NgramHashWeights, NgramLayerWeights,
};
use ndarray::{Array1, Array2, Array3, Axis};
use safetensors::SafeTensors;

/// Checks one fixture. `padding` is the end-of-sequence token of the fixture's model.
fn check(fixture: &str, padding: i64, config: NgramEmbeddingConfig) {
    let bytes = read(fixture);
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let hash = NgramHashWeights {
        multipliers: i64s(&file, "ple_embedding.layer_multipliers"),
        sizes: i64s(&file, "ple_embedding.ngram_heads_vocab_sizes"),
        offsets: i64s(&file, "ple_embedding.ngram_heads_offsets"),
        table: f32s(&file, "ple_embedding.ngram_embedding.weight"),
    };
    let conv: Array3<f32> = f32s(&file, "conv1d.weight");
    assert_eq!(conv.dim().1, 1, "{fixture}: conv1d.weight");
    let weights = NgramLayerWeights {
        key: f32s(&file, "key_proj.weight"),
        value: f32s(&file, "value_proj.weight"),
        key_norm: f32s(&file, "norm_key.weight"),
        query_norm: f32s(&file, "norm_query.weight"),
        conv_norm: f32s(&file, "norm_conv.weight"),
        conv: conv.index_axis_move(Axis(1), 0),
    };
    let tokens: Array1<i64> = i64s(&file, "tokens");
    let tokens = tokens.to_vec();
    let stream: Array2<f32> = f32s(&file, "stream");
    let expected: Array2<f32> = f32s(&file, "output");

    let layer = NgramEmbedding::new(NgramHash::new(hash, padding).unwrap(), weights, config).unwrap();

    // The hash is in integers and the embedding is a copy of rows, so both are equal bit for bit.
    let rows: Array2<i64> = i64s(&file, "rows");
    assert_eq!(
        layer.hash().rows(&tokens).mapv(|row| row as i64),
        rows,
        "{fixture}: the rows of the table"
    );
    let embedding: Array2<f32> = f32s(&file, "embedding");
    let Ok(found) = layer.hash().embed(&tokens);
    assert_eq!(found, embedding, "{fixture}: the embedding");

    let Ok(output) = layer.forward(stream.view(), &tokens);
    let error = max_abs(&(&output - &expected));
    let scale = max_abs(&expected);
    assert!(
        error <= 1e-5 * scale,
        "{fixture}: the output differs by {error} at scale {scale}"
    );

    // In a fixture from a whole model, the stream after the layer is the sum of the stream and the output:
    // exactly with the output of transformers, and closely with the output of the reference.
    if file.tensor("next").is_ok() {
        let next: Array2<f32> = f32s(&file, "next");
        assert_eq!(&stream + &expected, next, "{fixture}: the stream after the layer");
        let error = max_abs(&(&stream + &output - &next));
        assert!(
            error <= 1e-5 * max_abs(&next),
            "{fixture}: the stream after the layer differs by {error}"
        );
    }
}

#[test]
fn matches_transformers_in_a_whole_model_with_the_published_vocabulary() {
    let config = NgramEmbeddingConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    check("ngram_embedding_a.safetensors", 248_044, config);
}

#[test]
fn matches_transformers_with_4_grams_and_hashes_that_leave_64_bits() {
    let config = NgramEmbeddingConfig {
        branches: 2,
        norm_eps: 1e-6,
    };
    check("ngram_embedding_b.safetensors", 9, config);
}

#[test]
fn matches_transformers_on_small_values_with_a_large_epsilon() {
    let config = NgramEmbeddingConfig {
        branches: 4,
        norm_eps: 1e-3,
    };
    check("ngram_embedding_c.safetensors", 1, config);
}

#[test]
fn matches_transformers_on_one_token() {
    let config = NgramEmbeddingConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    check("ngram_embedding_d.safetensors", 1, config);
}

#[test]
fn matches_transformers_with_2_grams_one_head_a_kernel_of_1_and_ends_of_sequences() {
    let config = NgramEmbeddingConfig {
        branches: 3,
        norm_eps: 1e-6,
    };
    check("ngram_embedding_e.safetensors", 1, config);
}
