//! Moved from NEAT-AI `test/restored-backprop/NearZeroWeightGradientPropagation.ts`
//! (original: `test/propagate/NearZeroWeightGradientPropagation.ts`). One
//! `applyLearnings` in the original is one epoch.

use crate::common::{Options, Sample, activate, all_finite, bias_of, creature, sample, train};
use serde_json::{Value, json};

fn options(epochs: u64) -> Options {
    Options::epochs(epochs).learning_rate(0.1).scales(1.0, 1.0)
}

/// The absolute error on `record` before and after `epochs` of training.
fn abs_error(json: &Value, record: &Sample, epochs: u64) -> (f64, f64) {
    let error = |out: Vec<f32>| f64::from((out[0] - record.output[0]).abs());
    let initial = error(activate(&crate::common::export(json), &record.input));
    let trained = train(json, std::slice::from_ref(record), options(epochs));
    (initial, error(activate(&trained, &record.input)))
}

/// NEAT-AI "restored NearZeroWeightGradient - clamped gradient propagates
/// through near-zero weight with TANH".
#[test]
fn clamped_gradient_propagates_through_near_zero_weight_with_tanh() {
    let (initial, last) = abs_error(
        &creature(json!({
            "input": 1, "output": 1,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
                {"fromUUID": "h1", "toUUID": "output-0", "weight": 1e-10},
            ],
        })),
        &sample(&[0.5], &[0.5]),
        3,
    );
    assert!(
        last < initial,
        "Error should decrease with clamped gradient propagation: initial={initial}, final={last}"
    );
}

/// NEAT-AI "restored NearZeroWeightGradient - upstream neuron receives gradient
/// through near-zero weight".
#[test]
fn upstream_neuron_receives_gradient_through_near_zero_weight() {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
            {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
            {"fromUUID": "h1", "toUUID": "h2", "weight": 1e-10},
            {"fromUUID": "h2", "toUUID": "output-0", "weight": 0.8},
        ],
    }));
    // The original ran five cycles of fifty propagations and one apply.
    let trained = train(&json, &vec![sample(&[0.7], &[0.4]); 50], options(5));
    let updated = bias_of(&trained, "h1");
    assert!(
        updated.abs() > 1e-10,
        "H1 bias should change from gradient through near-zero weight: updated={updated}"
    );
}

/// NEAT-AI "restored NearZeroWeightGradient - no non-finite values from clamped
/// propagation".
#[test]
fn no_non_finite_values_from_clamped_propagation() {
    let json = creature(json!({
        "input": 2, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
            {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1e-10},
            {"fromUUID": "input-1", "toUUID": "h2", "weight": 0.5},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1e-10},
            {"fromUUID": "h2", "toUUID": "output-0", "weight": 0.5},
        ],
    }));
    let trained = train(&json, &[sample(&[0.5, 0.8], &[0.4])], options(5));
    let out = activate(&trained, &[0.5, 0.8]);
    assert!(
        out[0].is_finite(),
        "Output should be finite, got {}",
        out[0]
    );
    assert!(
        all_finite(&trained),
        "every weight and bias should be finite"
    );
}

/// NEAT-AI "restored NearZeroWeightGradient - multiple near-zero weights do not
/// block all gradient paths".
#[test]
fn multiple_near_zero_weights_do_not_block_all_gradient_paths() {
    let (initial, last) = abs_error(
        &creature(json!({
            "input": 2, "output": 1,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h3", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 1e-10},
                {"fromUUID": "input-1", "toUUID": "h2", "weight": 1e-10},
                {"fromUUID": "h1", "toUUID": "h3", "weight": 1e-10},
                {"fromUUID": "h2", "toUUID": "h3", "weight": 1e-10},
                {"fromUUID": "h3", "toUUID": "output-0", "weight": 0.5},
            ],
        })),
        &sample(&[0.5, 0.8], &[0.3]),
        5,
    );
    assert!(
        last < initial,
        "Error should decrease even with multiple near-zero weight paths: initial={initial}, final={last}"
    );
}
