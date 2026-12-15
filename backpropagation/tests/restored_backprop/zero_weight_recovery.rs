//! Moved from NEAT-AI `test/restored-backprop/ZeroWeightRecovery.ts`
//! (original: `test/propagate/ZeroWeightRecovery.ts`). One `applyLearnings` in
//! the original is one epoch. As in NEAT-AI, the original's TypeScript-only
//! options (`generations`, `plankConstant`, `batchSize`,
//! `trainingMutationRate`) are not part of the request and are left out.

use crate::common::{
    Options, Sample, activate, all_finite, creature, export, mse, sample, train, weight_of,
};
use serde_json::json;

fn one_sample() -> Sample {
    sample(&[1.0], &[0.8])
}

/// NEAT-AI "restored ZeroWeightRecovery - near-zero weight develops non-zero
/// weight".
#[test]
fn near_zero_weight_develops_non_zero_weight() {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1e-10},
        ],
    }));
    assert!(weight_of(&export(&json), "h1", "output-0").abs() < 1e-7);
    let trained = train(
        &json,
        &[one_sample()],
        Options::epochs(1).learning_rate(0.1).scales(1.0, 1.0),
    );
    let updated = weight_of(&trained, "h1", "output-0");
    assert!(
        updated.abs() > 1e-5,
        "Near-zero weight should recover through backprop, got {updated}"
    );
}

/// NEAT-AI "restored ZeroWeightRecovery - error propagates through zero-weight
/// connection".
#[test]
fn error_propagates_through_zero_weight_connection() {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1e-10},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1.0},
        ],
    }));
    let initial = mse(&export(&json), &[one_sample()]);
    let trained = train(
        &json,
        &[one_sample()],
        Options::epochs(5).learning_rate(0.1).scales(1.0, 1.0),
    );
    let updated = weight_of(&trained, "input-0", "h1");
    assert!(
        updated.abs() > 1e-5,
        "Near-zero input→hidden weight should recover, got {updated}"
    );
    let last = mse(&trained, &[one_sample()]);
    assert!(
        last < initial,
        "Error should decrease: initial={initial}, final={last}"
    );
}

/// NEAT-AI "restored ZeroWeightRecovery - no NaN or Infinity from near-zero
/// weights".
#[test]
fn no_nan_or_infinity_from_near_zero_weights() {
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
    let trained = train(
        &json,
        &[sample(&[0.5, 0.8], &[0.4])],
        Options::epochs(1).learning_rate(0.05).scales(1.0, 1.0),
    );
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
