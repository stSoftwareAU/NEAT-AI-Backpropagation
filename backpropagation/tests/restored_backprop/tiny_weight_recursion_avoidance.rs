//! Moved from NEAT-AI `test/restored-backprop/TinyWeightRecursionAvoidance.ts`
//! (original: `test/propagate/TinyWeightRecursionAvoidance.ts`). One
//! `propagate` + `propagateUpdate` in the original is one epoch.

use crate::common::{Options, all_finite, bias_of, creature, sample, train};
use serde_json::json;

/// NEAT-AI "restored TinyWeightRecursionAvoidance - avoids recursing activation
/// targets through tiny weights (bounded squash parent)".
#[test]
fn avoids_recursing_activation_targets_through_tiny_weights() {
    // A tiny weight from a LOGISTIC parent asks for a huge parent activation;
    // the clamped target (NEAT-AI #1873) must keep every value finite.
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"uuid": "logistic-hidden", "type": "hidden", "squash": "LOGISTIC", "bias": 0},
            {"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "logistic-hidden", "weight": 1},
            {"fromUUID": "logistic-hidden", "toUUID": "output-0", "weight": 1e-6},
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1},
        ],
    }));
    let trained = train(
        &json,
        &[sample(&[1.0], &[-100.0])],
        Options::epochs(1).learning_rate(1.0).scales(1000.0, 1000.0),
    );
    let bias = bias_of(&trained, "logistic-hidden");
    assert!(
        bias.is_finite(),
        "Hidden bias must remain finite, got {bias}"
    );
    assert!(all_finite(&trained), "every weight and bias must be finite");
}
