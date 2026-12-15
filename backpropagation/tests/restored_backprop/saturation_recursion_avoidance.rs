//! Moved from NEAT-AI `test/restored-backprop/SaturationRecursionAvoidance.ts`
//! (original: `test/propagate/SaturationRecursionAvoidance.ts`). One
//! `propagate` + `propagateUpdate` in the original is one epoch.

use crate::common::{Options, activate, assert_close, bias_of, creature, export, sample, train};
use serde_json::json;

/// NEAT-AI "restored SaturationRecursionAvoidance - does not recurse into
/// saturated bounded parents (ArcTan/TANH)".
#[test]
fn does_not_recurse_into_saturated_bounded_parents() {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"uuid": "sat-arctan", "type": "hidden", "squash": "ArcTan", "bias": 100},
            {"uuid": "sat-tanh", "type": "hidden", "squash": "TANH", "bias": 100},
            {"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "sat-arctan", "weight": 1e-6},
            {"fromUUID": "input-0", "toUUID": "sat-tanh", "weight": 1e-6},
            {"fromUUID": "sat-arctan", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "sat-tanh", "toUUID": "output-0", "weight": 1},
        ],
    }));
    let actual = f64::from(activate(&export(&json), &[0.0])[0]);
    assert!(actual != 0.0, "sanity: output should be non-zero");

    let trained = train(
        &json,
        &[sample(&[0.0], &[-(actual + 10.0)])],
        Options::epochs(1).learning_rate(1.0).scales(1000.0, 1000.0),
    );

    assert_close(
        bias_of(&trained, "sat-arctan"),
        100.0,
        1e-12,
        "sat-arctan bias",
    );
    assert_close(bias_of(&trained, "sat-tanh"), 100.0, 1e-12, "sat-tanh bias");
}
