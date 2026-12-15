//! Moved from NEAT-AI `test/restored-backprop/LeakyReLUSafeZoneElastic.ts`
//! (original: `test/propagate/LeakyReLUSafeZoneElastic.ts`). One `propagate` +
//! `propagateUpdate` in the original is one epoch.
//!
//! As in NEAT-AI: the original asserted the direct weight's exact new value
//! (−9) under `generations: 0`. The trainer always uses generations 1, which
//! averages each proposal with the current value, so the error is shared
//! between the direct weight and the output bias. The test asserts where the
//! error went: the blocked LeakyReLU path keeps its weight, the direct weight
//! moves towards −9, and the output reaches the target.

use crate::common::{Options, activate, assert_close, creature, export, sample, train, weight_of};
use serde_json::json;

/// NEAT-AI "restored LeakyReLUSafeZoneElastic - safe zone diverts elastic error
/// away from far-negative raw inputs".
#[test]
fn safe_zone_diverts_elastic_error_away_from_far_negative_raw_inputs() {
    // input-0 --(100)--> hidden-0 (LeakyReLU) --(0.1)--> output-0 (IDENTITY)
    // input-1 ---------------------(1.0)-----------------^
    let json = creature(json!({
        "input": 2, "output": 1,
        "neurons": [
            {"uuid": "hidden-0", "type": "hidden", "squash": "LeakyReLU", "bias": 0},
            {"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "hidden-0", "weight": 100},
            {"fromUUID": "hidden-0", "toUUID": "output-0", "weight": 0.1},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1.0},
        ],
    }));
    let input = [-1.0_f32, 1.0];
    assert_close(
        f64::from(activate(&export(&json), &input)[0]),
        0.9,
        1e-7,
        "initial output",
    );

    let trained = train(
        &json,
        &[sample(&[-1.0, 1.0], &[-9.1])],
        Options::epochs(1).learning_rate(1.0).scales(100.0, 100.0),
    );

    assert_close(
        weight_of(&trained, "hidden-0", "output-0"),
        0.1,
        1e-9,
        "blocked path weight",
    );
    let direct = weight_of(&trained, "input-1", "output-0");
    assert!(
        direct < 1.0,
        "the direct weight should move towards −9, got {direct}"
    );
    assert_close(
        f64::from(activate(&trained, &input)[0]),
        -9.1,
        1e-5,
        "trained output",
    );
}
