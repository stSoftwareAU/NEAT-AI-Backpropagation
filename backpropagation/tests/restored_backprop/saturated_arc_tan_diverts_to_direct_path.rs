//! Moved from NEAT-AI `test/restored-backprop/SaturatedArcTanDivertsToDirectPath.ts`
//! (original: `test/propagate/SaturatedArcTanDivertsToDirectPath.ts`). One
//! `propagate` + `propagateUpdate` in the original is one epoch.
//!
//! As in NEAT-AI: the original asserted the direct weight's exact new value
//! (−9) under `generations: 0`. The trainer always uses generations 1, which
//! averages each proposal with the current value, so the error is shared
//! between the direct weight and the output bias. The test asserts that the
//! saturated bias stays put, the direct weight moves down and the output
//! reaches the target.

use crate::common::{
    Options, activate, assert_close, bias_of, creature, export, sample, train, weight_of,
};
use serde_json::json;

/// NEAT-AI "restored SaturatedArcTanDivertsToDirectPath - saturated ArcTan
/// parent diverts error to the direct path".
#[test]
fn saturated_arc_tan_parent_diverts_error_to_the_direct_path() {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"uuid": "sat-arctan", "type": "hidden", "squash": "ArcTan", "bias": 100},
            {"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "sat-arctan", "weight": 1},
            {"fromUUID": "sat-arctan", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1},
        ],
    }));
    let actual = f64::from(activate(&export(&json), &[1.0])[0]);

    let trained = train(
        &json,
        &[sample(&[1.0], &[actual - 10.0])],
        Options::epochs(1).learning_rate(1.0).scales(1000.0, 1000.0),
    );

    assert_close(
        bias_of(&trained, "sat-arctan"),
        100.0,
        1e-12,
        "saturated bias",
    );
    let direct = weight_of(&trained, "input-0", "output-0");
    assert!(
        direct < 1.0,
        "the direct weight should take the update, got {direct}"
    );
    let after = f64::from(activate(&trained, &[1.0])[0]);
    assert_close(after, actual - 10.0, 1e-5, "trained output");
}
