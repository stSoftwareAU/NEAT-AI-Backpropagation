//! Moved from NEAT-AI `test/restored-backprop/Constants.ts` (original:
//! `test/propagate/Constants.ts`). One `propagateUpdate` in the original is one
//! epoch, and the samples propagated before it are that epoch's records.
//!
//! The many-generations test pins the `fixed` strategy, as NEAT-AI does: the
//! original drew a random strategy and retried; under `decay` the output ends
//! about 1.42 away, outside its 1.1 tolerance (`fixed` ends about 0.54 away).
//! [`crate::common`] sends `fixed` for every test, so no option is needed.

use crate::common::{
    Options, Sample, activate, assert_close, creature, sample, seeded_random, train,
};
use neat_core::CreatureExport;
use serde_json::{Value, json};
use std::f64::consts::{E, LN_2, PI, SQRT_2};

fn three_inputs() -> Value {
    creature(json!({
        "input": 3, "output": 1,
        "neurons": [{"type": "output", "squash": "IDENTITY", "uuid": "output-0", "bias": 0}],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "input-2", "toUUID": "output-0", "weight": 1},
        ],
    }))
}

fn make_output(input: &[f64]) -> f64 {
    PI + input[0] * E + input[1] * SQRT_2 + input[2] * LN_2
}

fn record(input: &[f64]) -> Sample {
    sample(input, &[make_output(input)])
}

fn output(creature: &CreatureExport, input: &[f64]) -> f64 {
    let input: Vec<f32> = input.iter().map(|&v| v as f32).collect();
    f64::from(activate(creature, &input)[0])
}

const IN_A: [f64; 3] = [-1.0, 1.0, 0.0];

/// NEAT-AI "restored Constants - backprop converges single sample to
/// constant-weighted target".
#[test]
fn converges_single_sample_to_constant_weighted_target() {
    let trained = train(
        &three_inputs(),
        &[record(&IN_A)],
        Options::epochs(200).learning_rate(0.3).scales(0.5, 0.5),
    );
    assert_close(output(&trained, &IN_A), make_output(&IN_A), 0.001, "output");
}

/// NEAT-AI "restored Constants - backprop converges repeated identical samples
/// to constant target".
#[test]
fn converges_repeated_identical_samples_to_constant_target() {
    let trained = train(
        &three_inputs(),
        &vec![record(&IN_A); 10],
        Options::epochs(200).learning_rate(0.3).scales(0.5, 0.5),
    );
    assert_close(output(&trained, &IN_A), make_output(&IN_A), 0.001, "output");
}

/// NEAT-AI "restored Constants - backprop learns constant-weighted mapping from
/// few known samples".
#[test]
fn learns_constant_weighted_mapping_from_few_known_samples() {
    let inputs = [
        [
            -0.6221729575213817,
            -0.7553897617773555,
            0.13402074408170073,
        ],
        [
            0.5652223287089484,
            -0.08786197216796943,
            -0.07580976670477835,
        ],
        [-0.3625857055962145, -0.31442846346985, -0.4490761153186331],
    ];
    // The original propagated the three samples 100 times, then applied once.
    let records: Vec<Sample> = (0..100)
        .flat_map(|_| inputs.iter().map(|i| record(i)))
        .collect();
    let trained = train(
        &three_inputs(),
        &records,
        Options::epochs(1).learning_rate(0.05).scales(20.0, 20.0),
    );
    assert_close(
        output(&trained, &inputs[1]),
        make_output(&inputs[1]),
        5.0,
        "output",
    );
}

/// NEAT-AI "restored Constants - backprop converges over many generations with
/// random training samples".
#[test]
fn converges_over_many_generations_with_random_training_samples() {
    let mut random = seeded_random(4241);
    let observations: Vec<[f64; 3]> = (0..100)
        .map(|_| [random() * 1.5, random() * 1.5, random() * 1.5])
        .collect();
    // The original ran 100 updates, each after ten passes over the samples.
    let records: Vec<Sample> = observations.iter().map(|o| record(o)).collect();
    let trained = train(&three_inputs(), &records, Options::epochs(100));
    let input = observations[22];
    assert_close(output(&trained, &input), make_output(&input), 1.1, "output");
}
