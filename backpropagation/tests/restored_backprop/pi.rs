//! Moved from NEAT-AI `test/restored-backprop/PI.ts` (original:
//! `test/propagate/PI.ts`). One `propagateUpdate` in the original is one
//! epoch, and the samples propagated before it are that epoch's records.

use crate::common::{
    Options, Sample, activate, assert_close, creature, sample, seeded_random, train, weight_of,
};
use serde_json::{Value, json};
use std::f64::consts::PI;

fn pi_creature() -> Value {
    creature(json!({
        "neurons": [{"type": "output", "squash": "IDENTITY", "uuid": "output-0", "bias": 0}],
        "synapses": [{"fromUUID": "input-1", "toUUID": "output-0", "weight": 1}],
        "input": 3,
        "output": 1,
    }))
}

fn record(input: &[f64]) -> Sample {
    sample(input, &[PI * input[1]])
}

const IN_A: [f32; 3] = [-1.0, 1.0, 0.0];

fn moved_towards_pi(epochs: u64, scale: f64) {
    let trained = train(
        &pi_creature(),
        &[record(&[-1.0, 1.0, 0.0])],
        Options::epochs(epochs)
            .learning_rate(1.0)
            .scales(scale, scale),
    );
    let weight = weight_of(&trained, "input-1", "output-0");
    assert!(
        (PI - weight).abs() < (PI - 1.0).abs(),
        "Weight did not move toward π: initial=1, final={weight}"
    );
    let out = activate(&trained, &IN_A)[0];
    assert!(out.is_finite(), "Output should be finite: {out}");
}

/// NEAT-AI "restored PI - repeated propagate-update cycles converge to
/// PI*input target".
#[test]
fn repeated_propagate_update_cycles_converge_to_pi_input_target() {
    moved_towards_pi(10, 2.0);
}

/// NEAT-AI "restored PI - single propagate-update cycle moves output towards
/// PI*input target".
#[test]
fn single_propagate_update_cycle_moves_output_towards_pi_input_target() {
    moved_towards_pi(1, 20.0);
}

/// NEAT-AI "restored PI - converges toward PI*input after 1000 random training
/// samples".
#[test]
fn converges_toward_pi_input_after_1000_random_training_samples() {
    let mut random = seeded_random(1000);
    let records: Vec<Sample> = (0..1_000)
        .map(|_| record(&[random(), random(), random()]))
        .collect();
    let trained = train(
        &pi_creature(),
        &records,
        Options::epochs(1).learning_rate(1.0).scales(5.0, 5.0),
    );
    assert_close(f64::from(activate(&trained, &IN_A)[0]), PI, 0.2, "output");
}
