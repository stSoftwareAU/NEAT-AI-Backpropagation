//! Moved from NEAT-AI `test/restored-backprop/NearZeroWeightClamping.ts`
//! (original: `test/propagate/NearZeroWeightClamping.ts`). One
//! `applyLearnings` in the original is one epoch.
//!
//! As in NEAT-AI: two originals read the hidden neuron's internal
//! `totalErrorAbsolute` after `propagate` with no apply; the tests assert the
//! observable outcome instead, a change to the hidden neuron's bias or inbound
//! weight after one epoch. The large-creature test trains the fixture without
//! its 21 self-connections, because the trainer refuses recurrent creatures.
//! The fixture is NEAT-AI's `test/propagate/large/creature.json` with its
//! traces, `memetic` and `tags` removed, and `large-td0.json` is the first
//! record of its `td.json` (the only one the test uses).
//!
//! NOT moved (dropped in step 1 by Nigel's call, Dec 15): "hidden bias updates
//! through near-zero outbound weight". It asked h1's bias to move when the
//! only path to the output is a 1e-10 weight. The true gradient on that bias
//! is about 1e-10: the clamped target pushed back through the near-zero weight
//! lands at exactly ±1 for TANH, so the unsquash returns the hint and the bias
//! delta is 0. The TypeScript trainer only moved it through mini-batch drift,
//! which this full-batch trainer does not have, and making it pass would mean
//! nudging biases on saturated targets, which would change GRQ's training.
//! "gradient reaches hidden neuron through near-zero outbound weight" still
//! checks that h1 is reached through that weight.

use crate::common::{
    Options, Sample, activate, all_finite, bias_of, creature, sample, train, weight_of,
};
use serde_json::{Value, json};

fn options() -> Options {
    Options::epochs(1).learning_rate(0.1).scales(1.0, 1.0)
}

fn outbound_near_zero() -> Value {
    creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1e-10},
        ],
    }))
}

fn chain_near_zero() -> Value {
    creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
            {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "h2", "weight": 1e-10},
            {"fromUUID": "h2", "toUUID": "output-0", "weight": 1.0},
        ],
    }))
}

fn one_sample() -> Sample {
    sample(&[1.0], &[0.5])
}

/// True when h1's bias or its inbound weight moved during training.
fn h1_moved(json: &Value) -> bool {
    let trained = train(json, &[one_sample()], options());
    bias_of(&trained, "h1") != 0.0 || weight_of(&trained, "input-0", "h1") != 1.0
}

/// NEAT-AI "restored NearZeroWeightClamping - gradient reaches hidden neuron
/// through near-zero outbound weight".
#[test]
fn gradient_reaches_hidden_neuron_through_near_zero_outbound_weight() {
    assert!(
        h1_moved(&outbound_near_zero()),
        "H1 should receive gradient signal through near-zero outbound weight"
    );
}

/// NEAT-AI "restored NearZeroWeightClamping - gradient flows through deep
/// near-zero chain".
#[test]
fn gradient_flows_through_deep_near_zero_chain() {
    assert!(
        h1_moved(&chain_near_zero()),
        "H1 should receive gradient through near-zero weight chain"
    );
}

/// NEAT-AI "restored NearZeroWeightClamping - no gradient explosion from
/// clamped targets".
#[test]
fn no_gradient_explosion_from_clamped_targets() {
    let mut opts = options();
    opts.epochs = 3;
    let trained = train(&chain_near_zero(), &[one_sample()], opts);
    for synapse in &trained.synapses {
        assert!(synapse.weight.is_finite(), "weight {}", synapse.weight);
        assert!(
            synapse.weight.abs() < 1e6,
            "Weight should not explode, got {}",
            synapse.weight
        );
    }
    let out = activate(&trained, &[1.0]);
    assert!(out[0].is_finite(), "Output must be finite, got {}", out[0]);
}

/// NEAT-AI "restored NearZeroWeightClamping - large creature finite values with
/// near-zero paths".
#[test]
fn large_creature_finite_values_with_near_zero_paths() {
    let mut json: Value =
        serde_json::from_str(include_str!("../fixtures/restored/large-creature.json")).unwrap();
    let synapses: Vec<Value> = json["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["fromUUID"] != s["toUUID"])
        .cloned()
        .collect();
    json["synapses"] = Value::Array(synapses);
    let json = creature(json);
    let td0: Value =
        serde_json::from_str(include_str!("../fixtures/restored/large-td0.json")).unwrap();
    let values = |key: &str| -> Vec<f64> {
        td0[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let record = sample(&values("input"), &values("output"));

    let trained = train(
        &json,
        std::slice::from_ref(&record),
        Options::epochs(1).learning_rate(0.01).scales(1.0, 1.0),
    );

    for (i, out) in activate(&trained, &record.input).iter().enumerate() {
        assert!(out.is_finite(), "Output {i} should be finite");
    }
    assert!(all_finite(&trained), "every weight and bias must be finite");
}
