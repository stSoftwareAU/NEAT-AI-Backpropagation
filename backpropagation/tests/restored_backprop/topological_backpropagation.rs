//! Moved from NEAT-AI `test/restored-backprop/TopologicalBackpropagation.ts`
//! (original: `test/propagate/TopologicalBackpropagation.ts`). One
//! `applyLearnings` in the original is one epoch. As in NEAT-AI, the original's
//! TypeScript-only options (`generations`, `plankConstant`, `batchSize`,
//! `trainingMutationRate`) are not part of the request and are left out.
//!
//! NOT moved (not restored in step 1 either): "self-loop handled correctly".
//! The trainer takes forward-only creatures only, and a forward-only creature
//! cannot hold a self-loop.

use crate::common::{Options, Sample, activate, creature, export, sample, train, weight_of};
use serde_json::{Value, json};

/// Sum of absolute output errors for one record.
fn abs_error(creature: &neat_core::CreatureExport, record: &Sample) -> f64 {
    activate(creature, &record.input)
        .iter()
        .zip(&record.output)
        .map(|(&o, &t)| f64::from((o - t).abs()))
        .sum()
}

fn config() -> Options {
    Options::epochs(1).learning_rate(0.05).scales(1.0, 1.0)
}

fn assert_error_decreases(json: Value, record: Sample) {
    let json = creature(json);
    let initial = abs_error(&export(&json), &record);
    let trained = train(&json, std::slice::from_ref(&record), config());
    let last = abs_error(&trained, &record);
    assert!(
        last < initial,
        "Error should decrease: initial={initial}, final={last}"
    );
}

fn single_identity(weight: f64) -> Value {
    creature(json!({
        "input": 1, "output": 1,
        "neurons": [{"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0}],
        "synapses": [{"fromUUID": "input-0", "toUUID": "output-0", "weight": weight}],
    }))
}

/// NEAT-AI "restored TopologicalBackpropagation - single neuron convergence".
#[test]
fn single_neuron_convergence() {
    let record = sample(&[1.0], &[0.8]);
    let trained = train(
        &single_identity(0.5),
        std::slice::from_ref(&record),
        config().learning_rate(0.1),
    );
    let error = abs_error(&trained, &record);
    assert!(
        error < 0.3,
        "Error should decrease after training, got {error}"
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - multi-layer convergence".
#[test]
fn multi_layer_convergence() {
    assert_error_decreases(
        json!({
            "input": 2, "output": 1,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "h1", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "h2", "weight": 0.4},
                {"fromUUID": "h2", "toUUID": "output-0", "weight": 0.6},
            ],
        }),
        sample(&[0.5, 0.8], &[0.4]),
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - diamond topology converges".
#[test]
fn diamond_topology_converges() {
    assert_error_decreases(
        json!({
            "input": 1, "output": 1,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
                {"fromUUID": "input-0", "toUUID": "h2", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "output-0", "weight": 0.4},
                {"fromUUID": "h2", "toUUID": "output-0", "weight": 0.6},
            ],
        }),
        sample(&[0.7], &[0.3]),
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - multiple outputs converge".
#[test]
fn multiple_outputs_converge() {
    assert_error_decreases(
        json!({
            "input": 2, "output": 2,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
                {"type": "output", "uuid": "output-1", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "h1", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "output-0", "weight": 0.4},
                {"fromUUID": "h1", "toUUID": "output-1", "weight": 0.6},
            ],
        }),
        sample(&[0.5, 0.8], &[0.3, 0.7]),
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - weight updates applied".
#[test]
fn weight_updates_applied() {
    let trained = train(
        &single_identity(0.5),
        &[sample(&[1.0], &[0.8])],
        config().learning_rate(0.1),
    );
    assert!(
        weight_of(&trained, "input-0", "output-0") != 0.5,
        "Weight should be updated after training"
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - no error produces no change".
/// As in NEAT-AI, the original read the internal `noChange` flag; the
/// observable outcome is that a creature whose output already matches the
/// target is left as is.
#[test]
fn no_error_produces_no_change() {
    let json = single_identity(1.0);
    let before = export(&json);
    let after = train(
        &json,
        &[sample(&[0.5], &[0.5])],
        config().learning_rate(0.1),
    );
    assert_eq!(after.synapses[0].weight, before.synapses[0].weight);
    assert_eq!(after.neurons[0].bias, before.neurons[0].bias);
}

/// NEAT-AI "restored TopologicalBackpropagation - deep network converges".
#[test]
fn deep_network_converges() {
    assert_error_decreases(
        json!({
            "input": 2, "output": 1,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h2", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h3", "squash": "TANH", "bias": 0},
                {"type": "hidden", "uuid": "h4", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "h1", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "h2", "weight": 0.4},
                {"fromUUID": "h2", "toUUID": "h3", "weight": 0.6},
                {"fromUUID": "h3", "toUUID": "h4", "weight": 0.5},
                {"fromUUID": "h4", "toUUID": "output-0", "weight": 0.7},
            ],
        }),
        sample(&[0.5, 0.8], &[0.2]),
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - fan-out gradient scales with
/// downstream count".
#[test]
fn fan_out_gradient_scales_with_downstream_count() {
    let options = Options::epochs(1).learning_rate(0.1).scales(10.0, 10.0);
    let single = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1.0},
        ],
    }));
    let single = train(&single, &[sample(&[1.0], &[1.1])], options);
    let single_change = (weight_of(&single, "input-0", "h1") - 1.0).abs();

    let triple = creature(json!({
        "input": 1, "output": 3,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-2", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "output-2", "weight": 1.0},
        ],
    }));
    let triple = train(&triple, &[sample(&[1.0], &[1.1, 1.1, 1.1])], options);
    let triple_change = (weight_of(&triple, "input-0", "h1") - 1.0).abs();

    assert!(
        single_change > 0.0,
        "single output should change the weight"
    );
    let ratio = triple_change / single_change;
    assert!(
        ratio > 2.0,
        "Fan-out gradient ratio should be ~3 (sum), got {ratio} (averaging would give ~1)"
    );
}

/// NEAT-AI "restored TopologicalBackpropagation - fan-out convergence improved".
#[test]
fn fan_out_convergence_improved() {
    assert_error_decreases(
        json!({
            "input": 2, "output": 4,
            "neurons": [
                {"type": "hidden", "uuid": "h1", "squash": "TANH", "bias": 0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
                {"type": "output", "uuid": "output-1", "squash": "IDENTITY", "bias": 0},
                {"type": "output", "uuid": "output-2", "squash": "IDENTITY", "bias": 0},
                {"type": "output", "uuid": "output-3", "squash": "IDENTITY", "bias": 0},
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "h1", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "output-0", "weight": 0.4},
                {"fromUUID": "h1", "toUUID": "output-1", "weight": 0.5},
                {"fromUUID": "h1", "toUUID": "output-2", "weight": 0.3},
                {"fromUUID": "h1", "toUUID": "output-3", "weight": 0.6},
            ],
        }),
        sample(&[0.5, 0.8], &[0.2, 0.3, 0.1, 0.4]),
    );
}
