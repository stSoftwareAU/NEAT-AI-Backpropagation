//! Moved from NEAT-AI `test/propagate/AccumulationCounts.ts` (deleted with
//! the TypeScript trainer in 65b1766; NEAT-AI #1652).
//!
//! A neuron's and a synapse's accumulation count is the number of records,
//! not records × downstream fan-out.
//!
//! The originals ran the TypeScript `activateAndTrace` + `propagate` per
//! record and read `SynapseState.count` / `NeuronState.count`. Here
//! [`accumulate_creature_learning`] runs the trainer's propagate pass over a
//! corpus of the same records, and the counts are read from its
//! `LearningSignal`. `batchSize: 1000` only kept the TypeScript batch resets
//! from clearing the counts; this pass has no batches, so it is not needed.

use crate::common::{creature, export, sample, write_corpus};
use crate::internals::config;
use neat_ai_backpropagation::{BackpropConfig, LearningSignal, accumulate_creature_learning};
use neat_core::{CreatureExport, compile_creature};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::json;
use tempfile::tempdir;

/// `input-0 → h1 → output-0 … output-(outputs − 1)`, all IDENTITY, weight 1.
fn fan_out(outputs: usize) -> CreatureExport {
    let mut neurons =
        vec![json!({"type": "hidden", "uuid": "h1", "squash": "IDENTITY", "bias": 0})];
    let mut synapses = vec![json!({"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0})];
    for i in 0..outputs {
        let uuid = format!("output-{i}");
        neurons.push(json!({"type": "output", "uuid": uuid, "squash": "IDENTITY", "bias": 0}));
        synapses.push(json!({"fromUUID": "h1", "toUUID": uuid, "weight": 1.0}));
    }
    export(&creature(json!({
        "input": 1, "output": outputs, "neurons": neurons, "synapses": synapses,
    })))
}

fn counts_config() -> BackpropConfig {
    BackpropConfig {
        plank_constant: 1e-12,
        maximum_weight_adjustment_scale: 10.0,
        maximum_bias_adjustment_scale: 10.0,
        disable_random_samples: true,
        ..config(1.0, 0.1)
    }
}

/// Run the trainer's propagate pass over `records` copies of input 1 with
/// every target 1.1.
fn learn(creature: &CreatureExport, records: usize) -> LearningSignal {
    let dir = tempdir().unwrap();
    let targets = vec![1.1; creature.output];
    let data = write_corpus(dir.path(), &vec![sample(&[1.0], &targets); records]);
    let mut network = compile_creature(creature).unwrap();
    accumulate_creature_learning(
        creature,
        &mut network,
        &data,
        &counts_config(),
        None,
        &mut StdRng::seed_from_u64(1),
    )
    .unwrap()
}

fn synapse_index(creature: &CreatureExport, from: &str, to: &str) -> usize {
    creature
        .synapses
        .iter()
        .position(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap()
}

fn neuron_index(creature: &CreatureExport, uuid: &str) -> usize {
    creature
        .neurons
        .iter()
        .position(|n| n.uuid == uuid)
        .unwrap()
}

/// "AccumulationCounts - synapse count equals training samples not fan-out".
#[test]
fn synapse_count_equals_training_samples_not_fan_out() {
    let creature = fan_out(3);
    let learning = learn(&creature, 5);
    let count = learning.weights[synapse_index(&creature, "input-0", "h1")].count;
    assert_eq!(count, 5.0, "input-0 → h1 count should be 5, not 15");
}

/// "AccumulationCounts - neuron bias count equals training samples not
/// fan-out".
#[test]
fn neuron_bias_count_equals_training_samples_not_fan_out() {
    let creature = fan_out(3);
    let learning = learn(&creature, 5);
    let count = learning.biases[neuron_index(&creature, "h1")].count;
    assert_eq!(count, 5.0, "h1 count should be 5, not 15");
}

/// "AccumulationCounts - fan-out does not inflate counts vs single output".
#[test]
fn fan_out_does_not_inflate_counts_vs_single_output() {
    let single = fan_out(1);
    let triple = fan_out(3);
    let single_learning = learn(&single, 10);
    let triple_learning = learn(&triple, 10);
    assert_eq!(
        single_learning.weights[synapse_index(&single, "input-0", "h1")].count,
        triple_learning.weights[synapse_index(&triple, "input-0", "h1")].count,
        "input-0 → h1 count should not depend on fan-out"
    );
    assert_eq!(
        single_learning.biases[neuron_index(&single, "h1")].count,
        triple_learning.biases[neuron_index(&triple, "h1")].count,
        "h1 count should not depend on fan-out"
    );
}

/// "AccumulationCounts - output synapse counts match training samples".
#[test]
fn output_synapse_counts_match_training_samples() {
    let creature = fan_out(3);
    let learning = learn(&creature, 7);
    for i in 0..3 {
        let count = learning.weights[synapse_index(&creature, "h1", &format!("output-{i}"))].count;
        assert_eq!(count, 7.0, "h1 → output-{i} count should be 7");
    }
}
