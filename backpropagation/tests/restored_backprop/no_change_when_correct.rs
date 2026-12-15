//! Moved from NEAT-AI `test/restored-backprop/NoChangeWhenCorrect.ts`
//! (original: `test/propagate/NoChangeWhenCorrect.ts`), with the creature's own
//! outputs as the targets.
//!
//! As in NEAT-AI: the original read hidden-3b's traced minimum and maximum
//! activation, which the trainer does not record. When the output already
//! matches the target nothing should be learnt, so the test asserts that every
//! weight and bias is unchanged and every output still matches. The inputs are
//! seeded where the original drew new ones each run.

use crate::common::{Options, Sample, activate, creature, export, seeded_random, train};
use serde_json::json;

/// NEAT-AI "restored NoChangeWhenCorrect - training does not alter a creature
/// whose outputs already match".
#[test]
fn training_does_not_alter_a_creature_whose_outputs_already_match() {
    let json = creature(json!({
        "neurons": [
            {"type": "hidden", "uuid": "hidden-3", "squash": "CLIPPED", "bias": 2.5},
            {"type": "hidden", "uuid": "hidden-3b", "squash": "INVERSE", "bias": -0.1},
            {"type": "hidden", "uuid": "hidden-4", "squash": "IF", "bias": 0},
            {"type": "output", "squash": "IDENTITY", "uuid": "output-0", "bias": 1},
            {"type": "output", "squash": "IDENTITY", "uuid": "output-1", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "hidden-3", "weight": -0.3},
            {"fromUUID": "input-0", "toUUID": "hidden-4", "weight": -0.3, "type": "condition"},
            {"fromUUID": "hidden-3", "toUUID": "hidden-3b", "weight": 0.3},
            {"fromUUID": "hidden-3", "toUUID": "hidden-4", "weight": 0.3, "type": "positive"},
            {"fromUUID": "hidden-3", "toUUID": "output-0", "weight": 0.6},
            {"fromUUID": "hidden-3b", "toUUID": "hidden-4", "weight": 0.3, "type": "negative"},
            {"fromUUID": "hidden-4", "toUUID": "output-1", "weight": 0.7},
            {"fromUUID": "input-2", "toUUID": "output-1", "weight": 0.8},
        ],
        "input": 3,
        "output": 2,
    }));
    let before = export(&json);
    let mut random = seeded_random(1000);
    let samples: Vec<Sample> = (0..1000)
        .map(|_| {
            let input = vec![random() as f32, random() as f32, random() as f32];
            let output = activate(&before, &input);
            Sample { input, output }
        })
        .collect();

    let trained = train(&json, &samples, Options::epochs(1));

    let biases =
        |c: &neat_core::CreatureExport| c.neurons.iter().map(|n| n.bias).collect::<Vec<_>>();
    let weights =
        |c: &neat_core::CreatureExport| c.synapses.iter().map(|s| s.weight).collect::<Vec<_>>();
    assert_eq!(biases(&trained), biases(&before));
    assert_eq!(weights(&trained), weights(&before));
    for s in &samples {
        let actual = activate(&trained, &s.input);
        assert_eq!(actual.len(), 2);
        for (y, (&a, &e)) in actual.iter().zip(&s.output).enumerate() {
            let diff = (f64::from(a) - f64::from(e)).abs();
            assert!(diff <= 0.000_001, "output {y}: {a} vs {e}");
        }
    }
}
