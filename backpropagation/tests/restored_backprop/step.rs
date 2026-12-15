//! Moved from NEAT-AI `test/restored-backprop/STEP.ts` (original:
//! `test/propagate/STEP.ts`). The original's single `propagateUpdate` after 100
//! passes over 1,000 samples is one epoch over those 100,000 records. The
//! inputs are seeded where the original drew new ones each run.

use crate::common::{
    Options, Sample, activate, assert_close, bias_of, creature, export, seeded_random, train,
};
use serde_json::{Value, json};

fn step_creature(tanh_bias: f64) -> Value {
    creature(json!({
        "neurons": [
            {"type": "hidden", "uuid": "step-1", "squash": "STEP", "bias": 0.5},
            {"type": "hidden", "uuid": "tanh-1", "squash": "TANH", "bias": tanh_bias},
            {"type": "output", "squash": "IDENTITY", "uuid": "output-0", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "step-1", "weight": 1},
            {"fromUUID": "input-0", "toUUID": "tanh-1", "weight": 1},
            {"fromUUID": "step-1", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "tanh-1", "toUUID": "output-0", "weight": 1},
        ],
        "input": 1,
        "output": 1,
    }))
}

/// NEAT-AI "restored STEP - backprop adjusts TANH neuron bias while STEP neuron
/// remains stable".
#[test]
fn adjusts_tanh_neuron_bias_while_step_neuron_remains_stable() {
    // Record the outputs of the original creature, then move the TANH bias and
    // train back towards those outputs.
    let reference = export(&step_creature(0.0));
    let mut random = seeded_random(1000);
    let samples: Vec<Sample> = (0..1000)
        .map(|_| {
            let input = vec![random() as f32];
            let output = activate(&reference, &input);
            Sample { input, output }
        })
        .collect();
    let records: Vec<Sample> = (0..100).flat_map(|_| samples.iter().cloned()).collect();

    let trained = train(
        &step_creature(0.5),
        &records,
        Options::epochs(1).learning_rate(1.0),
    );

    assert_close(bias_of(&trained, "step-1"), 1.0, 0.7, "step-1 bias");
    let tanh = bias_of(&trained, "tanh-1");
    assert!(
        (-0.2..0.8).contains(&tanh),
        "tanh-1 bias {tanh} not in range"
    );
}
