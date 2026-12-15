//! Moved from NEAT-AI `test/restored-backprop/BiasConvergence.ts` and the
//! rest of its original, `test/propagate/BiasConvergence.ts` (NEAT-AI #1440).
//!
//! NEAT-AI restored the two constant-neuron tests through `trainDir`; they
//! train here the same way. The other originals called the TypeScript
//! `accumulateBias`, `calculateBias` and `adjustedBias`, which NEAT-AI no
//! longer has. Here neat-core's accumulate step fills the trainer's
//! `BiasSignal` and its `propose` calculates; `adjustedBias` with
//! `batchSize: 1` was `calculateBias`, so those tests propose too.
//!
//! Not moved, with the reason:
//! - "adjustedBias - returns original bias before batch boundary" and
//!   "adjustedBias - recalculates at batch boundary" tested the TypeScript
//!   trainer's mini-batches (`batchSize`). This trainer has none: it applies
//!   once per epoch over every record, so there is no batch boundary to
//!   test. The epoch apply itself is checked by the trained tests here.

use crate::common::{Options, assert_close, creature, sample, train};
use crate::internals::{accumulate_bias, config};
use neat_ai_backpropagation::{BackpropConfig, BiasSignal};
use neat_core::CreatureExport;
use serde_json::{Value, json};

fn convergence_config(generations: f64) -> BackpropConfig {
    BackpropConfig {
        maximum_bias_adjustment_scale: 100.0,
        limit_bias_scale: 10_000.0,
        ..config(generations, 1.0)
    }
}

/// Accumulate `records` copies of one record for hidden-0 (bias 1) and
/// propose its new bias.
fn hidden_bias(records: usize, target_pre: f64, cfg: &BackpropConfig) -> f64 {
    let mut signal = BiasSignal::default();
    for _ in 0..records {
        accumulate_bias(&mut signal, target_pre, 1.0, 1.0, cfg);
    }
    signal.propose(1.0, cfg, cfg.learning_rate)
}

/// "Bias convergence - repeated accumulation moves bias towards target".
#[test]
fn repeated_accumulation_moves_bias_towards_target() {
    // targetPreActivation 5, preActivation 1: target bias 1 + 4 = 5.
    let result = hidden_bias(50, 5.0, &convergence_config(0.0));
    assert!(result > 1.0, "bias should increase towards 5, got {result}");
    assert!(result < 5.1, "bias should not overshoot 5, got {result}");
}

/// "Bias convergence - negative target moves bias downward".
#[test]
fn negative_target_moves_bias_downward() {
    let result = hidden_bias(50, -3.0, &convergence_config(0.0));
    assert!(
        result < 1.0,
        "bias should decrease towards −3, got {result}"
    );
}

/// "adjustedBias - disableBiasAdjustment returns original".
#[test]
fn disable_bias_adjustment_returns_original() {
    let cfg = BackpropConfig {
        disable_bias_adjustment: true,
        ..config(0.0, 1.0)
    };
    let mut signal = BiasSignal::default();
    accumulate_bias(&mut signal, 100.0, 1.0, 1.0, &cfg);
    assert_close(
        signal.propose(1.0, &cfg, cfg.learning_rate),
        1.0,
        1e-9,
        "disabled bias",
    );
}

/// "Bias convergence - higher generations dampen adjustment".
#[test]
fn higher_generations_dampen_adjustment() {
    let change_low = (hidden_bias(10, 10.0, &convergence_config(1.0)) - 1.0).abs();
    let change_high = (hidden_bias(10, 10.0, &convergence_config(100.0)) - 1.0).abs();
    assert!(
        change_low > change_high,
        "higher generations should dampen the bias adjustment: {change_low} vs {change_high}"
    );
}

/// "Bias convergence - noChange flag preserves original bias".
#[test]
fn no_change_flag_preserves_original_bias() {
    let cfg = convergence_config(0.0);
    let mut signal = BiasSignal::default();
    for _ in 0..10 {
        accumulate_bias(&mut signal, 10.0, 1.0, 1.0, &cfg);
    }
    signal.no_change = true;
    assert_close(
        signal.propose(1.0, &cfg, cfg.learning_rate),
        1.0,
        1e-9,
        "noChange bias",
    );
}

/// The records "adjustedBias converges to target across diverse starting
/// biases" accumulated, as the original listed them.
const TARGET_VALUES: [f64; 114] = [
    0.1, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 0.2, 0.35, 0.5, 0.75, 1.0,
    1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 20.0, 30.0, 1.0, 40.0, 50.0, 60.0, 70.0,
    80.0, 90.0, 100.0, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
    10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 1.5, 80.0, 90.0, 100.0, 0.2, 0.35, 0.5, 0.75, 1.0,
    1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0,
    90.0, 100.0, 0.2, 2.0, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
    20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 0.2, 0.35, 0.5, 0.75,
];

/// "Bias convergence - adjustedBias converges to target across diverse
/// starting biases".
///
/// The original reassigned its config with `maximumBiasAdjustmentScale: 500`
/// at the first bias above 50, which is the first bias (100), and kept it for
/// the rest; this does the same. Its neuron (hidden-3) has bias 0 throughout.
#[test]
fn converges_to_target_across_diverse_starting_biases() {
    let mut cfg = config(0.0, 1.0);
    for bias in [100.0, -0.1, 0.0, 0.2, -0.3, 4.0, -5.0, 60.0, -70.0] {
        if bias > 50.0 {
            cfg.maximum_bias_adjustment_scale = 500.0;
        }
        let mut signal = BiasSignal::default();
        for target in TARGET_VALUES {
            accumulate_bias(&mut signal, target, target - bias, 0.0, &cfg);
            accumulate_bias(&mut signal, -target, -target - bias, 0.0, &cfg);
        }
        let adjusted = signal.propose(0.0, &cfg, cfg.learning_rate);
        let tolerance = if bias.abs() > 50.0 {
            2.0
        } else if bias.abs() > 3.0 {
            0.5
        } else {
            0.01
        };
        assert_close(adjusted, bias, tolerance, "adjusted bias");
    }
}

/// `input-0 → output-0` and a constant → output-0, both weight 1.
fn constant_creature(constant_bias: f64) -> Value {
    creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "constant", "uuid": "constant-0", "bias": constant_bias},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1},
            {"fromUUID": "constant-0", "toUUID": "output-0", "weight": 1},
        ],
    }))
}

/// The constant neuron's bias and the weight of its one outbound synapse.
fn constant_of(creature: &CreatureExport) -> (f64, f64) {
    let neuron = creature
        .neurons
        .iter()
        .find(|n| n.neuron_type == "constant")
        .expect("constant neuron");
    let synapse = creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == neuron.uuid)
        .expect("synapse from the constant");
    (neuron.bias, synapse.weight)
}

/// NEAT-AI "restored adjustedBias - constant neuron always returns its bias".
///
/// The trainer's clean-up rewrites a constant to the canonical bias 1 and
/// scales its outbound weight to match, so the constant starts canonical, as
/// in NEAT-AI.
#[test]
fn constant_neuron_always_returns_its_bias() {
    let trained = train(
        &constant_creature(1.0),
        &vec![sample(&[1.0], &[5.0]); 50],
        Options::epochs(20).learning_rate(1.0),
    );
    assert_eq!(constant_of(&trained).0, 1.0);
}

/// NEAT-AI "restored adjustedBias - constant neuron's contribution is kept
/// when nothing needs learning".
#[test]
fn constant_neurons_contribution_is_kept_when_nothing_needs_learning() {
    // input 1 × 1 + constant 0.5 × 1 = 1.5, so the output already matches.
    let trained = train(
        &constant_creature(0.5),
        &vec![sample(&[1.0], &[1.5]); 50],
        Options::epochs(1).learning_rate(1.0),
    );
    let (bias, weight) = constant_of(&trained);
    assert_close(bias * weight, 0.5, 1e-9, "constant contribution");
}
