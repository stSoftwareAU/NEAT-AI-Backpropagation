//! Moved from NEAT-AI `test/propagate/Generation.ts` (deleted with the
//! TypeScript trainer in 65b1766).
//!
//! The originals read a creature whose trace already held the accumulated
//! state and called the TypeScript `calculateBias` / `calculateWeight`. Here
//! the same accumulated state is a `BiasSignal` / `WeightSignal`, and the
//! trainer's `propose` calculates.

use crate::common::assert_close;
use crate::internals::config;
use neat_ai_backpropagation::{BackpropConfig, BiasSignal, WeightSignal};

fn scales(generations: f64, scale: f64) -> BackpropConfig {
    BackpropConfig {
        maximum_bias_adjustment_scale: scale,
        maximum_weight_adjustment_scale: scale,
        ..config(generations, 1.0)
    }
}

/// "calculateBias - generation 0 produces full adjustment, generation 1
/// produces dampened adjustment".
#[test]
fn calculate_bias_generation_0_full_generation_1_dampened() {
    // Trace: count 1, totalAdjustedBias −2.54, bias 1.
    let signal = BiasSignal {
        count: 1.0,
        total_adjusted_bias: -2.54,
        no_change: false,
    };
    let cfg0 = scales(0.0, 2.0);
    let bias = signal.propose(1.0, &cfg0, cfg0.learning_rate);
    assert_close(bias, -1.0, 0.0001, "generation 0");

    let cfg1 = scales(1.0, 2.0);
    let bias2 = signal.propose(1.0, &cfg1, cfg1.learning_rate);
    assert_close(bias2, -0.77, 0.0001, "generation 1");

    // Generation 1 moves the bias less from the original (1) than generation 0.
    assert!(
        (bias2 - 1.0).abs() < (bias - 1.0).abs(),
        "generation 1 adjustment ({bias2}) should be closer to 1 than generation 0 ({bias})"
    );
}

/// "calculateWeight - generation 0 produces full adjustment, generation 10
/// produces dampened adjustment".
#[test]
fn calculate_weight_generation_0_full_generation_10_dampened() {
    // Trace: count 1, totalPositiveActivation 2, countPositiveActivations 1,
    // totalPositiveAdjustedValue 0.2, weight 1.
    let signal = WeightSignal {
        count: 1.0,
        total_positive_activation: 2.0,
        count_positive: 1.0,
        total_positive_adjusted_value: 0.2,
        ..WeightSignal::default()
    };
    let cfg0 = scales(0.0, 5.0);
    let w1 = signal.propose(1.0, &cfg0, cfg0.learning_rate);
    assert_close(w1, 0.1, 0.2, "generation 0 weight");

    // Effective generations is min(10, 1 × 2) = 2 (NEAT-AI #1436), so the
    // weight averages (0.1 + 2 × 1) / 3 = 0.7.
    let cfg10 = scales(10.0, 2.0);
    let w2 = signal.propose(1.0, &cfg10, cfg10.learning_rate);
    assert_close(w2, 0.7, 0.1, "generation 10 weight");

    assert!(
        (w2 - 1.0).abs() < (w1 - 1.0).abs(),
        "generation 10 adjustment ({w2}) should be closer to 1 than generation 0 ({w1})"
    );
}
