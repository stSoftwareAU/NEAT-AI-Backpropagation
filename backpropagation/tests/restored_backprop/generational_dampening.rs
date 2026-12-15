//! Moved from NEAT-AI `test/propagate/GenerationalDampening.ts` (deleted with
//! the TypeScript trainer in 65b1766; NEAT-AI #1436).
//!
//! The dampening factor is capped (effective generations ≤ 2 × count), so a
//! high `generations` cannot drown the gradient signal.
//!
//! The originals called the TypeScript `accumulateWeight` / `accumulateBias`
//! and `calculateWeight` / `calculateBias`. Here neat-core's accumulate step
//! fills the trainer's `WeightSignal` / `BiasSignal`, and `propose`
//! calculates.
//!
//! The two `createBackPropagationConfig` tests checked NEAT-AI's config:
//! - "default generations is capped at reasonable value" checked that the
//!   random default (1–10) never passed 10. This trainer has no random draw;
//!   its default is the fixed 1, so the test checks that default is in range.
//! - "explicit generations above cap is still respected" checked the config
//!   kept 50. Here it checks that 50 reaches the calculation: with enough
//!   records it dampens more than the old cap of 10 would.

use crate::internals::{accumulate_bias, accumulate_weight, config};
use neat_ai_backpropagation::{BackpropConfig, BiasSignal, WeightSignal};

fn weight_config(generations: f64) -> BackpropConfig {
    BackpropConfig {
        maximum_weight_adjustment_scale: 100.0,
        limit_weight_scale: 100_000.0,
        ..config(generations, 1.0)
    }
}

fn bias_config(generations: f64) -> BackpropConfig {
    BackpropConfig {
        maximum_bias_adjustment_scale: 100.0,
        limit_bias_scale: 100_000.0,
        ..config(generations, 1.0)
    }
}

fn weight_after(records: usize, target: f64, cfg: &BackpropConfig) -> f64 {
    let mut signal = WeightSignal::default();
    for _ in 0..records {
        accumulate_weight(&mut signal, 1.0, target, 1.0, cfg);
    }
    signal.propose(1.0, cfg, cfg.learning_rate)
}

fn bias_after(
    records: usize,
    (target_pre, pre, current): (f64, f64, f64),
    cfg: &BackpropConfig,
) -> f64 {
    let mut signal = BiasSignal::default();
    for _ in 0..records {
        accumulate_bias(&mut signal, target_pre, pre, current, cfg);
    }
    signal.propose(current, cfg, cfg.learning_rate)
}

/// "calculateWeight - high generations does not overwhelm gradient signal".
#[test]
fn calculate_weight_high_generations_does_not_overwhelm_gradient_signal() {
    let result = weight_after(10, 3.0, &weight_config(100.0));
    assert!(
        result > 1.1,
        "with 10 samples, weight should move noticeably from 1, got {result}"
    );
}

/// "calculateWeight - dampening cap limits generational inertia".
#[test]
fn calculate_weight_dampening_cap_limits_generational_inertia() {
    let low = weight_after(20, 5.0, &weight_config(2.0));
    let high = weight_after(20, 5.0, &weight_config(100.0));
    assert!(
        high > 1.0,
        "high generations should still move towards 5, got {high}"
    );
    let ratio = (high - 1.0) / (low - 1.0);
    assert!(
        ratio > 0.25,
        "high generations should not cut the adjustment by more than 4x, ratio {ratio}"
    );
}

/// "calculateWeight - generations=0 still works correctly".
#[test]
fn calculate_weight_generations_0_still_works() {
    let result = weight_after(1, 3.0, &weight_config(0.0));
    assert!(result > 1.0, "should move towards 3, got {result}");
}

/// "calculateBias - high generations does not overwhelm gradient signal".
#[test]
fn calculate_bias_high_generations_does_not_overwhelm_gradient_signal() {
    let result = bias_after(10, (-2.0, 1.0, 1.0), &bias_config(100.0));
    assert!(
        result < 0.9,
        "with 10 samples, bias should move noticeably from 1, got {result}"
    );
}

/// "calculateBias - dampening cap limits generational inertia".
#[test]
fn calculate_bias_dampening_cap_limits_generational_inertia() {
    let low = bias_after(20, (5.0, 0.0, 0.0), &bias_config(2.0));
    let high = bias_after(20, (5.0, 0.0, 0.0), &bias_config(100.0));
    assert!(
        high > 0.0,
        "high generations should still move towards 5, got {high}"
    );
    assert!(
        high / low > 0.25,
        "high generations should not cut the bias adjustment by more than 4x: {high} / {low}"
    );
}

/// "calculateBias - generations=0 still works correctly".
#[test]
fn calculate_bias_generations_0_still_works() {
    let result = bias_after(1, (-2.0, 1.0, 1.0), &bias_config(0.0));
    assert!(
        result < 1.0,
        "should move towards the target bias, got {result}"
    );
}

/// "createBackPropagationConfig - default generations is capped at reasonable
/// value" (see the module header for the change).
#[test]
fn default_generations_is_capped_at_reasonable_value() {
    let generations = BackpropConfig::default().generations;
    assert!(
        (0.0..=10.0).contains(&generations),
        "default generations should be within 0..=10, got {generations}"
    );
}

/// "createBackPropagationConfig - explicit generations above cap is still
/// respected" (see the module header for the change).
#[test]
fn explicit_generations_above_cap_is_still_respected() {
    // 50 records let up to 100 generations through the 2 × count cap.
    let fifty = bias_after(50, (5.0, 0.0, 0.0), &bias_config(50.0));
    let ten = bias_after(50, (5.0, 0.0, 0.0), &bias_config(10.0));
    assert!(
        fifty < ten,
        "generations 50 should dampen more than 10: {fifty} vs {ten}"
    );
}
