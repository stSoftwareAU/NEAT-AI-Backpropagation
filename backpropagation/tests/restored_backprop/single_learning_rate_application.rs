//! Moved from NEAT-AI `test/propagate/SingleLearningRateApplication.ts`
//! (deleted with the TypeScript trainer in 65b1766; NEAT-AI #1653).
//!
//! The learning rate is applied once per update, not in both the accumulate
//! and the calculate step: with learning rate 0.5, a delta of 2 moves the
//! value by 1 (twice would move it by 0.5).
//!
//! The originals called the TypeScript `accumulateWeight` / `accumulateBias`
//! (and their 4-way / 8-way batch forms) and `calculateWeight` /
//! `calculateBias`. Here neat-core's accumulate step fills the trainer's
//! `WeightSignal` / `BiasSignal`, and the trainer's `propose` calculates.

use crate::common::assert_close;
use crate::internals::{accumulate_bias, accumulate_weight, config, fold_bias, fold_weight};
use neat_ai_backpropagation::{BackpropConfig, BiasSignal, WeightSignal};
use neat_core::{
    accumulate_bias_batch_4way_checked, accumulate_bias_batch_8way_checked,
    accumulate_weight_batch_4way_checked, accumulate_weight_batch_8way_checked,
};

const LEARNING_RATE: f64 = 0.5;

fn weight_config() -> BackpropConfig {
    BackpropConfig {
        maximum_weight_adjustment_scale: 1000.0,
        limit_weight_scale: 100_000.0,
        plank_constant: 1e-10,
        ..config(0.0, LEARNING_RATE)
    }
}

fn bias_config() -> BackpropConfig {
    BackpropConfig {
        maximum_bias_adjustment_scale: 1000.0,
        limit_bias_scale: 100_000.0,
        plank_constant: 1e-10,
        ..config(0.0, LEARNING_RATE)
    }
}

/// "Issue #1653 - weight update applies learning rate exactly once".
#[test]
fn weight_update_applies_learning_rate_exactly_once() {
    let cfg = weight_config();
    let mut signal = WeightSignal::default();
    // Target weight 3 / 1 = 3; delta 2; once: 1 + 0.5 × 2 = 2.
    accumulate_weight(&mut signal, 1.0, 3.0, 1.0, &cfg);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "learning rate applied exactly once");
}

/// "Issue #1653 - weight batch 4-way applies learning rate exactly once".
#[test]
fn weight_batch_4_way_applies_learning_rate_exactly_once() {
    let cfg = weight_config();
    let packed = accumulate_weight_batch_4way_checked(
        &[1.0; 4],
        &[3.0; 4],
        &[1.0; 4],
        cfg.plank_constant,
        cfg.learning_rate,
        cfg.maximum_weight_adjustment_scale,
        cfg.limit_weight_scale,
    )
    .unwrap();
    let mut signal = WeightSignal::default();
    fold_weight(&mut signal, &packed, 0);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "batch 4-way: learning rate once");
}

/// "Issue #1653 - weight batch 8-way applies learning rate exactly once".
#[test]
fn weight_batch_8_way_applies_learning_rate_exactly_once() {
    let cfg = weight_config();
    let packed = accumulate_weight_batch_8way_checked(
        &[1.0; 8],
        &[3.0; 8],
        &[1.0; 8],
        cfg.plank_constant,
        cfg.learning_rate,
        cfg.maximum_weight_adjustment_scale,
        cfg.limit_weight_scale,
    )
    .unwrap();
    let mut signal = WeightSignal::default();
    fold_weight(&mut signal, &packed, 0);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "batch 8-way: learning rate once");
}

/// "Issue #1653 - bias update applies learning rate exactly once".
#[test]
fn bias_update_applies_learning_rate_exactly_once() {
    let cfg = bias_config();
    let mut signal = BiasSignal::default();
    // targetPreActivation 4, preActivation 2: target bias 1 + 2 = 3; once: 2.
    accumulate_bias(&mut signal, 4.0, 2.0, 1.0, &cfg);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "bias learning rate applied exactly once");
}

/// "Issue #1653 - bias batch 4-way applies learning rate exactly once".
#[test]
fn bias_batch_4_way_applies_learning_rate_exactly_once() {
    let cfg = bias_config();
    let packed = accumulate_bias_batch_4way_checked(
        &[4.0; 4],
        &[2.0; 4],
        &[1.0; 4],
        cfg.plank_constant,
        cfg.learning_rate,
        cfg.maximum_bias_adjustment_scale,
        cfg.limit_bias_scale,
    )
    .unwrap();
    let mut signal = BiasSignal::default();
    fold_bias(&mut signal, &packed, 0);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "batch 4-way bias: learning rate once");
}

/// "Issue #1653 - bias batch 8-way applies learning rate exactly once".
#[test]
fn bias_batch_8_way_applies_learning_rate_exactly_once() {
    let cfg = bias_config();
    let packed = accumulate_bias_batch_8way_checked(
        &[4.0; 8],
        &[2.0; 8],
        &[1.0; 8],
        cfg.plank_constant,
        cfg.learning_rate,
        cfg.maximum_bias_adjustment_scale,
        cfg.limit_bias_scale,
    )
    .unwrap();
    let mut signal = BiasSignal::default();
    fold_bias(&mut signal, &packed, 0);
    let result = signal.propose(1.0, &cfg, cfg.learning_rate);
    assert_close(result, 2.0, 0.01, "batch 8-way bias: learning rate once");
}
