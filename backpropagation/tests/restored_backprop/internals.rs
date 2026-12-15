//! Helpers for the tests that drove TypeScript internals NEAT-AI no longer
//! has. They feed this crate's [`BiasSignal`] / [`WeightSignal`] through
//! neat-core's accumulate step, exactly as the trainer's propagate pass does,
//! and propose through the same `propose` the trainer's apply calls.

use neat_ai_backpropagation::{BackpropConfig, BiasSignal, WeightSignal};
use neat_core::{accumulate_bias_batch_4way_checked, accumulate_weight_batch_4way_checked};

/// The TypeScript `createBackPropagationConfig` options these tests set, on
/// top of this crate's defaults. Unset limits keep NEAT-AI's defaults
/// (`limitBiasScale` 10 000, `limitWeightScale` 100 000), which this crate's
/// defaults match.
pub fn config(generations: f64, learning_rate: f64) -> BackpropConfig {
    BackpropConfig {
        generations,
        learning_rate,
        initial_learning_rate: learning_rate,
        // NEAT-AI's default `maximum*AdjustmentScale` is 1.
        maximum_bias_adjustment_scale: 1.0,
        maximum_weight_adjustment_scale: 1.0,
        ..BackpropConfig::default()
    }
}

/// NEAT-AI `accumulateBias(ns, targetPreActivation, preActivation, currentBias)`:
/// one record folded into `signal` by neat-core's accumulate step.
pub fn accumulate_bias(
    signal: &mut BiasSignal,
    target_pre_activation: f64,
    pre_activation: f64,
    current_bias: f64,
    config: &BackpropConfig,
) {
    let lanes = accumulate_bias_batch_4way_checked(
        &[target_pre_activation; 4],
        &[pre_activation; 4],
        &[current_bias; 4],
        config.plank_constant,
        config.learning_rate,
        config.maximum_bias_adjustment_scale,
        config.limit_bias_scale,
    )
    .expect("finite bias record");
    fold_bias(signal, &lanes, 0);
}

/// Fold lane `lane` of a packed bias accumulate result (`count, totalBias,
/// totalAdjustedBias` per lane) into `signal`.
pub fn fold_bias(signal: &mut BiasSignal, packed: &[f64], lane: usize) {
    signal.count += packed[lane * 3];
    signal.total_adjusted_bias += packed[lane * 3 + 2];
}

/// NEAT-AI `accumulateWeight(currentWeight, cs, targetValue, activation)`:
/// one record folded into `signal` by neat-core's accumulate step.
pub fn accumulate_weight(
    signal: &mut WeightSignal,
    current_weight: f64,
    target_value: f64,
    activation: f64,
    config: &BackpropConfig,
) {
    let lanes = accumulate_weight_batch_4way_checked(
        &[current_weight; 4],
        &[target_value; 4],
        &[activation; 4],
        config.plank_constant,
        config.learning_rate,
        config.maximum_weight_adjustment_scale,
        config.limit_weight_scale,
    )
    .expect("finite weight record");
    fold_weight(signal, &lanes, 0);
}

/// Fold lane `lane` of a packed weight accumulate result (seven values per
/// lane) into `signal`.
pub fn fold_weight(signal: &mut WeightSignal, packed: &[f64], lane: usize) {
    let v = &packed[lane * 7..lane * 7 + 7];
    signal.count += v[0];
    signal.total_positive_activation += v[1];
    signal.total_negative_activation += v[2];
    signal.count_positive += v[3];
    signal.count_negative += v[4];
    signal.total_positive_adjusted_value += v[5];
    signal.total_negative_adjusted_value += v[6];
}
