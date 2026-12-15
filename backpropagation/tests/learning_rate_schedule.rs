//! Learning-rate schedule tests restored from NEAT-AI (Issue #4241).
//!
//! These were TypeScript tests of NEAT-AI's `calculateLearningRate`, deleted
//! with the TypeScript trainer in NEAT-AI 65b1766. NEAT-AI no longer has that
//! function and `trainDir` does not report the rate, so they are restored here,
//! against the Rust schedule that replaced it, rather than in NEAT-AI first.
//! Each test names its original file and test.
//!
//! Changes from the originals, each with its reason:
//! - Tests that set `warmRestartPeriod` (5 or 4) use the fixed period of 10:
//!   the option was removed and NEAT-AI now refuses it (NEAT-AI #4259).
//! - Adaptive error feedback is `(previous, current)` rather than an object.
//! - "warm_restart period is clamped" and "warm_restart with default period"
//!   only checked the removed option's value; their reset-at-10 check is kept
//!   in `warm_restart_resets_at_period_boundary`.

use neat_ai_backpropagation::{BackpropConfig, LearningRateStrategy, calculate_learning_rate};

fn config(strategy: LearningRateStrategy, initial: f64, decay: f64) -> BackpropConfig {
    BackpropConfig {
        learning_rate_strategy: strategy,
        initial_learning_rate: initial,
        learning_rate_decay: decay,
        ..Default::default()
    }
}

fn adaptive() -> BackpropConfig {
    config(LearningRateStrategy::Adaptive, 0.1, 0.95)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, message: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{message}: expected {expected}, got {actual}"
    );
}

fn lr(cfg: &BackpropConfig, iteration: u64) -> f64 {
    calculate_learning_rate(cfg, iteration, None)
}

fn lr_with(cfg: &BackpropConfig, iteration: u64, previous: f64, current: f64) -> f64 {
    calculate_learning_rate(cfg, iteration, Some((previous, current)))
}

// --- fixed (BackPropagation.ts, AdaptiveLearningRate.ts) -------------------

/// BackPropagation.ts: "calculateLearningRate - fixed returns constant rate";
/// AdaptiveLearningRate.ts: "fixed strategy returns constant rate across iterations".
#[test]
fn fixed_returns_constant_rate() {
    let cfg = BackpropConfig {
        learning_rate: 0.05,
        ..Default::default()
    };
    for i in [0, 1, 5, 9, 100] {
        assert_close(lr(&cfg, i), 0.05, 1e-12, "fixed rate");
    }
}

// --- decay (BackPropagation.ts, AdaptiveLearningRate.ts) -------------------

/// BackPropagation.ts: "calculateLearningRate - decay decreases over iterations".
#[test]
fn decay_decreases_over_iterations() {
    let cfg = config(LearningRateStrategy::Decay, 0.1, 0.9);
    let (lr0, lr1, lr10) = (lr(&cfg, 0), lr(&cfg, 1), lr(&cfg, 10));
    assert_close(lr0, 0.1, 1e-10, "iteration 0");
    assert_close(lr1, 0.1 * 0.9, 1e-10, "iteration 1");
    assert_close(lr10, 0.1 * 0.9_f64.powi(10), 1e-10, "iteration 10");
    assert!(lr1 < lr0 && lr10 < lr1, "decay must keep decreasing");
}

/// BackPropagation.ts: "calculateLearningRate - decay monotonically decreases";
/// AdaptiveLearningRate.ts: "decay strategy produces monotonically decreasing rates".
#[test]
fn decay_monotonically_decreases() {
    let cfg = config(LearningRateStrategy::Decay, 0.1, 0.9);
    let mut previous = lr(&cfg, 0);
    assert_close(previous, 0.1, 1e-9, "first rate");
    assert_close(lr(&cfg, 1), 0.09, 1e-9, "second rate");
    for i in 1..=20 {
        let current = lr(&cfg, i);
        assert!(current < previous, "rate at {i} should fall");
        assert!(current > 0.0, "rate should stay positive");
        previous = current;
    }
}

// --- adaptive (AdaptiveVsDecay.ts, ErrorFeedbackLearningRate.ts, BackPropagation.ts)

/// AdaptiveVsDecay.ts: "adaptive decays slower than pure decay at the same iteration".
#[test]
fn adaptive_decays_slower_than_decay() {
    let decay = config(LearningRateStrategy::Decay, 0.1, 0.95);
    let adaptive = adaptive();
    assert_close(lr(&decay, 0), 0.1, 1e-12, "decay at 0");
    assert_close(lr(&adaptive, 0), 0.1, 1e-12, "adaptive at 0");
    assert_close(lr(&decay, 1), 0.1 * 0.95, 1e-9, "decay at 1");
    assert_close(
        lr(&adaptive, 1),
        0.1 * 0.95_f64.sqrt(),
        1e-9,
        "adaptive at 1",
    );
    assert_close(lr(&decay, 5), 0.1 * 0.95_f64.powi(5), 1e-9, "decay at 5");
    assert_close(
        lr(&adaptive, 5),
        0.1 * 0.95_f64.sqrt().powi(5),
        1e-9,
        "adaptive at 5",
    );
}

/// ErrorFeedbackLearningRate.ts: "adaptive without error feedback falls back to decay-based rate";
/// BackPropagation.ts: "calculateLearningRate - adaptive without feedback uses base rate".
#[test]
fn adaptive_without_feedback_uses_decay_based_rate() {
    let cfg = adaptive();
    assert_close(lr(&cfg, 0), 0.1, 1e-10, "iteration 0");
    assert_close(
        lr(&cfg, 5),
        0.1 * 0.95_f64.sqrt().powi(5),
        1e-9,
        "iteration 5",
    );
}

/// ErrorFeedbackLearningRate.ts: "adaptive rate increases when error stagnates".
#[test]
fn adaptive_rate_increases_when_error_stagnates() {
    let cfg = adaptive();
    let stagnant = lr_with(&cfg, 5, 0.5, 0.499);
    let improving = lr_with(&cfg, 5, 0.5, 0.3);
    assert!(
        stagnant > improving,
        "stagnant {stagnant} should exceed improving {improving}"
    );
}

/// ErrorFeedbackLearningRate.ts: "adaptive rate decreases when error increases".
#[test]
fn adaptive_rate_decreases_when_error_increases() {
    let cfg = adaptive();
    let worse = lr_with(&cfg, 5, 0.3, 0.5);
    let better = lr_with(&cfg, 5, 0.5, 0.3);
    assert!(
        worse < better,
        "worsening {worse} should be below improving {better}"
    );
}

/// ErrorFeedbackLearningRate.ts: "fixed and decay strategies ignore error feedback".
#[test]
fn fixed_and_decay_ignore_error_feedback() {
    let fixed = BackpropConfig {
        learning_rate: 0.05,
        ..Default::default()
    };
    assert_close(lr_with(&fixed, 5, 0.5, 0.3), lr(&fixed, 5), 1e-12, "fixed");
    let decay = config(LearningRateStrategy::Decay, 0.1, 0.95);
    assert_close(lr_with(&decay, 5, 0.5, 0.3), lr(&decay, 5), 1e-12, "decay");
}

/// ErrorFeedbackLearningRate.ts: "adaptive rate is bounded: stagnation boosts above base, worsening reduces below base".
#[test]
fn adaptive_rate_is_bounded() {
    let cfg = adaptive();
    let base = lr(&cfg, 5);
    let stagnation = lr_with(&cfg, 5, 0.5, 0.499_999_9);
    let worse = lr_with(&cfg, 5, 0.1, 0.9);
    assert!(
        stagnation > base,
        "stagnation {stagnation} should exceed base {base}"
    );
    assert!(
        worse < base,
        "worsening {worse} should be below base {base}"
    );
    assert!(stagnation > 0.0 && stagnation.is_finite());
    assert!(worse > 0.0 && worse.is_finite());
}

/// BackPropagation.ts: "calculateLearningRate - adaptive boosts when error improves".
#[test]
fn adaptive_boosts_when_error_improves() {
    let cfg = adaptive();
    assert!(lr_with(&cfg, 0, 1.0, 0.5) > lr(&cfg, 0));
}

/// BackPropagation.ts: "calculateLearningRate - adaptive reduces when error worsens".
#[test]
fn adaptive_reduces_when_error_worsens() {
    let cfg = adaptive();
    assert!(lr_with(&cfg, 0, 1.0, 2.0) < lr(&cfg, 0));
}

/// BackPropagation.ts: "calculateLearningRate - adaptive stagnation boost escapes plateau".
#[test]
fn adaptive_stagnation_boost_escapes_plateau() {
    let cfg = adaptive();
    let improve = lr_with(&cfg, 0, 1.0, 0.5);
    let stagnant = lr_with(&cfg, 0, 1.0, 0.97);
    let worsen = lr_with(&cfg, 0, 1.0, 2.0);
    assert!(
        stagnant > improve,
        "plateau {stagnant} should beat improving {improve}"
    );
    assert!(
        improve > worsen,
        "improving {improve} should beat worsening {worsen}"
    );
}

/// BackPropagation.ts: "calculateLearningRate - adaptive ignores non-finite feedback".
#[test]
fn adaptive_ignores_non_finite_feedback() {
    let cfg = adaptive();
    assert_close(lr_with(&cfg, 0, f64::NAN, 0.5), 0.1, 1e-9, "NaN previous");
    assert_close(lr_with(&cfg, 0, 0.5, f64::NAN), 0.1, 1e-9, "NaN current");
}

/// BackPropagation.ts: "calculateLearningRate - adaptive ignores zero previousError".
#[test]
fn adaptive_ignores_zero_previous_error() {
    assert_close(
        lr_with(&adaptive(), 0, 0.0, 0.5),
        0.1,
        1e-9,
        "zero previous",
    );
}

// --- warm restart (LearningRateScheduling.ts, BackPropagation.ts) ----------

const PERIOD: u64 = 10;

/// LearningRateScheduling.ts: "warm_restart decays then resets" (period 5 → 10).
#[test]
fn warm_restart_decays_then_resets() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.5);
    let lr0 = lr(&cfg, 0);
    assert_close(lr0, 0.1, 1e-9, "start of first period");
    assert!(lr0 > lr(&cfg, 2), "should decay within the period");
    let restart = lr(&cfg, PERIOD);
    assert_close(restart, 0.1, 1e-9, "should reset at the period boundary");
    assert!(
        restart > lr(&cfg, PERIOD + 2),
        "should decay again after restart"
    );
}

/// BackPropagation.ts: "calculateLearningRate - warm_restart resets at period boundary";
/// LearningRateScheduling.ts: "warm_restart with default period".
#[test]
fn warm_restart_resets_at_period_boundary() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.9);
    assert_close(lr(&cfg, 0), lr(&cfg, PERIOD), 1e-10, "reset at 10");
}

/// BackPropagation.ts: "calculateLearningRate - warm_restart mid-period has lower rate".
#[test]
fn warm_restart_mid_period_has_lower_rate() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.9);
    assert!(lr(&cfg, 5) < lr(&cfg, 0));
}

/// LearningRateScheduling.ts: "warm_restart rate stays positive" (period 5 → 10).
#[test]
fn warm_restart_rate_stays_positive() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.1);
    for i in 0..30 {
        let rate = lr(&cfg, i);
        assert!(rate > 0.0, "rate at {i} should be positive, got {rate}");
        assert!(
            rate <= 0.1,
            "rate at {i} should not exceed the initial rate, got {rate}"
        );
    }
}

/// LearningRateScheduling.ts: "warm_restart uses cosine annealing schedule".
#[test]
fn warm_restart_uses_cosine_annealing_schedule() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.5);
    let lr_max = 0.1;
    let lr_min = lr_max * 0.5_f64.powi(10);
    let cosine = |position: f64| {
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * position / 10.0).cos())
    };
    assert_close(lr(&cfg, 0), cosine(0.0), 1e-9, "start");
    assert_close(lr(&cfg, 0), lr_max, 1e-9, "start equals the maximum");
    assert_close(lr(&cfg, 5), cosine(5.0), 1e-9, "mid-period");
    let drop_first = lr(&cfg, 0) - lr(&cfg, 1);
    let drop_last = lr(&cfg, 8) - lr(&cfg, 9);
    assert!(
        drop_last > drop_first,
        "cosine should fall slowly at first and faster near the end"
    );
}

/// LearningRateScheduling.ts: "warm_restart cosine reaches minimum at end of period" (period 4 → 10).
#[test]
fn warm_restart_cosine_falls_through_period_and_resets() {
    let cfg = config(LearningRateStrategy::WarmRestart, 0.1, 0.5);
    assert_close(lr(&cfg, 0), 0.1, 1e-9, "start");
    assert!(
        lr(&cfg, 0) > lr(&cfg, PERIOD - 1),
        "should fall through the period"
    );
    assert_close(lr(&cfg, PERIOD), 0.1, 1e-9, "should reset at the boundary");
}
