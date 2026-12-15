//! Moved from NEAT-AI `test/restored-backprop/LearningRateScheduling.ts`
//! (original: `test/propagate/LearningRateScheduling.ts`).
//!
//! The NEAT-AI tests checked `createBackPropagationConfig`, the TypeScript
//! function that turns `trainDir` options into a configuration. Here the same
//! job is done by [`TrainAbiRequest`], the request `trainDir` sends, so the
//! tests check what it reads. The warm-restart schedule tests that step 1 did
//! not restore are already in `tests/learning_rate_schedule.rs` (#239).
//!
//! Changes, each with its reason:
//! - "default is consistent across calls" asked that the default rate stay
//!   0.01 however many times the TypeScript config was built, because each
//!   build drew a random strategy. The request draws nothing, so the port
//!   checks the thing that could vary: the default rate is 0.01 whichever
//!   strategy the request names.
//!
//! NOT moved, with its reason:
//! - "warm_restart included in random strategy pool" checks the random
//!   strategy that NEAT-AI's `createBackPropagationConfig` draws when no
//!   strategy is given. That draw is TypeScript and stays in NEAT-AI; the
//!   request has no random pool (an absent strategy means `fixed`), so there is
//!   nothing here to test.

use neat_ai_backpropagation::ffi::{AbiLearningRateStrategy, TrainAbiRequest};
use serde_json::{Value, json};

fn request(extra: Value) -> TrainAbiRequest {
    let mut body = json!({"creatureJson": "{}", "trainingData": "data", "outputDir": "out"});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

const STRATEGIES: [(&str, AbiLearningRateStrategy); 4] = [
    ("fixed", AbiLearningRateStrategy::Fixed),
    ("decay", AbiLearningRateStrategy::Decay),
    ("adaptive", AbiLearningRateStrategy::Adaptive),
    ("warmRestart", AbiLearningRateStrategy::WarmRestart),
];

/// NEAT-AI "restored LearningRateScheduling - default learning rate is 0.01".
#[test]
fn default_learning_rate_is_0_01() {
    assert!((request(json!({})).learning_rate - 0.01).abs() < 1e-9);
}

/// NEAT-AI "restored LearningRateScheduling - default is consistent across
/// calls" (changed: see the module header).
#[test]
fn default_is_consistent_across_strategies() {
    for (name, _) in STRATEGIES {
        let rate = request(json!({"learningRateStrategy": name})).learning_rate;
        assert!((rate - 0.01).abs() < 1e-9, "{name}: {rate}");
    }
}

/// NEAT-AI "restored LearningRateScheduling - explicit learningRate still
/// respected".
#[test]
fn explicit_learning_rate_still_respected() {
    let rate = request(json!({"learningRate": 0.05})).learning_rate;
    assert!((rate - 0.05).abs() < 1e-9);
}

/// NEAT-AI "restored LearningRateScheduling - warm_restart is a valid
/// strategy". On the wire it is spelt `warmRestart`, as NEAT-AI's bridge sends
/// it.
#[test]
fn warm_restart_is_a_valid_strategy() {
    let request = request(json!({
        "learningRateStrategy": "warmRestart",
        "learningRate": 0.1,
        "learningRateDecay": 0.9,
    }));
    assert_eq!(
        request.learning_rate_strategy,
        AbiLearningRateStrategy::WarmRestart
    );
}

/// NEAT-AI "restored LearningRateScheduling - explicit strategy overrides
/// default".
#[test]
fn explicit_strategy_overrides_default() {
    for (name, strategy) in STRATEGIES {
        let request = request(json!({"learningRateStrategy": name}));
        assert_eq!(request.learning_rate_strategy, strategy, "{name}");
    }
}
