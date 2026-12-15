//! Moved from NEAT-AI `test/restored-backprop/BackpropConvergence.ts`
//! (original: `test/propagate/BackpropConvergence.ts`).
//!
//! For each standard squash, a 1 → hidden → 1 creature trains on 200 copies of
//! one record (input 0.5, target 0.3) for one epoch at learning rate 1, and the
//! output must move closer to the target (or end within 0.1) and stay finite.
//! One Rust test per squash, named after it, as NEAT-AI had one per squash.

use crate::common::{Options, activate, creature, export, sample, train};
use serde_json::json;

const INPUT: f64 = 0.5;
const TARGET: f64 = 0.3;

/// NEAT-AI "restored Backprop convergence: {squash}".
fn converges(squash: &str) {
    let json = creature(json!({
        "input": 1, "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "hidden-0", "squash": squash, "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "hidden-0", "weight": 0.5},
            {"fromUUID": "hidden-0", "toUUID": "output-0", "weight": 0.5},
        ],
    }));
    let input = [INPUT as f32];
    let initial_error = (f64::from(activate(&export(&json), &input)[0]) - TARGET).abs();
    // If the network already produces the target, that's fine.
    if initial_error < 0.01 {
        return;
    }
    let samples = vec![sample(&[INPUT], &[TARGET]); 200];
    let trained = train(&json, &samples, Options::epochs(1).learning_rate(1.0));
    let final_output = f64::from(activate(&trained, &input)[0]);
    let final_error = (final_output - TARGET).abs();
    assert!(
        final_output.is_finite(),
        "{squash}: output must be finite, got {final_output}"
    );
    assert!(
        final_error < initial_error || final_error < 0.1,
        "{squash}: backpropagation did not converge: error {initial_error:.4} -> {final_error:.4}"
    );
}

macro_rules! squash_tests {
    ($($name:ident => $squash:literal),* $(,)?) => {
        $(
            #[doc = concat!("NEAT-AI \"restored Backprop convergence: ", $squash, "\".")]
            #[test]
            fn $name() {
                converges($squash);
            }
        )*
    };
}

// All standard (non-aggregate, non-deprecated) squash names, as the original
// listed them. Aggregate squashes (IF, MAXIMUM, MINIMUM) need several inputs
// per neuron and are tested elsewhere.
squash_tests! {
    absolute => "ABSOLUTE",
    arc_tan => "ArcTan",
    bent_identity => "BENT_IDENTITY",
    bipolar => "BIPOLAR",
    bipolar_sigmoid => "BIPOLAR_SIGMOID",
    complement => "COMPLEMENT",
    cosine => "Cosine",
    cube => "Cube",
    elu => "ELU",
    exponential => "Exponential",
    gaussian => "GAUSSIAN",
    gelu => "GELU",
    hard_tanh => "HARD_TANH",
    identity => "IDENTITY",
    isru => "ISRU",
    leaky_relu => "LeakyReLU",
    logistic => "LOGISTIC",
    log_sigmoid => "LogSigmoid",
    mish => "Mish",
    relu => "ReLU",
    relu6 => "ReLU6",
    selu => "SELU",
    sine => "SINE",
    softsign => "SOFTSIGN",
    softplus => "Softplus",
    sqrt => "SQRT",
    square => "SQUARE",
    step => "STEP",
    std_inverse => "StdInverse",
    swish => "Swish",
    tan => "TAN",
    tanh => "TANH",
}
