//! Moved from NEAT-AI `test/restored-backprop/Complex.ts` (original:
//! `test/propagate/Complex.ts`).
//!
//! The fixture is NEAT-AI's `test/data/traced.json` with its traces, `memetic`
//! and `tags` removed (training reads none of them), stored in
//! `tests/fixtures/restored/traced.json`. As in NEAT-AI, its four unknown
//! squash names are read as IDENTITY.

use crate::common::Sample;
use crate::common::{Options, activate, assert_close, creature, export, seeded_random, train};
use serde_json::Value;

const TRACED: &str = include_str!("../fixtures/restored/traced.json");

/// NEAT-AI "restored Complex - backprop preserves outputs within tolerance on
/// complex multi-hidden-layer network".
#[test]
fn preserves_outputs_within_tolerance_on_complex_multi_hidden_layer_network() {
    let mut text = TRACED.to_string();
    for name in ["MEANz", "HYPOTz", "MINIMUMa", "IFz"] {
        text = text.replace(&format!("\"{name}\""), "\"IDENTITY\"");
    }
    let json = creature(serde_json::from_str::<Value>(&text).unwrap());
    let before = export(&json);
    let mut random = seeded_random(100);
    let samples: Vec<Sample> = (0..100)
        .map(|_| {
            let input: Vec<f32> = (0..before.input).map(|_| (random() * 2.0) as f32).collect();
            let output = activate(&before, &input);
            Sample { input, output }
        })
        .collect();

    let trained = train(&json, &samples, Options::epochs(1));

    for (i, s) in samples.iter().enumerate() {
        let actual = activate(&trained, &s.input);
        for (y, (&a, &e)) in actual.iter().zip(&s.output).enumerate() {
            let (a, e) = (f64::from(a), f64::from(e));
            if (a - e).abs() > 0.3 {
                assert_close(a, e, 2.0, &format!("{i}:{y}"));
            }
        }
    }
}
