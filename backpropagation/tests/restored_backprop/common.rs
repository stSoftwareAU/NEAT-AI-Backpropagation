//! Shared helpers for the back-propagation tests moved from NEAT-AI
//! (NEAT-AI #4241, step 2 of the two-step move).
//!
//! NEAT-AI restored these tests against this trainer in
//! `test/restored-backprop/` (NEAT-AI #4275), driving its public `trainDir`.
//! Here they drive [`train_from_json`], the same entry point `trainDir`
//! calls, with the request `trainDir` builds for the same options
//! (NEAT-AI `src/architecture/training/RustTrainDirBridge.ts`), so each test
//! checks the same thing it checked there.

use neat_ai_backpropagation::ffi::{TrainAbiResponse, train_from_json};
use neat_core::{CreatureExport, compile_creature, parse_creature_json, parse_synapse_type};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

/// One training record.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Observation values.
    pub input: Vec<f32>,
    /// Target values.
    pub output: Vec<f32>,
}

/// A record from `f64` values, narrowed to the `f32` the corpus stores.
pub fn sample(input: &[f64], output: &[f64]) -> Sample {
    Sample {
        input: input.iter().map(|&v| v as f32).collect(),
        output: output.iter().map(|&v| v as f32).collect(),
    }
}

/// The `TrainOptions` a restored NEAT-AI test passed to `trainDir`.
///
/// Every restored test also trained with `disableRandomSamples: true`,
/// `trainingSampleRate: 1` and `targetError: 0` (NEAT-AI's `DETERMINISTIC`),
/// so those are fixed here rather than options.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// `iterations`: epochs to run.
    pub epochs: u64,
    /// `learningRate`, or `None` for NEAT-AI's default.
    pub learning_rate: Option<f64>,
    /// `maximumWeightAdjustmentScale`, or `None` for NEAT-AI's default.
    pub max_weight: Option<f64>,
    /// `maximumBiasAdjustmentScale`, or `None` for NEAT-AI's default.
    pub max_bias: Option<f64>,
}

impl Options {
    /// `{ iterations: epochs }` and nothing else.
    pub const fn epochs(epochs: u64) -> Self {
        Self {
            epochs,
            learning_rate: None,
            max_weight: None,
            max_bias: None,
        }
    }

    /// Add `learningRate`.
    pub const fn learning_rate(self, learning_rate: f64) -> Self {
        Self {
            learning_rate: Some(learning_rate),
            ..self
        }
    }

    /// Add `maximumWeightAdjustmentScale` and `maximumBiasAdjustmentScale`.
    pub const fn scales(self, weight: f64, bias: f64) -> Self {
        Self {
            max_weight: Some(weight),
            max_bias: Some(bias),
            ..self
        }
    }
}

/// The train request `trainDir` sends for `options`.
///
/// NEAT-AI's `createBackPropagationConfig` clamps the learning rate to
/// `[0.001, 1]` (default 0.01) and each adjustment scale to `>= 0` (default
/// 1). With no `learningRate` and no strategy it draws a random strategy; the
/// strategies differ only from the second epoch on, and every restored test
/// that leaves both unset runs one epoch (the one longer run pins `fixed`),
/// so `fixed` is sent. `disableRandomSamples` makes `trainDir` send seed 1 and
/// no record cap. The restored helper set `NEAT_AI_BACKPROP_STEP_SCALE=1`,
/// which `trainDir` forwards as `stepScale`, because the TypeScript trainer
/// applied each update whole; that is the `stepScale` field here.
fn request(creature: &Value, data: &Path, out: &Path, options: Options) -> Value {
    json!({
        "creatureJson": creature.to_string(),
        "trainingData": data,
        "outputDir": out,
        "epochs": options.epochs,
        "maxRecords": null,
        "seed": 1,
        "variational": {"mode": "ordinary"},
        "disableRandomSamples": true,
        "learningRate": options.learning_rate.unwrap_or(0.01).clamp(0.001, 1.0),
        "learningRateStrategy": "fixed",
        "learningRateDecay": 0.95,
        "normaliseGradients": false,
        "maximumBiasAdjustmentScale": options.max_bias.unwrap_or(1.0).max(0.0),
        "maximumWeightAdjustmentScale": options.max_weight.unwrap_or(1.0).max(0.0),
        "stepScale": 1.0,
        "traceStore": null,
        "cost": "MSE",
        "targetError": 0.0,
    })
}

/// A forward-only creature from JSON, with its synapses in wire order.
///
/// Mirrors NEAT-AI's `creatureFrom`: the trainer refuses recurrent creatures,
/// so every test trains forward-only, and `Creature.fromJSON` sorts the
/// synapses by `(from index, to index, type)` before `trainDir` sends the
/// creature, so this does too. Several NEAT-AI fixtures list them unsorted.
pub fn creature(mut json: Value) -> Value {
    json["forwardOnly"] = json!(true);
    let inputs = json["input"].as_u64().expect("input count") as usize;
    let mut index: HashMap<String, usize> =
        (0..inputs).map(|i| (format!("input-{i}"), i)).collect();
    for (i, neuron) in json["neurons"]
        .as_array()
        .expect("neurons")
        .iter()
        .enumerate()
    {
        index.insert(
            neuron["uuid"].as_str().expect("uuid").to_string(),
            inputs + i,
        );
    }
    let at = |uuid: &Value| {
        uuid.as_str()
            .and_then(|u| index.get(u))
            .copied()
            .unwrap_or(usize::MAX)
    };
    if let Some(synapses) = json["synapses"].as_array_mut() {
        synapses.sort_by_key(|s| {
            (
                at(&s["fromUUID"]),
                at(&s["toUUID"]),
                parse_synapse_type(s["type"].as_str()) as u8,
            )
        });
    }
    json
}

/// Train `creature` on `samples` (MSE) and return the trained creature.
///
/// Panics if the trainer refuses the request, as `trainDir` would throw.
pub fn train(creature: &Value, samples: &[Sample], options: Options) -> CreatureExport {
    let dir = tempdir().unwrap();
    let data = write_corpus(dir.path(), samples);
    let req = request(creature, &data, &dir.path().join("out"), options);
    let payload = train_from_json(&req.to_string()).expect("train");
    let response: TrainAbiResponse = serde_json::from_str(&payload).unwrap();
    parse_creature_json(&response.best_creature_json).expect("trained creature")
}

/// Write `samples` as a `trainDir` corpus (`data/0.bin`, little-endian `f32`
/// input then output per record) under `dir` and return the corpus directory.
pub fn write_corpus(dir: &Path, samples: &[Sample]) -> PathBuf {
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let mut file = fs::File::create(data.join("0.bin")).unwrap();
    for s in samples {
        for v in s.input.iter().chain(&s.output) {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    data
}

/// Parse a creature [`Value`] into core's export.
pub fn export(creature: &Value) -> CreatureExport {
    parse_creature_json(&creature.to_string()).expect("creature JSON")
}

/// Activate `creature` on one observation (NEAT-AI `creature.activate`).
pub fn activate(creature: &CreatureExport, input: &[f32]) -> Vec<f32> {
    let mut network = compile_creature(creature).expect("compile");
    network.activate(input, creature.output)
}

/// Mean squared error of `creature` over `samples`.
pub fn mse(creature: &CreatureExport, samples: &[Sample]) -> f64 {
    let mut total = 0.0;
    let mut count = 0.0;
    for s in samples {
        let out = activate(creature, &s.input);
        for (a, t) in out.iter().zip(&s.output) {
            let d = f64::from(*a) - f64::from(*t);
            total += d * d;
            count += 1.0;
        }
    }
    total / count
}

/// The weight of the synapse `from → to`.
pub fn weight_of(creature: &CreatureExport, from: &str, to: &str) -> f64 {
    creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap_or_else(|| panic!("no synapse {from} → {to}"))
        .weight
}

/// The bias of neuron `uuid`.
pub fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap_or_else(|| panic!("no neuron {uuid}"))
        .bias
}

/// True when every weight and bias is finite.
pub fn all_finite(creature: &CreatureExport) -> bool {
    creature.neurons.iter().all(|n| n.bias.is_finite())
        && creature.synapses.iter().all(|s| s.weight.is_finite())
}

/// NEAT-AI's `seededRandom`: deterministic numbers in `[-1, 1)` (mulberry32).
pub fn seeded_random(seed: u32) -> impl FnMut() -> f64 {
    let mut a = seed;
    move || {
        a = a.wrapping_add(0x6D2B_79F5);
        let mut t = a;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0 * 2.0 - 1.0
    }
}

/// `|a − b| <= tolerance`, with both values in the message.
pub fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} is not within {tolerance} of {expected}"
    );
}
