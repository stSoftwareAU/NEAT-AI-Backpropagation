//! NEAT-AI #4241: `trainDir`'s `targetError` early stop, ported from the
//! TypeScript training loop.
//!
//! The TypeScript loop ran at least one iteration and stopped as soon as the
//! best error reached `targetError`. The Rust trainer keeps those semantics:
//! the check runs after each epoch, against the best error measured with the
//! caller's cost. An unset target, or one never reached, runs every epoch.

use neat_ai_backpropagation::ffi::{TrainAbiResponse, capabilities_json, train_from_json};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::{TempDir, tempdir};

/// `input-0 → o1`, IDENTITY with weight 1, learning `y = 0.5x + 0.25`.
const PASS_THROUGH: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
  "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
}"#;

const EPOCHS: u64 = 5;

fn corpus() -> (TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let mut file = fs::File::create(data.join("0.bin")).unwrap();
    for i in 0..32 {
        let x = (i as f32) / 32.0 * 2.0 - 1.0;
        file.write_all(&x.to_le_bytes()).unwrap();
        file.write_all(&(0.5 * x + 0.25).to_le_bytes()).unwrap();
    }
    (dir, data)
}

/// A request whose every epoch is kept (`acceptAlways`), so only the target
/// error, never a rejected epoch, can end the run early.
fn request(data: &Path, out_dir: &Path) -> Value {
    json!({
        "creatureJson": PASS_THROUGH,
        "trainingData": data,
        "outputDir": out_dir,
        "epochs": EPOCHS,
        "seed": 7,
        "variational": {"mode": "ordinary"},
        "learningRate": 0.1,
        "acceptAlways": true,
    })
}

fn train(request: &Value) -> Result<TrainAbiResponse, String> {
    train_from_json(&request.to_string()).map(|payload| serde_json::from_str(&payload).unwrap())
}

#[test]
fn without_a_target_error_every_epoch_runs() {
    let (dir, data) = corpus();
    let response = train(&request(&data, &dir.path().join("out"))).expect("run");
    assert_eq!(response.completed_epochs, EPOCHS);
}

#[test]
fn a_reached_target_error_stops_after_the_first_epoch() {
    let (dir, data) = corpus();
    let mut req = request(&data, &dir.path().join("out"));
    req["targetError"] = json!(10.0);
    let response = train(&req).expect("run");
    assert_eq!(
        response.completed_epochs, 1,
        "a loose target is met by the first epoch, which still runs"
    );
    let best = response.best_mse.expect("a full measure");
    assert!(best <= 10.0, "best error {best} must meet the target");
}

#[test]
fn an_unreached_target_error_runs_every_epoch() {
    let (dir, data) = corpus();
    let mut req = request(&data, &dir.path().join("out"));
    req["targetError"] = json!(0.0);
    let response = train(&req).expect("run");
    assert_eq!(response.completed_epochs, EPOCHS);
}

#[test]
fn a_negative_target_error_is_refused() {
    let (dir, data) = corpus();
    let mut req = request(&data, &dir.path().join("out"));
    req["targetError"] = json!(-0.5);
    let err = train(&req).expect_err("a negative target error must be refused");
    assert!(
        err.contains("targetError"),
        "the error names the field: {err}"
    );
}

#[test]
fn the_capability_probe_advertises_target_error() {
    let probe: Value = serde_json::from_str(&capabilities_json()).unwrap();
    let capability = &probe["capabilities"]["targetError"];
    assert_eq!(capability["version"], json!(1));
    assert_eq!(capability["requestField"], json!("targetError"));
    assert_eq!(capability["cliFlag"], json!("--target-error"));
}
