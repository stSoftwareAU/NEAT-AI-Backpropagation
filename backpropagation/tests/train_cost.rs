//! NEAT-AI #4241: the trainer measures its error with the caller's cost.
//!
//! Callers train with MSE, MAE or RMSE. The cost picks the error that
//! decides the baseline, every candidate and the best epoch; the gradient stays
//! plain target − activation, as it was in the TypeScript trainer.

use neat_ai_backpropagation::TrainCost;
use neat_ai_backpropagation::ffi::{TRAIN_RESULT_FILE, TrainAbiResponse, train_from_json};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::{TempDir, tempdir};

/// `input-0 → o1`, IDENTITY with weight 1: the output equals the input.
const PASS_THROUGH: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
  "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
}"#;

/// A corpus of records, each written as its inputs followed by its targets.
fn corpus(records: &[&[f32]]) -> (TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let mut file = fs::File::create(data.join("0.bin")).unwrap();
    for record in records {
        for value in *record {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    (dir, data)
}

/// A request that measures the baseline only: no epoch can move the weights.
fn measure_only(creature: &str, data: &Path, out_dir: &Path, records: u64) -> Value {
    json!({
        "creatureJson": creature,
        "trainingData": data,
        "outputDir": out_dir,
        "epochs": 0,
        "maxRecords": records,
        "disableRandomSamples": true,
        "seed": 7,
        "variational": {"mode": "ordinary"},
    })
}

fn train(request: &Value) -> Result<TrainAbiResponse, String> {
    train_from_json(&request.to_string()).map(|payload| serde_json::from_str(&payload).unwrap())
}

/// Two one-output records, off by 1 and by 3: MSE 5, MAE 2, RMSE √5.
///
/// RMSE is the square root of the mean squared error over the records, the
/// scorer's definition — not the mean of per-record RMSEs (that would be 2).
#[test]
fn each_cost_measures_the_same_records_its_own_way() {
    let (dir, data) = corpus(&[&[1.0, 2.0], &[1.0, 4.0]]);
    let expected = [
        (None, TrainCost::Mse, 5.0),
        (Some("MSE"), TrainCost::Mse, 5.0),
        (Some("MAE"), TrainCost::Mae, 2.0),
        (Some("RMSE"), TrainCost::Rmse, 5.0f64.sqrt()),
    ];
    for (name, cost, error) in expected {
        let out_dir = dir.path().join(format!("out-{cost}"));
        let mut req = measure_only(PASS_THROUGH, &data, &out_dir, 2);
        if let Some(name) = name {
            req["cost"] = json!(name);
        }
        let response = train(&req).unwrap_or_else(|e| panic!("{cost}: {e}"));
        assert_eq!(response.cost, cost, "the response names the cost it used");
        let baseline = response.baseline_mse.expect("a full measure");
        assert!(
            (baseline - error).abs() < 1e-9,
            "{cost}: baseline {baseline}, expected {error}"
        );
    }
}

/// A cost that is not MSE still trains: an accepted epoch lowers that cost.
#[test]
fn mae_training_lowers_the_mae() {
    let (dir, data) = corpus(&[&[1.0, 2.0]]);
    let out_dir = dir.path().join("out");
    let mut req = measure_only(PASS_THROUGH, &data, &out_dir, 1);
    req["cost"] = json!("MAE");
    req["epochs"] = json!(4);
    req["learningRate"] = json!(0.5);

    let response = train(&req).expect("MAE run");
    let baseline = response.baseline_mse.expect("a full measure");
    let best = response.best_mse.expect("a full measure");
    assert!((baseline - 1.0).abs() < 1e-9, "baseline MAE {baseline}");
    assert!(response.accepted_epochs > 0, "no epoch was accepted");
    assert!(
        best < baseline,
        "best MAE {best} did not fall below {baseline}"
    );
}

/// Scorer-guided acceptance judges with the scorer's own cost, so asking for
/// another cost there is a contradiction the trainer refuses.
#[test]
fn scorer_acceptance_refuses_a_cost_other_than_mse() {
    let (dir, data) = corpus(&[&[1.0, 2.0]]);
    let out_dir = dir.path().join("out");
    let mut req = measure_only(PASS_THROUGH, &data, &out_dir, 1);
    req["cost"] = json!("MAE");
    req["acceptance"] = json!("scorer");

    let err = train(&req).expect_err("MAE under scorer acceptance must be refused");
    assert!(
        err.contains("cost MAE only applies to plain acceptance"),
        "unexpected error: {err}"
    );
}

/// An unknown cost name is a bad request, never a silent fall back to MSE.
#[test]
fn an_unknown_cost_is_refused() {
    let (dir, data) = corpus(&[&[1.0, 2.0]]);
    let out_dir = dir.path().join("out");
    // CostFX was a cost here until GRQ moved FX to a weighted MSE.
    for name in ["HINGE", "mae", "CostFX"] {
        let mut req = measure_only(PASS_THROUGH, &data, &out_dir, 1);
        req["cost"] = json!(name);
        let err = train(&req).expect_err("an unknown cost must be refused");
        assert!(
            err.starts_with("invalid train request JSON"),
            "{name}: unexpected error: {err}"
        );
    }
}

/// The CLI takes the same cost names as the ABI and reports the cost it used.
#[test]
fn the_cli_trains_with_the_cost_it_is_given() {
    let (dir, data) = corpus(&[&[1.0, 4.0]]);
    let creature = dir.path().join("creature.json");
    fs::write(&creature, PASS_THROUGH).unwrap();
    let out_dir = dir.path().join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_neat_ai_backpropagation"))
        .arg("train")
        .arg(&creature)
        .arg(&data)
        .args([
            "--epochs",
            "0",
            "--seed",
            "7",
            "--cost",
            "RMSE",
            "--variational-mode",
            "ordinary",
            "--output-dir",
        ])
        .arg(&out_dir)
        .output()
        .expect("run the CLI binary");
    assert!(
        output.status.success(),
        "train failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: TrainAbiResponse =
        serde_json::from_str(&fs::read_to_string(out_dir.join(TRAIN_RESULT_FILE)).unwrap())
            .unwrap();
    assert_eq!(response.cost, TrainCost::Rmse);
    let baseline = response.baseline_mse.expect("a full measure");
    assert!((baseline - 3.0).abs() < 1e-9, "baseline RMSE {baseline}");
}
