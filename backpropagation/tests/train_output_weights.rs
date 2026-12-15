//! Per-output weights: a multi-output creature (one output per forecast
//! horizon, each on its own scale) is judged *and* trained with a weighted MSE,
//! each output's squared error multiplied by its weight, mean over outputs.
//! Every weight `1.0` is plain MSE, bit for bit.

use neat_ai_backpropagation::TrainCost;
use neat_ai_backpropagation::ffi::{TRAIN_RESULT_FILE, TrainAbiResponse, train_from_json};
use neat_core::{compile_creature, parse_creature_json, weighted_mse_record};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::{TempDir, tempdir};

/// Two inputs passed straight through to two IDENTITY outputs.
const TWO_PASS_THROUGH: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":2,
  "neurons":[
    {"type":"output","uuid":"o0","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"fromUUID":"input-0","toUUID":"o0","weight":1.0},
    {"fromUUID":"input-1","toUUID":"o1","weight":1.0}
  ]
}"#;

/// One input feeding a shared hidden neuron that feeds both outputs, so the
/// outputs compete for the hidden neuron's bias and weight.
const SHARED_HIDDEN: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":2,
  "neurons":[
    {"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"o0","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"fromUUID":"input-0","toUUID":"h","weight":1.0},
    {"fromUUID":"h","toUUID":"o0","weight":1.0},
    {"fromUUID":"h","toUUID":"o1","weight":1.0}
  ]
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
    })
}

fn train(request: &Value) -> Result<TrainAbiResponse, String> {
    train_from_json(&request.to_string()).map(|payload| serde_json::from_str(&payload).unwrap())
}

fn journal_header(response: &TrainAbiResponse) -> Value {
    let journal = fs::read_to_string(&response.journal_path).unwrap();
    serde_json::from_str(journal.lines().next().unwrap()).unwrap()
}

/// The baseline is neat-core's weighted MSE, averaged over the records, and
/// RMSE is its square root. The weights are echoed beside the cost.
#[test]
fn weights_judge_with_cores_weighted_mse() {
    let records: [[f32; 4]; 2] = [[0.1, 2.0, 0.3, -1.0], [0.5, -0.5, 0.2, 1.5]];
    let refs: Vec<&[f32]> = records.iter().map(|r| &r[..]).collect();
    let (dir, data) = corpus(&refs);
    let weights = [4.0f32, 0.25];
    let expected_mse = records
        .iter()
        .map(|r| weighted_mse_record(&r[2..], &r[..2], &weights))
        .sum::<f64>()
        / records.len() as f64;
    assert!(expected_mse > 0.0);

    for (cost, expected) in [
        (TrainCost::Mse, expected_mse),
        (TrainCost::Rmse, expected_mse.sqrt()),
    ] {
        let out_dir = dir.path().join(format!("out-{cost}"));
        let mut req = measure_only(TWO_PASS_THROUGH, &data, &out_dir, 2);
        req["cost"] = json!(cost.as_str());
        req["outputWeights"] = json!(weights);
        let response = train(&req).unwrap_or_else(|e| panic!("{cost}: {e}"));
        let baseline = response.baseline_mse.expect("a full measure");
        assert!(
            (baseline - expected).abs() <= 1e-12 * expected.max(1.0),
            "{cost}: baseline {baseline}, weighted {expected}"
        );
        assert_eq!(response.cost, cost);
        assert_eq!(response.output_weights.as_deref(), Some(&weights[..]));
        let header = journal_header(&response);
        assert_eq!(header["cost"], json!(cost.as_str()));
        assert_eq!(header["outputWeights"], json!(weights));
    }
}

/// An unweighted run echoes no weights, in the response or the journal.
#[test]
fn an_unweighted_run_echoes_no_weights() {
    let (dir, data) = corpus(&[&[0.1, 2.0, 0.3, -1.0]]);
    let out_dir = dir.path().join("out");
    let response = train(&measure_only(TWO_PASS_THROUGH, &data, &out_dir, 1)).unwrap();
    assert_eq!(response.output_weights, None);
    let raw: Value = serde_json::from_str(
        &train_from_json(&measure_only(TWO_PASS_THROUGH, &data, &out_dir, 1).to_string()).unwrap(),
    )
    .unwrap();
    assert!(raw.get("outputWeights").is_none(), "{raw}");
    assert!(journal_header(&response).get("outputWeights").is_none());
}

/// A short training run on the shared-hidden creature.
fn train_shared_hidden(
    dir: &Path,
    data: &Path,
    label: &str,
    weights: Option<&[f32]>,
) -> TrainAbiResponse {
    let out_dir = dir.join(format!("out-{label}"));
    let mut req = measure_only(SHARED_HIDDEN, data, &out_dir, 4);
    req["epochs"] = json!(1);
    req["learningRate"] = json!(0.5);
    req["stepScale"] = json!(0.05);
    if let Some(weights) = weights {
        req["outputWeights"] = json!(weights);
    }
    train(&req).unwrap_or_else(|e| panic!("{label}: {e}"))
}

/// Output 0 is far off its target and output 1 a little off the other way.
fn shared_hidden_corpus() -> (TempDir, PathBuf) {
    corpus(&[
        &[1.0, 3.0, 0.5],
        &[0.5, 2.0, 0.0],
        &[2.0, 5.0, 1.5],
        &[1.5, 4.0, 1.0],
    ])
}

/// Every weight `1.0` trains exactly as no weights at all: same figures, same
/// creature, byte for byte.
#[test]
fn unit_weights_train_exactly_as_no_weights() {
    let (dir, data) = shared_hidden_corpus();
    let plain = train_shared_hidden(dir.path(), &data, "plain", None);
    let unit = train_shared_hidden(dir.path(), &data, "unit", Some(&[1.0, 1.0]));
    assert!(
        plain.accepted_epochs > 0,
        "the fixture must learn something"
    );
    assert_eq!(plain.baseline_mse, unit.baseline_mse);
    assert_eq!(plain.best_mse, unit.best_mse);
    assert_eq!(plain.accepted_epochs, unit.accepted_epochs);
    assert_eq!(plain.best_creature_json, unit.best_creature_json);
}

/// Each output's mean squared error of a trained creature over the corpus.
fn per_output_mse(creature_json: &str, records: &[[f32; 3]]) -> [f64; 2] {
    let creature = parse_creature_json(creature_json).unwrap();
    let mut network = compile_creature(&creature).unwrap();
    let mut sums = [0.0f64; 2];
    for record in records {
        let outputs = network.activate(&record[..1], 2);
        for i in 0..2 {
            let diff = f64::from(record[1 + i] - outputs[i]);
            sums[i] += diff * diff;
        }
    }
    sums.map(|s| s / records.len() as f64)
}

/// A heavy weight makes the trainer favour that output: after one epoch the
/// weighted output's error has fallen further than in the unweighted run.
/// Output 0's error dominates the unweighted MSE, so weighting the small
/// output 1 is the case output weights exist for; weighting output 0 must
/// favour it too.
#[test]
fn a_heavy_weight_makes_training_favour_that_output() {
    let records: [[f32; 3]; 4] = [
        [1.0, 3.0, 0.5],
        [0.5, 2.0, 0.0],
        [2.0, 5.0, 1.5],
        [1.5, 4.0, 1.0],
    ];
    let (dir, data) = shared_hidden_corpus();
    let start = per_output_mse(SHARED_HIDDEN, &records);
    assert!(
        start[0] > 10.0 * start[1],
        "output 0 must dominate: {start:?}"
    );
    let plain = train_shared_hidden(dir.path(), &data, "plain", None);
    assert!(plain.accepted_epochs > 0);
    let after_plain = per_output_mse(&plain.best_creature_json, &records);
    for (heavy, weights) in [(0usize, [10.0f32, 1.0]), (1, [1.0, 10.0])] {
        let weighted =
            train_shared_hidden(dir.path(), &data, &format!("heavy-{heavy}"), Some(&weights));
        assert!(weighted.accepted_epochs > 0);
        let after_weighted = per_output_mse(&weighted.best_creature_json, &records);
        let fall_plain = start[heavy] - after_plain[heavy];
        let fall_weighted = start[heavy] - after_weighted[heavy];
        assert!(
            fall_weighted > fall_plain,
            "output {heavy}'s error fell {fall_weighted} weighted, {fall_plain} unweighted \
             (start {start:?}, plain {after_plain:?}, weighted {after_weighted:?})"
        );
    }
}

fn refusal(mutate: impl FnOnce(&mut Value)) -> String {
    let (dir, data) = corpus(&[&[0.1, 2.0, 0.3, -1.0]]);
    let out_dir = dir.path().join("out");
    let mut req = measure_only(TWO_PASS_THROUGH, &data, &out_dir, 1);
    mutate(&mut req);
    train(&req).expect_err("the request must be refused")
}

#[test]
fn weights_that_do_not_fit_the_creature_are_refused() {
    let err = refusal(|req| req["outputWeights"] = json!([1.0, 2.0, 3.0]));
    assert!(
        err.contains("3 output weights given for a creature with 2 outputs"),
        "unexpected error: {err}"
    );
    for bad in [0.0, -1.0] {
        let err = refusal(|req| req["outputWeights"] = json!([1.0, bad]));
        assert!(
            err.contains("output weight 1 is") && err.contains("positive, finite"),
            "{bad}: unexpected error: {err}"
        );
    }
}

#[test]
fn weights_are_refused_with_a_cost_they_cannot_weight() {
    for cost in ["MAE", "CostFX"] {
        let err = refusal(|req| {
            req["cost"] = json!(cost);
            req["outputWeights"] = json!([1.0, 2.0]);
        });
        assert_eq!(
            err,
            format!("outputWeights apply only to cost MSE or RMSE, not {cost}")
        );
    }
}

#[test]
fn weights_are_refused_under_scorer_acceptance() {
    let err = refusal(|req| {
        req["acceptance"] = json!("scorer");
        req["outputWeights"] = json!([1.0, 2.0]);
    });
    assert!(
        err.contains("outputWeights only apply to plain acceptance"),
        "unexpected error: {err}"
    );
}

#[test]
fn weights_that_are_not_numbers_are_a_bad_request() {
    let err = refusal(|req| req["outputWeights"] = json!(["heavy", 1.0]));
    assert!(
        err.starts_with("invalid train request JSON"),
        "unexpected error: {err}"
    );
}

fn run_cli(dir: &Path, data: &Path, extra: &[&str]) -> std::process::Output {
    let creature = dir.join("creature.json");
    fs::write(&creature, TWO_PASS_THROUGH).unwrap();
    Command::new(env!("CARGO_BIN_EXE_neat_ai_backpropagation"))
        .arg("train")
        .arg(&creature)
        .arg(data)
        .args(["--epochs", "0", "--seed", "7"])
        .args(extra)
        .arg("--output-dir")
        .arg(dir.join("out"))
        .output()
        .expect("run the CLI binary")
}

/// The CLI takes the same weights, comma-separated, and reports them.
#[test]
fn the_cli_trains_with_the_weights_it_is_given() {
    let record = [0.1f32, 2.0, 0.3, -1.0];
    let (dir, data) = corpus(&[&record]);
    let output = run_cli(dir.path(), &data, &["--output-weights", "4,0.25"]);
    assert!(
        output.status.success(),
        "train failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: TrainAbiResponse = serde_json::from_str(
        &fs::read_to_string(dir.path().join("out").join(TRAIN_RESULT_FILE)).unwrap(),
    )
    .unwrap();
    assert_eq!(response.output_weights, Some(vec![4.0, 0.25]));
    let expected = weighted_mse_record(&record[2..], &record[..2], &[4.0, 0.25]);
    let baseline = response.baseline_mse.expect("a full measure");
    assert!(
        (baseline - expected).abs() < 1e-12,
        "baseline {baseline}, weighted {expected}"
    );
}

#[test]
fn the_cli_refuses_weights_that_do_not_fit() {
    let (dir, data) = corpus(&[&[0.1, 2.0, 0.3, -1.0]]);
    let output = run_cli(dir.path(), &data, &["--output-weights", "1"]);
    assert!(
        !output.status.success(),
        "one weight for two outputs must fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("1 output weights given for a creature with 2 outputs"),
        "unexpected stderr: {stderr}"
    );
    let output = run_cli(
        dir.path(),
        &data,
        &["--cost", "MAE", "--output-weights", "1,2"],
    );
    assert!(!output.status.success(), "weights with MAE must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("outputWeights apply only to cost MSE or RMSE, not MAE"),
        "unexpected stderr: {stderr}"
    );
}

/// `targetError` is judged by the run's own measure, so with weights it is
/// the weighted MSE that must reach the target. A target that plain MSE
/// already meets stops an unweighted run after its first epoch, but a heavy
/// weight keeps the weighted error above it, so every epoch runs.
#[test]
fn target_error_is_judged_by_the_weighted_measure() {
    let records: [[f32; 4]; 2] = [[0.1, 2.0, 0.3, -1.0], [0.5, -0.5, 0.2, 1.5]];
    let refs: Vec<&[f32]> = records.iter().map(|r| &r[..]).collect();
    let (dir, data) = corpus(&refs);
    let unweighted = train(&measure_only(
        TWO_PASS_THROUGH,
        &data,
        &dir.path().join("m"),
        2,
    ))
    .unwrap()
    .baseline_mse
    .expect("a full measure");
    let target = unweighted * 2.0;
    let epochs = 3u64;

    let run = |weights: Option<[f32; 2]>, name: &str| {
        let mut req = measure_only(TWO_PASS_THROUGH, &data, &dir.path().join(name), 2);
        req["epochs"] = json!(epochs);
        req["learningRate"] = json!(1e-6);
        req["acceptAlways"] = json!(true);
        req["targetError"] = json!(target);
        if let Some(weights) = weights {
            req["outputWeights"] = json!(weights);
        }
        train(&req).unwrap_or_else(|e| panic!("{name}: {e}"))
    };

    let plain = run(None, "plain");
    assert_eq!(
        plain.completed_epochs, 1,
        "plain MSE {unweighted} meets {target}"
    );

    let weighted = run(Some([100.0, 100.0]), "weighted");
    let best = weighted.best_mse.expect("a full measure");
    assert!(
        best > target,
        "weighted best {best} must stay above {target}"
    );
    assert_eq!(
        weighted.completed_epochs, epochs,
        "the weighted error never meets the target"
    );
}
