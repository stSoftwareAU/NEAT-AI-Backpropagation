//! Issue #54: every entry point that feeds the accumulate engine must reject a
//! recurrent creature with the same error.

use neat_ai_backpropagation::TrainCost;
use neat_ai_backpropagation::VariationalOptions;
use neat_ai_backpropagation::backprop::{ApplyOptions, BackpropConfig};
use neat_ai_backpropagation::creature_io::load_forward_only_creature;
use neat_ai_backpropagation::train::{AcceptanceMode, TrainCreature, TrainRequest, run_train};
use neat_ai_backpropagation::trust_region::TrustRegion;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use tempfile::{TempDir, tempdir};

/// Identity chain plus a `o1 → h1` back edge, declared re-entrant.
const RECURRENT: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":false,"input":1,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
    {"fromUUID":"h1","toUUID":"o1","weight":1.0},
    {"fromUUID":"o1","toUUID":"h1","weight":0.5}
  ]
}"#;

/// The same graph without the back edge, declared forward-only.
const FORWARD_ONLY: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
    {"fromUUID":"h1","toUUID":"o1","weight":1.0}
  ]
}"#;

const EXPECTED: &str =
    "this trainer supports forward-only creatures only (no re-entrant / recurrent graphs)";

/// Write `creature` plus a one-record `.bin` corpus. Returns
/// `(dir, creature_path, data_dir)`.
fn fixture(creature: &str) -> (TempDir, PathBuf, PathBuf) {
    let dir = tempdir().unwrap();
    let creature_path = dir.path().join("creature.json");
    fs::write(&creature_path, creature).unwrap();
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let mut f = fs::File::create(data.join("0.bin")).unwrap();
    f.write_all(&1.0f32.to_le_bytes()).unwrap();
    f.write_all(&2.0f32.to_le_bytes()).unwrap();
    drop(f);
    (dir, creature_path, data)
}

#[test]
fn train_rejects_a_recurrent_creature() {
    let (dir, creature_path, data) = fixture(RECURRENT);
    let cfg = BackpropConfig::default();
    let err = run_train(TrainRequest {
        creature: TrainCreature::Path(&creature_path),
        training_data: &data,
        config: &cfg,
        epochs: 1,
        max_records: Some(1),
        seed: 1,
        disable_random_samples: false,
        variational: VariationalOptions::ordinary(),
        output_dir: &dir.path().join("out"),
        scorer: None,
        apply: ApplyOptions::default(),
        acceptance: AcceptanceMode::Mse,
        accept_always: false,
        max_backtracks: 0,
        step_scale_ladder: &[],
        trust_region: TrustRegion::default(),
        trace_store: None,
        cost: TrainCost::Mse,
        output_weights: None,
        target_error: None,
    })
    .expect_err("train must reject a recurrent creature");

    assert_eq!(err, EXPECTED);
}

#[test]
fn loader_accepts_a_forward_only_creature() {
    let (_dir, creature_path, _data) = fixture(FORWARD_ONLY);
    let creature = load_forward_only_creature(&creature_path).unwrap();
    assert!(creature.forward_only);
    assert_eq!(creature.neurons.len(), 2);
}

#[test]
fn loader_reports_a_missing_file() {
    let dir = tempdir().unwrap();
    let err = load_forward_only_creature(&dir.path().join("absent.json"))
        .expect_err("a missing creature file must fail loudly");
    assert!(!err.is_empty());
    assert_ne!(err, EXPECTED);
}

#[test]
fn loader_reports_malformed_json() {
    let (_dir, creature_path, _data) = fixture("{ not json");
    let err = load_forward_only_creature(&creature_path)
        .expect_err("malformed creature JSON must fail loudly");
    assert!(!err.is_empty());
    assert_ne!(err, EXPECTED);
}
