//! The variational (Bayes by Backprop) experiment through the trainer, the CLI
//! and the C ABI request (issue #248).

#![cfg(unix)]

use neat_ai_backpropagation::backprop::{ApplyOptions, BackpropConfig};
use neat_ai_backpropagation::deadline::{Deadline, TimeoutPhase};
use neat_ai_backpropagation::ffi::{
    TrainAbiRequest, TrainAbiResponse, capabilities_json, train_from_json,
};
use neat_ai_backpropagation::train::{
    AcceptanceMode, ScorerAcceptance, TrainCreature, TrainRequest, TrainResult, TrainStatus,
    run_train_until,
};
use neat_ai_backpropagation::trust_region::TrustRegion;
use neat_ai_backpropagation::variational::{RunOutcome, RunStatus, SeedSource, SettingSource};
use neat_ai_backpropagation::{
    ResolvedSettings, TrainCost, VariationalMode, VariationalOptions, compute_mse, resolve_settings,
};
use neat_core::{CreatureExport, compile_creature, parse_creature_json};
use serde_json::{Value, json};
use std::cell::Cell;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use tempfile::{TempDir, tempdir};

const INHERITED: &str = "vb1-0000000000000000 mode=variational accepted=1/1 verified=no";

/// A two-input TANH net whose weights are well off the teacher's.
fn creature_json() -> Value {
    json!({
        "input": 2, "output": 1, "forwardOnly": true,
        "neurons": [
            {"type": "hidden", "uuid": "h1", "bias": 0.1, "squash": "TANH"},
            {"type": "output", "uuid": "o1", "bias": -0.05, "squash": "TANH"}
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 0.2},
            {"fromUUID": "input-1", "toUUID": "h1", "weight": -0.1},
            {"fromUUID": "input-1", "toUUID": "o1", "weight": 0.1},
            {"fromUUID": "h1", "toUUID": "o1", "weight": 0.3}
        ],
        "tags": [
            {"name": "name", "value": "Teacher's pupil"},
            {"name": "lamarck", "value": "kept"},
            {"name": "variationalBackpropagation", "value": INHERITED}
        ]
    })
}

/// 64 records from the teacher network; `shift` makes a different set.
fn write_records(dir: &Path, shift: u32) {
    fs::create_dir_all(dir).unwrap();
    let mut bytes = Vec::new();
    for i in 0..64u32 {
        let x0 = f64::from((i * 7 + shift) % 16) / 8.0 - 0.9375;
        let x1 = f64::from((i * 5 + 3 * shift) % 13) / 6.5 - 0.92;
        let h = (0.9 * x0 - 0.6 * x1 + 0.1).tanh();
        let y = (0.8 * h - 0.4 * x1 - 0.05).tanh();
        for v in [x0, x1, y] {
            bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
    }
    fs::write(dir.join("0.bin"), bytes).unwrap();
}

struct Fixture {
    dir: TempDir,
    creature: PathBuf,
    data: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        Self::with(&creature_json())
    }

    fn with(creature: &Value) -> Self {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        write_records(&data, 0);
        let path = dir.path().join("creature.json");
        fs::write(&path, creature.to_string()).unwrap();
        Self {
            dir,
            creature: path,
            data,
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// An executable scorer stub returning `scores` in order (last repeats).
    fn scorer(&self, name: &str, scores: &[&str]) -> PathBuf {
        let list = self.path(&format!("{name}.scores"));
        fs::write(&list, format!("{}\n", scores.join("\n"))).unwrap();
        let calls = self.path(&format!("{name}.calls"));
        let script = self.path(name);
        let body = format!(
            "#!/bin/sh\nprintf 'call\\n' >> '{c}'\nn=$(wc -l < '{c}' | tr -d ' ')\n\
             s=$(sed -n \"${{n}}p\" '{l}')\n[ -z \"$s\" ] && s=$(tail -n 1 '{l}')\n\
             printf '{{\"trained\":{{\"score\":%s,\"error\":0.0}}}}\\n' \"$s\"\n",
            c = calls.display(),
            l = list.display(),
        );
        fs::write(&script, body).unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        script
    }
}

/// Every setting given, so a run does the same thing whatever the seed draws.
fn explicit(mode: VariationalMode) -> VariationalOptions {
    VariationalOptions {
        mode: Some(mode),
        trainable_fraction: Some(1.0),
        prior_scale: Some(1.0),
        posterior_scale: Some(0.02),
        kl_strength: Some(0.01),
        samples: Some(4),
        max_weights: Some(1024),
        seed: Some(3),
        ..VariationalOptions::default()
    }
}

/// The first seed whose drawn settings satisfy `wanted`.
fn seed_drawing(wanted: impl Fn(&ResolvedSettings) -> bool) -> u64 {
    (0..5000)
        .find(|&s| wanted(&resolve_settings(&VariationalOptions::default(), s).unwrap()))
        .expect("a seed draws it")
}

/// The run knobs the tests vary.
struct Knobs<'a> {
    out: &'a str,
    epochs: u64,
    seed: u64,
    variational: VariationalOptions,
    scorer: Option<&'a Path>,
    acceptance: AcceptanceMode,
    cost: TrainCost,
    ladder: &'a [f64],
    trust_region: TrustRegion,
    disable_random_samples: bool,
    disable_weight_adjustment: bool,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
    step_scale: f64,
    max_backtracks: u32,
    maximum_weight_adjustment_scale: f64,
    limit_weight_scale: f64,
    target_error: Option<f64>,
}

impl<'a> Knobs<'a> {
    fn new(out: &'a str, variational: VariationalOptions) -> Self {
        Self {
            out,
            epochs: 1,
            seed: 7,
            variational,
            scorer: None,
            acceptance: AcceptanceMode::Mse,
            cost: TrainCost::Mse,
            ladder: &[],
            trust_region: TrustRegion::default(),
            disable_random_samples: false,
            disable_weight_adjustment: false,
            l1_weight_decay: 0.0,
            l2_weight_decay: 0.0,
            step_scale: ApplyOptions::default().step_scale,
            max_backtracks: 0,
            maximum_weight_adjustment_scale: 10.0,
            limit_weight_scale: 100_000.0,
            target_error: None,
        }
    }
}

fn train_within(
    fixture: &Fixture,
    knobs: Knobs<'_>,
    deadline: Option<&Deadline<'_>>,
) -> Result<TrainResult, String> {
    let config = BackpropConfig {
        learning_rate: 1.0,
        initial_learning_rate: 1.0,
        disable_random_samples: knobs.disable_random_samples,
        disable_weight_adjustment: knobs.disable_weight_adjustment,
        l1_weight_decay: knobs.l1_weight_decay,
        l2_weight_decay: knobs.l2_weight_decay,
        maximum_weight_adjustment_scale: knobs.maximum_weight_adjustment_scale,
        limit_weight_scale: knobs.limit_weight_scale,
        ..BackpropConfig::default()
    };
    run_train_until(
        TrainRequest {
            creature: TrainCreature::Path(&fixture.creature),
            training_data: &fixture.data,
            config: &config,
            epochs: knobs.epochs,
            max_records: None,
            seed: knobs.seed,
            disable_random_samples: knobs.disable_random_samples,
            output_dir: &fixture.path(knobs.out),
            scorer: knobs.scorer,
            apply: ApplyOptions {
                step_scale: knobs.step_scale,
                ..ApplyOptions::default()
            },
            trust_region: knobs.trust_region,
            acceptance: knobs.acceptance,
            accept_always: false,
            max_backtracks: knobs.max_backtracks,
            step_scale_ladder: knobs.ladder,
            cost: knobs.cost,
            output_weights: None,
            target_error: knobs.target_error,
            trace_store: None,
            variational: knobs.variational,
        },
        deadline,
    )
}

fn train(fixture: &Fixture, knobs: Knobs<'_>) -> Result<TrainResult, String> {
    train_within(fixture, knobs, None)
}

fn weights(creature: &CreatureExport) -> Vec<f64> {
    creature.synapses.iter().map(|s| s.weight).collect()
}

fn biases(creature: &CreatureExport) -> Vec<f64> {
    creature.neurons.iter().map(|n| n.bias).collect()
}

fn source() -> CreatureExport {
    parse_creature_json(&creature_json().to_string()).unwrap()
}

fn mse(creature: &CreatureExport, data: &Path) -> f64 {
    let mut network = compile_creature(creature).unwrap();
    compute_mse(creature, &mut network, data, None).unwrap().0
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn tag(best_json: &str, name: &str) -> Option<String> {
    let value: Value = serde_json::from_str(best_json).unwrap();
    value["tags"]
        .as_array()?
        .iter()
        .find_map(|t| (t["name"] == name).then(|| t["value"].as_str().unwrap().to_string()))
}

fn cli(fixture: &Fixture, out: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neat_ai_backpropagation"))
        .arg("train")
        .arg(&fixture.creature)
        .arg(&fixture.data)
        .arg("--output-dir")
        .arg(fixture.path(out))
        .args(extra)
        .stdin(Stdio::null())
        .output()
        .expect("run the CLI")
}

fn cli_ok(fixture: &Fixture, out: &str, extra: &[&str]) -> (Value, String, String) {
    let output = cli(fixture, out, extra);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{stderr}");
    let dir = fixture.path(out);
    let best = fs::read_to_string(dir.join("best.json")).unwrap();
    (read_json(&dir.join("variational-run.json")), best, stderr)
}

fn request(fixture: &Fixture, out: &str, variational: Value) -> Value {
    json!({
        "creatureJson": creature_json().to_string(),
        "trainingData": fixture.data,
        "outputDir": fixture.path(out),
        "learningRate": 1.0,
        "seed": 7,
        "variational": variational,
    })
}

const SETTINGS: [&str; 7] = [
    "mode",
    "trainableFraction",
    "priorScale",
    "posteriorScale",
    "klStrength",
    "samples",
    "maxWeights",
];

#[test]
fn a_standalone_cli_run_draws_everything_and_reports_the_record() {
    let fixture = Fixture::new();
    let (record, best, stderr) = cli_ok(&fixture, "out", &[]);
    parse_creature_json(&best).expect("best.json parses");
    assert_eq!(record["status"], "completed");
    for name in SETTINGS {
        assert_eq!(record["settings"][name]["source"], "drawn", "{name}");
    }
    assert_eq!(record["settings"]["seedSource"], "drawn");
    let line = format!(
        "variational: run={} mode={} outcome={}",
        record["runId"].as_str().unwrap(),
        record["settings"]["mode"]["value"].as_str().unwrap(),
        record["outcome"].as_str().unwrap()
    );
    assert!(stderr.contains(&line), "{stderr}");
    assert!(stderr.contains("variational-run.json"), "{stderr}");
}

#[test]
fn a_run_replays_from_its_seed_and_from_its_recorded_values() {
    let fixture = Fixture::new();
    let seed = seed_drawing(|s| {
        s.mode.value == VariationalMode::Variational
            && s.posterior_scale.value == 0.02
            && s.trainable_fraction.value == 1.0
    });
    let flag = seed.to_string();
    let args = ["--seed", &flag, "--learning-rate", "1.0"];
    let (first, first_best, _) = cli_ok(&fixture, "a", &args);
    let (second, second_best, _) = cli_ok(&fixture, "b", &args);
    assert_eq!(first["acceptedEpochs"], 1);
    assert_eq!(first["runId"], second["runId"]);
    assert_eq!(first_best, second_best);
    assert_eq!(
        fs::read(fixture.path("a/journal.jsonl")).unwrap(),
        fs::read(fixture.path("b/journal.jsonl")).unwrap()
    );

    let settings = &first["settings"];
    let value = |name: &str| settings[name]["value"].to_string().replace('"', "");
    let recorded: Vec<String> = SETTINGS.iter().map(|n| value(n)).collect();
    let replay = |variational_seed: u64, out: &str| {
        let seed_flag = variational_seed.to_string();
        let mut extra = args.to_vec();
        for (flag, v) in [
            "--variational-mode",
            "--variational-trainable-fraction",
            "--variational-prior-scale",
            "--variational-posterior-scale",
            "--variational-kl-strength",
            "--variational-samples",
            "--variational-max-weights",
        ]
        .into_iter()
        .zip(&recorded)
        {
            extra.extend([flag, v.as_str()]);
        }
        extra.extend(["--variational-seed", &seed_flag]);
        let (record, best, _) = cli_ok(&fixture, out, &extra);
        (
            record["runId"].clone(),
            weights(&parse_creature_json(&best).unwrap()),
        )
    };
    let original = weights(&parse_creature_json(&first_best).unwrap());
    assert_ne!(original, weights(&source()));
    let (id, replayed) = replay(seed, "c");
    assert_eq!(id, first["runId"]);
    assert_eq!(replayed, original);
    let (id, replayed) = replay(seed + 1, "d");
    assert_ne!(id, first["runId"]);
    assert_ne!(replayed, original);
}

#[test]
fn the_run_id_follows_the_run_options() {
    let fixture = Fixture::new();
    let id = |out: &str, extra: &[&str]| {
        let mut args = vec!["--seed", "5", "--variational-mode", "ordinary"];
        args.extend(extra);
        cli_ok(&fixture, out, &args).0["runId"].clone()
    };
    let plain = id("a", &[]);
    assert_eq!(id("b", &[]), plain);
    assert_ne!(id("c", &["--outputs-only"]), plain);
    assert_ne!(id("d", &["--learning-rate", "0.5"]), plain);
}

#[test]
fn overriding_one_setting_leaves_the_other_draws_alone() {
    let fixture = Fixture::new();
    let (drawn, _, _) = cli_ok(&fixture, "a", &["--seed", "5"]);
    let (part, _, _) = cli_ok(
        &fixture,
        "b",
        &["--seed", "5", "--variational-kl-strength", "0"],
    );
    assert_eq!(part["settings"]["klStrength"]["value"], 0.0);
    assert_eq!(part["settings"]["klStrength"]["source"], "explicit");
    assert_eq!(drawn["settings"]["klStrength"]["source"], "drawn");
    for name in SETTINGS.iter().filter(|n| **n != "klStrength") {
        assert_eq!(part["settings"][name], drawn["settings"][name], "{name}");
    }
}

#[test]
fn invalid_input_is_refused_by_name_on_both_surfaces() {
    let fixture = Fixture::new();
    let output = cli(&fixture, "bad", &["--variational-prior-scale", "0"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("priorScale 0 is out of range [1e-12, 1000]"),
        "{stderr}"
    );
    assert!(!fixture.path("bad/best.json").exists());

    for (variational, named) in [
        (
            json!({"priorScale": -1.0}),
            "priorScale -1 is out of range [1e-12, 1000]",
        ),
        (json!({"samples": 65}), "samples 65 is out of range 1..=64"),
        (json!({"priorScal": 1.0}), "unknown field `priorScal`"),
        (json!({"mode": "bayes"}), "unknown variant `bayes`"),
    ] {
        let err = train_from_json(&request(&fixture, "abi", variational).to_string()).unwrap_err();
        assert!(err.contains(named), "{err}");
        assert!(!fixture.path("abi/best.json").exists());
    }
    let neighbour = json!({"priorScale": 1000.0, "samples": 64});
    train_from_json(&request(&fixture, "abi", neighbour).to_string()).expect("in range");
    assert!(fixture.path("abi/best.json").exists());
}

/// Weights then biases of the trainer before #248 on this fixture: `train
/// --seed 7 --learning-rate 1.0 --epochs 3`, built from the base branch.
const BEFORE_248_WEIGHTS: [f64; 4] = [
    0.20780828228222703,
    -0.10281607375302647,
    0.08209822506855691,
    0.3135617544150943,
];
const BEFORE_248_BIASES: [f64; 2] = [0.10417357667713038, -0.048948101760773174];

#[test]
fn the_ordinary_control_is_unchanged() {
    let fixture = Fixture::new();
    let seed = seed_drawing(|s| s.mode.value == VariationalMode::Ordinary);
    let run = |out, variational| {
        let mut knobs = Knobs::new(out, variational);
        knobs.seed = seed;
        knobs.epochs = 3;
        train(&fixture, knobs).unwrap()
    };
    let explicit_run = run("explicit", VariationalOptions::ordinary());
    let unset = run("unset", VariationalOptions::default());
    assert_eq!(explicit_run.best_json, unset.best_json);
    assert_eq!(
        fs::read(fixture.path("explicit/journal.jsonl")).unwrap(),
        fs::read(fixture.path("unset/journal.jsonl")).unwrap()
    );
    assert_eq!(
        tag(&unset.best_json, "variationalBackpropagation").as_deref(),
        Some(INHERITED)
    );
    assert!(!unset.variational.enabled && !unset.variational.contributed);
    let record = read_json(&fixture.path("unset/variational-run.json"));
    assert_eq!(record["enabled"], false);
    assert_eq!(record["noiseVariance"], Value::Null);

    // Through the CLI, as the base-branch numbers were produced.
    let (record, best, _) = cli_ok(
        &fixture,
        "golden",
        &[
            "--seed",
            "7",
            "--learning-rate",
            "1.0",
            "--epochs",
            "3",
            "--variational-mode",
            "ordinary",
        ],
    );
    assert_eq!(record["acceptedEpochs"], 3);
    let golden = parse_creature_json(&best).unwrap();
    let got = weights(&golden).into_iter().chain(biases(&golden));
    for (got, want) in got.zip(BEFORE_248_WEIGHTS.into_iter().chain(BEFORE_248_BIASES)) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
}

#[test]
fn an_accepted_variational_run_exports_its_means_and_provenance() {
    let fixture = Fixture::new();
    let request = request(
        &fixture,
        "out",
        serde_json::to_value(explicit(VariationalMode::Variational)).unwrap(),
    );
    let response: TrainAbiResponse =
        serde_json::from_str(&train_from_json(&request.to_string()).unwrap()).unwrap();
    let record = read_json(&fixture.path("out/variational-run.json"));
    assert_eq!(response.accepted_epochs, 1);
    let best_mse = response.best_mse.unwrap();
    assert!(best_mse < response.baseline_mse.unwrap());
    assert_eq!(record["contributed"], true);
    let training_ms = record["trainingMs"].as_u64().expect("trainingMs");
    assert!(training_ms <= record["elapsedMs"].as_u64().expect("elapsedMs"));
    assert_eq!(record["outcome"], "acceptedUnverified");
    assert_eq!(record["verifiedWinner"], false);
    assert_eq!(record["noiseVariance"], response.baseline_mse.unwrap());
    assert!(record["predictive"]["records"] == 64 && record["predictive"]["samples"] == 16);

    let best = fs::read_to_string(fixture.path("out/best.json")).unwrap();
    let entries = tag(&best, "variationalBackpropagation").unwrap();
    assert!(
        entries.starts_with(record["runId"].as_str().unwrap()),
        "{entries}"
    );
    assert!(entries.contains("mode=variational") && entries.contains("verified=no"));
    assert!(entries.ends_with(INHERITED), "{entries}");
    assert_eq!(tag(&best, "lamarck").as_deref(), Some("kept"));
    assert_eq!(tag(&best, "name").as_deref(), Some("Teacher's pupil"));
    assert!(
        serde_json::from_str::<Value>(&best)
            .unwrap()
            .get("uuid")
            .is_none()
    );
    let reloaded = parse_creature_json(&best).unwrap();
    assert_eq!(mse(&reloaded, &fixture.data), best_mse);
    assert_eq!(biases(&reloaded), biases(&source()));
}

#[test]
fn only_full_corpus_scores_make_a_verified_winner() {
    let fixture = Fixture::new();
    for (name, scores, outcome, verified) in [
        ("up", ["0.5", "0.75"], RunOutcome::VerifiedWinner, "yes"),
        (
            "flat",
            ["0.5", "0.5"],
            RunOutcome::AcceptedNotVerifiedBetter,
            "no",
        ),
        (
            "down",
            ["0.5", "0.25"],
            RunOutcome::AcceptedNotVerifiedBetter,
            "no",
        ),
    ] {
        let scorer = fixture.scorer(name, &scores);
        let out = format!("{name}-out");
        let mut knobs = Knobs::new(&out, explicit(VariationalMode::Variational));
        knobs.scorer = Some(&scorer);
        let result = train(&fixture, knobs).unwrap();
        let record = &result.variational;
        // The sampled-weight slice error fell every time.
        assert!(result.best.full_mse() < result.baseline.full_mse());
        assert_eq!(record.outcome, outcome, "{name}");
        assert_eq!(record.verified_winner, verified == "yes");
        assert_eq!(record.scorer_runs, 2);
        if name == "up" {
            assert_eq!(record.score_gain, Some(0.25));
        }
        let entries = tag(&result.best_json, "variationalBackpropagation").unwrap();
        assert!(
            entries.contains(&format!("verified={verified} | ")),
            "{entries}"
        );
    }
}

#[test]
fn a_scorer_rejection_leaves_the_parent_bit_identical_and_retries() {
    let fixture = Fixture::new();
    let run = |name: &str, variational| {
        let scorer = fixture.scorer(name, &["0.5", "0.4"]);
        let out = format!("{name}-out");
        let mut knobs = Knobs::new(&out, variational);
        knobs.scorer = Some(&scorer);
        knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
        knobs.epochs = 3;
        knobs.disable_random_samples = true;
        train(&fixture, knobs).unwrap()
    };
    let result = run("v", explicit(VariationalMode::Variational));
    assert_eq!(weights(&result.creature), weights(&source()));
    assert_eq!(biases(&result.creature), biases(&source()));
    let record = &result.variational;
    assert_eq!(record.outcome, RunOutcome::Rejected);
    assert!(!record.contributed);
    assert_eq!(record.attempts, 3);
    assert_eq!(record.usage.as_ref().unwrap().rejected_rollbacks, 3);
    assert_eq!(
        tag(&result.best_json, "variationalBackpropagation").as_deref(),
        Some(INHERITED)
    );
    // The deterministic control stops after its first rejection.
    let control = run("o", VariationalOptions::ordinary());
    assert_eq!(control.completed_epochs, 1);
}

/// Run under a clock that advances one millisecond per read.
fn run_at_tick(fixture: &Fixture, tick: u64) -> TrainResult {
    let reads = Cell::new(0u64);
    let deadline = Deadline::with_clock(tick, || {
        reads.set(reads.get() + 1);
        reads.get()
    });
    let out = format!("tick-{tick}");
    let knobs = Knobs::new(&out, explicit(VariationalMode::Variational));
    train_within(fixture, knobs, Some(&deadline)).unwrap()
}

#[test]
fn a_deadline_keeps_the_incumbent_or_a_finite_partial_epoch() {
    let fixture = Fixture::new();
    let (mut untouched, mut partial) = (false, false);
    for tick in 1..40 {
        let result = run_at_tick(&fixture, tick);
        let TrainStatus::TimedOut { phase, .. } = result.status else {
            continue;
        };
        assert_eq!(result.variational.status, RunStatus::TimedOut);
        assert!(weights(&result.creature).iter().all(|w| w.is_finite()));
        let journal =
            fs::read_to_string(fixture.path(&format!("tick-{tick}/journal.jsonl"))).unwrap();
        if phase == TimeoutPhase::Accumulation && result.variational.epochs.is_empty() {
            assert_eq!(weights(&result.creature), weights(&source()));
            untouched = true;
        }
        if journal.contains("\"partial\":true") {
            assert!(result.variational.epochs[0].partial);
            partial = true;
        }
    }
    assert!(
        untouched && partial,
        "untouched {untouched} partial {partial}"
    );

    let result = run_at_tick(&fixture, 0);
    assert_eq!(result.variational.outcome, RunOutcome::NoCandidate);
    assert_eq!(result.variational.timeout_phase, Some(TimeoutPhase::Start));
}

#[test]
fn frozen_weights_and_every_bias_are_held() {
    let mut creature = creature_json();
    creature["synapses"][1]["frozen"] = json!(true);
    let fixture = Fixture::with(&creature);
    let knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    let result = train(&fixture, knobs).unwrap();
    assert_eq!(result.accepted_epochs, 1);
    let (before, after) = (source(), &result.creature);
    assert_eq!(biases(after), biases(&before));
    for (i, (a, b)) in weights(after).iter().zip(weights(&before)).enumerate() {
        assert_eq!(*a == b, i == 1, "synapse {i}: {b} -> {a}");
    }
    let coverage = result.variational.coverage.unwrap();
    assert_eq!(
        (
            coverage.total_weights,
            coverage.eligible_weights,
            coverage.trainable_weights,
            coverage.frozen_weights,
            coverage.biases_held
        ),
        (4, 3, 3, 1, 2)
    );
}

#[test]
fn a_conflict_refuses_an_explicit_mode_and_constrains_a_drawn_one() {
    let mut frozen = creature_json();
    for synapse in frozen["synapses"].as_array_mut().unwrap() {
        synapse["frozen"] = json!(true);
    }
    let plain = Fixture::new();
    let fully_frozen = Fixture::with(&frozen);
    let scorer = plain.scorer("scorer", &["0.5", "0.6"]);
    let seed = seed_drawing(|s| s.mode.value == VariationalMode::Variational);

    type Set<'a> = Box<dyn Fn(&mut Knobs<'a>) + 'a>;
    let cases: [(&str, &Fixture, Set<'_>); 7] = [
        (
            "step-scale ladder",
            &plain,
            Box::new(|k| {
                k.ladder = &[0.01];
                k.scorer = Some(&scorer);
                k.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
            }),
        ),
        (
            "trust region",
            &plain,
            Box::new(|k| k.trust_region.l2 = Some(0.1)),
        ),
        (
            "squared-error",
            &plain,
            Box::new(|k| k.cost = TrainCost::Mae),
        ),
        ("no eligible weights", &fully_frozen, Box::new(|_| {})),
        (
            "weight decay needs the ordinary trainer",
            &plain,
            Box::new(|k| k.l1_weight_decay = 0.1),
        ),
        (
            "weight decay needs the ordinary trainer",
            &plain,
            Box::new(|k| k.l2_weight_decay = 0.1),
        ),
        (
            "disableWeightAdjustment leaves nothing to train",
            &plain,
            Box::new(|k| k.disable_weight_adjustment = true),
        ),
    ];
    for (reason, fixture, set) in &cases {
        let mut knobs = Knobs::new("explicit", explicit(VariationalMode::Variational));
        set(&mut knobs);
        let err = train(fixture, knobs).unwrap_err();
        assert!(err.contains(reason), "{reason}: {err}");

        let mut knobs = Knobs::new("drawn", VariationalOptions::default());
        knobs.seed = seed;
        set(&mut knobs);
        let mode = train(fixture, knobs).unwrap().variational.settings.mode;
        assert_eq!(mode.value, VariationalMode::Ordinary, "{reason}");
        assert_eq!(mode.source, SettingSource::Constrained);
        assert!(mode.note.unwrap().contains(reason), "{reason}");
    }
}

#[test]
fn no_epochs_means_no_candidate() {
    let fixture = Fixture::new();
    let mut knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    knobs.epochs = 0;
    let record = train(&fixture, knobs).unwrap().variational;
    assert_eq!(record.outcome, RunOutcome::NoCandidate);
    assert_eq!(record.status, RunStatus::Completed);
}

#[test]
fn held_out_data_is_reported_and_never_changes_the_result() {
    let fixture = Fixture::new();
    let held = fixture.path("held");
    write_records(&held, 5);
    let without = train(
        &fixture,
        Knobs::new("a", explicit(VariationalMode::Variational)),
    )
    .unwrap();
    let mut options = explicit(VariationalMode::Variational);
    options.held_out = Some(held.clone());
    let with = train(&fixture, Knobs::new("b", options)).unwrap();
    assert_eq!(with.best_json, without.best_json);
    assert!(without.variational.held_out.is_none());
    let report = with.variational.held_out.unwrap();
    assert_eq!(report.records, 64);
    assert_eq!(report.parent_error, mse(&source(), &held));
    assert_eq!(report.clone_error, mse(&with.creature, &held));
    assert_eq!(report.predictive.unwrap().records, 64);

    let refused = |name: &str, out: &str| {
        let mut options = VariationalOptions::ordinary();
        options.held_out = Some(fixture.path(name));
        let err = train(&fixture, Knobs::new(out, options)).unwrap_err();
        assert!(!fixture.path(out).join("best.json").exists());
        err
    };
    let err = refused("nowhere", "c");
    assert!(
        err.contains("nowhere") && err.contains("No such file or directory"),
        "{err}"
    );
    fs::create_dir(fixture.path("empty")).unwrap();
    let err = refused("empty", "d");
    assert!(err.contains("holds no .bin files"), "{err}");
}

#[test]
fn a_misaligned_or_empty_held_out_file_is_refused_before_training() {
    let fixture = Fixture::new();
    // A record is two inputs and one output: twelve bytes.
    for (name, bytes, refusal) in [
        (
            "odd",
            13,
            "has size 13 bytes which is not a multiple of record size 12",
        ),
        ("zero", 0, "holds no records"),
    ] {
        let held = fixture.path(name);
        write_records(&held, 5);
        fs::write(held.join("7.bin"), vec![0u8; bytes]).unwrap();
        let mut options = explicit(VariationalMode::Variational);
        options.held_out = Some(held);
        let out = format!("{name}-out");
        let err = train(&fixture, Knobs::new(&out, options)).unwrap_err();
        assert!(err.contains("7.bin") && err.contains(refusal), "{err}");
        assert!(!fixture.path(&out).join("best.json").exists());
        assert!(!fixture.path(&out).join("journal.jsonl").exists());
    }
}

/// A variational run with held-out data under a clock that advances one
/// millisecond per read: the record, the reads, and whether `best.json` and
/// `journal.jsonl` were on disk at the last one.
fn diagnose_at_tick(fixture: &Fixture, out: &str, tick: u64) -> (Value, u64, bool) {
    let best = fixture.path(out).join("best.json");
    let journal = fixture.path(out).join("journal.jsonl");
    let (reads, best_seen) = (Cell::new(0u64), Cell::new(false));
    let deadline = Deadline::with_clock(tick, || {
        reads.set(reads.get() + 1);
        best_seen.set(best.exists() && journal.exists());
        reads.get()
    });
    let mut options = explicit(VariationalMode::Variational);
    options.held_out = Some(fixture.path("held"));
    train_within(fixture, Knobs::new(out, options), Some(&deadline)).unwrap();
    drop(deadline);
    let record = read_json(&fixture.path(out).join("variational-run.json"));
    (record, reads.get(), best_seen.get())
}

#[test]
fn a_deadline_in_the_diagnostics_is_recorded_and_is_not_a_timeout() {
    let fixture = Fixture::new();
    write_records(&fixture.path("held"), 5);
    let (record, total, best_seen) = diagnose_at_tick(&fixture, "full", u64::MAX);
    assert_eq!(record.get("diagnosticsSkipped"), Some(&Value::Null));
    assert_eq!(record["heldOut"]["predictive"]["records"], 64);
    assert!(
        best_seen,
        "best.json and journal.jsonl must be written before the diagnostics"
    );

    // From the end: 64 held-out predictive reads, two clone and two parent
    // scan batches, then 64 training predictive reads.
    for (out, back, predictive, held_out, reason) in [
        (
            "held-predictive",
            10,
            true,
            true,
            "deadline expired: skipped held-out posterior predictive",
        ),
        (
            "held-scan",
            65,
            true,
            false,
            "deadline expired: skipped held-out evaluation",
        ),
        (
            "predictive",
            100,
            false,
            false,
            "deadline expired: skipped posterior predictive, held-out evaluation",
        ),
    ] {
        let (record, _, best_seen) = diagnose_at_tick(&fixture, out, total - back);
        assert_eq!(record["status"], "completed", "{out}");
        assert_eq!(!record["predictive"].is_null(), predictive, "{out}");
        assert_eq!(!record["heldOut"].is_null(), held_out, "{out}");
        assert!(record["heldOut"]["predictive"].is_null(), "{out}");
        assert_eq!(record["diagnosticsSkipped"], reason, "{out}");
        assert!(best_seen, "{out}");
    }

    let (record, _, _) = diagnose_at_tick(&fixture, "start", 0);
    assert_eq!(record["status"], "timedOut");
    assert_eq!(
        record["diagnosticsSkipped"],
        "run timed out: skipped posterior predictive, held-out evaluation"
    );
}

#[test]
fn jitter_passes_through_the_same_gate() {
    let fixture = Fixture::new();
    let (mut accepted, mut rejected) = (false, false);
    for seed in 0..12 {
        let mut options = explicit(VariationalMode::Jitter);
        options.seed = Some(seed);
        let out = format!("j{seed}");
        let result = train(&fixture, Knobs::new(&out, options)).unwrap();
        let moved = weights(&result.creature)
            .iter()
            .zip(weights(&source()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if result.accepted_epochs == 1 {
            accepted = true;
            // Gaussian draws scaled by 0.02.
            assert!(moved > 0.0 && moved < 0.12, "{moved}");
            assert!(result.best.full_mse() < result.baseline.full_mse());
            let entries = tag(&result.best_json, "variationalBackpropagation").unwrap();
            let entry = entries.split(" | ").next().unwrap();
            assert!(entry.contains("mode=jitter") && entry.contains("posterior=0.02"));
            for absent in [" kl=", " prior=", " samples="] {
                assert!(!entry.contains(absent), "{entry}");
            }
        } else {
            rejected = true;
            assert_eq!(moved, 0.0);
        }
    }
    assert!(accepted && rejected);
}

#[test]
fn a_point_estimate_passes_through_the_same_gate() {
    let fixture = Fixture::new();
    let options = explicit(VariationalMode::PointEstimate);
    let result = train(&fixture, Knobs::new("a", options.clone())).unwrap();
    assert_eq!(result.accepted_epochs, 1);
    assert!(result.best.full_mse() < result.baseline.full_mse());
    let record = &result.variational;
    assert!(record.enabled && record.contributed);
    assert!(record.noise_variance.is_some() && record.predictive.is_none());
    assert!(record.epochs[0].kl.is_none() && record.epochs[0].sampled_loss.is_some());
    // One network per minibatch: one backward pass per record.
    assert_eq!(record.usage.as_ref().unwrap().gradient_passes, 64);
    let entries = tag(&result.best_json, "variationalBackpropagation").unwrap();
    let entry = entries.split(" | ").next().unwrap();
    assert!(entry.contains("mode=pointEstimate"), "{entry}");
    assert!(entry.contains("prior=1") && entry.contains("kl=0.01"));
    assert!(!entry.contains(" samples="), "{entry}");

    let scorer = fixture.scorer("scorer", &["0.5", "0.4"]);
    let mut knobs = Knobs::new("rejected", options);
    knobs.scorer = Some(&scorer);
    knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
    let rejected = train(&fixture, knobs).unwrap();
    assert_eq!(rejected.accepted_epochs, 0);
    assert_eq!(weights(&rejected.creature), weights(&source()));

    // The CLI spells it in kebab case.
    let (record, _, _) = cli_ok(&fixture, "cli", &["--variational-mode", "point-estimate"]);
    assert_eq!(record["settings"]["mode"]["value"], "pointEstimate");
    assert_eq!(record["settings"]["mode"]["source"], "explicit");
}

#[test]
fn a_non_finite_epoch_returns_the_parent() {
    // Finite as f64 and saturating through TANH, but infinite as f32.
    let mut creature = creature_json();
    creature["synapses"][0]["weight"] = json!(1e39);
    let fixture = Fixture::with(&creature);
    let knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    let result = train(&fixture, knobs).unwrap();
    assert_eq!(result.creature.synapses[0].weight, 1e39);
    assert_eq!(weights(&result.creature)[1..], weights(&source())[1..]);
    assert_eq!(result.accepted_epochs, 0);
    assert!(result.variational.epochs[0].non_finite);
    assert_eq!(result.variational.usage.unwrap().non_finite_rollbacks, 1);
}

#[test]
fn an_abi_request_without_a_seed_draws_one_and_the_capability_is_advertised() {
    let fixture = Fixture::new();
    let mut unseeded = request(&fixture, "out", json!({}));
    unseeded.as_object_mut().unwrap().remove("seed");
    train_from_json(&unseeded.to_string()).unwrap();
    let record = read_json(&fixture.path("out/variational-run.json"));
    assert_eq!(record["settings"]["seedSource"], json!(SeedSource::Drawn));

    train_from_json(&request(&fixture, "seeded", json!({})).to_string()).unwrap();
    let record = read_json(&fixture.path("seeded/variational-run.json"));
    assert_eq!(record["settings"]["seedSource"], json!(SeedSource::RunSeed));

    let caps: Value = serde_json::from_str(&capabilities_json()).unwrap();
    assert_eq!(
        caps["capabilities"]["variational"],
        json!({
            "version": 1,
            "requestField": "variational",
            "cliFlag": "--variational-mode",
            "modes": ["ordinary", "variational", "jitter", "pointEstimate"],
            "resultFile": "variational-run.json",
        })
    );
    // Every advertised mode is a value the request field accepts.
    for mode in caps["capabilities"]["variational"]["modes"]
        .as_array()
        .unwrap()
    {
        let options: VariationalOptions =
            serde_json::from_value(json!({"mode": mode})).unwrap_or_else(|e| panic!("{mode}: {e}"));
        assert_eq!(json!(options.mode.unwrap()), *mode);
        let body = request(&fixture, "parse", json!({"mode": mode})).to_string();
        let parsed: TrainAbiRequest =
            serde_json::from_str(&body).unwrap_or_else(|e| panic!("{mode}: {e}"));
        assert_eq!(parsed.variational.mode, options.mode);
    }
}

#[test]
fn a_non_finite_epoch_still_honours_the_target_error() {
    let mut creature = creature_json();
    creature["synapses"][0]["weight"] = json!(1e39);
    let fixture = Fixture::with(&creature);
    let mut knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    knobs.epochs = 3;
    knobs.target_error = Some(1e9);
    let result = train(&fixture, knobs).unwrap();
    assert_eq!(result.variational.epochs.len(), 1);
    assert_eq!(result.completed_epochs, 0);
    let journal = fs::read_to_string(fixture.path("out/journal.jsonl")).unwrap();
    let line: Value = serde_json::from_str(journal.lines().nth(1).unwrap()).unwrap();
    assert_eq!(
        line,
        json!({
            "kind": "nonFiniteEpoch",
            "epoch": 1,
            "incumbentMse": result.baseline.full_mse().unwrap(),
        })
    );
}

#[test]
fn a_zero_error_baseline_records_the_floored_noise_variance() {
    let fixture = Fixture::with(&json!({
        "input": 2, "output": 1, "forwardOnly": true,
        "neurons": [{"type": "output", "uuid": "o1", "bias": 0.0, "squash": "IDENTITY"}],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "o1", "weight": 0.5},
            {"fromUUID": "input-1", "toUUID": "o1", "weight": 0.25}
        ]
    }));
    let bytes: Vec<u8> = [1.0f32, 2.0, 1.0, -2.0, 4.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(fixture.data.join("0.bin"), bytes).unwrap();
    let knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    let result = train(&fixture, knobs).unwrap();
    assert_eq!(result.baseline.full_mse(), Some(0.0));
    assert_eq!(result.variational.noise_variance, Some(1e-12));
}

#[test]
fn an_rmse_run_fits_the_likelihood_to_the_squared_baseline() {
    let fixture = Fixture::new();
    let mut knobs = Knobs::new("out", explicit(VariationalMode::Variational));
    knobs.cost = TrainCost::Rmse;
    let result = train(&fixture, knobs).unwrap();
    let rmse = result.baseline.full_mse().unwrap();
    assert!(rmse > 0.0 && rmse < 1.0);
    assert_eq!(result.variational.noise_variance, Some(rmse * rmse));
}

#[test]
fn usage_reports_the_memory_held_during_a_minibatch() {
    let fixture = Fixture::new();
    // Samples x (2 x 4 weights + 4 trainable) x 8 bytes.
    for (mode, bytes) in [
        (VariationalMode::Variational, 384),
        (VariationalMode::PointEstimate, 96),
        (VariationalMode::Jitter, 0),
    ] {
        let out = mode.to_string();
        train(&fixture, Knobs::new(&out, explicit(mode))).unwrap();
        let record = read_json(&fixture.path(&out).join("variational-run.json"));
        assert_eq!(record["usage"]["minibatchBytes"], bytes, "{mode}");
        assert_eq!(
            record["usage"]["memoryLimitBytes"], 1_073_741_824_u64,
            "{mode}"
        );
    }
}

/// More eligible weights than any drawn cap.
const WIDE: usize = 4200;

fn wide_fixture() -> Fixture {
    let synapses: Vec<Value> = (0..WIDE)
        .map(|i| json!({"fromUUID": format!("input-{i}"), "toUUID": "o1", "weight": 1e-4}))
        .collect();
    let fixture = Fixture::with(&json!({
        "input": WIDE, "output": 1, "forwardOnly": true,
        "neurons": [{"type": "output", "uuid": "o1", "bias": 0.0, "squash": "IDENTITY"}],
        "synapses": synapses,
    }));
    let bytes: Vec<u8> = (0..8 * (WIDE + 1))
        .flat_map(|i| ((i % 7) as f32 * 0.01).to_le_bytes())
        .collect();
    fs::write(fixture.data.join("0.bin"), bytes).unwrap();
    fixture
}

#[test]
fn an_explicit_fraction_raises_a_drawn_cap_and_no_other() {
    let fixture = wide_fixture();
    let run = |out: &str, trainable_fraction, max_weights, seed| {
        let options = VariationalOptions {
            mode: Some(VariationalMode::Jitter),
            posterior_scale: Some(0.001),
            trainable_fraction,
            max_weights,
            seed: Some(seed),
            ..VariationalOptions::default()
        };
        let drawn = resolve_settings(
            &VariationalOptions {
                seed: Some(seed),
                ..VariationalOptions::default()
            },
            7,
        )
        .unwrap()
        .max_weights
        .value;
        assert!(drawn < WIDE);
        train(&fixture, Knobs::new(out, options)).unwrap();
        let record = read_json(&fixture.path(out).join("variational-run.json"));
        (record, drawn)
    };

    let (record, drawn) = run("raised", Some(1.0), None, 3);
    assert_eq!(record["coverage"]["trainableWeights"], WIDE);
    assert_eq!(record["coverage"]["limitedByMaxWeights"], false);
    assert_eq!(record["settings"]["maxWeights"]["value"], WIDE);
    assert_eq!(record["settings"]["maxWeights"]["source"], "constrained");
    assert_eq!(
        record["settings"]["maxWeights"]["note"],
        format!("drew {drawn}; raised to honour the explicit trainableFraction")
    );

    let (record, _) = run("capped", Some(1.0), Some(1024), 3);
    assert_eq!(record["coverage"]["trainableWeights"], 1024);
    assert_eq!(record["settings"]["maxWeights"]["source"], "explicit");

    let seed = seed_drawing(|s| s.trainable_fraction.value == 1.0);
    let (record, drawn) = run("drawn", None, None, seed);
    assert_eq!(record["coverage"]["trainableWeights"], drawn);
    assert_eq!(record["coverage"]["limitedByMaxWeights"], true);
    assert_eq!(record["settings"]["maxWeights"]["source"], "drawn");
}

#[test]
fn a_zero_learning_rate_moves_nothing() {
    let fixture = Fixture::new();
    for (out, mode) in [("v", "variational"), ("p", "point-estimate")] {
        let args = [
            "--seed",
            "7",
            "--learning-rate",
            "0",
            "--variational-mode",
            mode,
        ];
        let (record, best, _) = cli_ok(&fixture, out, &args);
        assert_eq!(record["acceptedEpochs"], 0, "{mode}");
        assert_eq!(record["completedEpochs"], 1, "{mode}");
        let best = parse_creature_json(&best).unwrap();
        assert_eq!(weights(&best), weights(&source()), "{mode}");
    }
}

#[test]
fn the_record_names_the_run_options_a_mode_does_not_use() {
    let fixture = Fixture::new();
    let unused = |mode| {
        let out = format!("{mode}");
        let result = train(&fixture, Knobs::new(&out, explicit(mode))).unwrap();
        result.variational.unused_run_options
    };
    assert!(unused(VariationalMode::Ordinary).is_empty());
    let fitted = unused(VariationalMode::Variational);
    for name in [
        "stepScale",
        "maxBacktracks",
        "sparseRatio",
        "learningRate (only its schedule, or zero, has an effect)",
    ] {
        assert!(fitted.iter().any(|n| n == name), "{name}: {fitted:?}");
    }
    let jitter = unused(VariationalMode::Jitter);
    assert!(jitter.iter().any(|n| n == "learningRate"), "{jitter:?}");
}

#[test]
fn an_unseeded_capped_run_replays_from_its_two_seeds() {
    let fixture = Fixture::new();
    let mode = [
        "--variational-mode",
        "variational",
        "--max-records",
        "40",
        "--learning-rate",
        "1.0",
    ];
    let (first, first_best, _) = cli_ok(&fixture, "a", &mode);
    let run_seed = first["runSeed"].to_string();
    let seed = first["settings"]["seed"].to_string();
    let mut args = mode.to_vec();
    args.extend(["--seed", &run_seed, "--variational-seed", &seed]);
    let flags = [
        ("--variational-trainable-fraction", "trainableFraction"),
        ("--variational-prior-scale", "priorScale"),
        ("--variational-posterior-scale", "posteriorScale"),
        ("--variational-kl-strength", "klStrength"),
        ("--variational-samples", "samples"),
        ("--variational-max-weights", "maxWeights"),
    ];
    let recorded = flags.map(|(_, name)| first["settings"][name]["value"].to_string());
    for ((flag, _), value) in flags.iter().zip(&recorded) {
        args.extend([*flag, value.as_str()]);
    }
    let (second, second_best, _) = cli_ok(&fixture, "b", &args);
    assert_eq!(first["settings"]["seedSource"], "drawn");
    assert_eq!(second["runId"], first["runId"]);
    assert_eq!(
        weights(&parse_creature_json(&second_best).unwrap()),
        weights(&parse_creature_json(&first_best).unwrap())
    );
}

#[test]
fn an_io_error_in_the_diagnostics_fails_the_run_and_keeps_the_result() {
    let fixture = Fixture::new();
    let held = fixture.path("held");
    write_records(&held, 5);
    let best = fixture.path("out/best.json");
    let journal = fixture.path("out/journal.jsonl");
    let deadline = Deadline::with_clock(u64::MAX, || {
        if best.exists() && journal.exists() && held.exists() {
            fs::remove_dir_all(&held).unwrap();
        }
        0
    });
    let mut options = explicit(VariationalMode::Variational);
    options.held_out = Some(held.clone());
    let err = train_within(&fixture, Knobs::new("out", options), Some(&deadline)).unwrap_err();
    assert_eq!(err, "MSE: no training records scored");
    assert!(best.exists() && journal.exists());
    let record = read_json(&fixture.path("out/variational-run.json"));
    assert_eq!(record["status"], "incomplete");
    assert_eq!(record["acceptedEpochs"], 1);
    assert_eq!(record["attempts"], 1);
    assert_eq!(record["outcome"], "acceptedUnverified");
}

const NON_ORDINARY: [VariationalMode; 3] = [
    VariationalMode::Variational,
    VariationalMode::Jitter,
    VariationalMode::PointEstimate,
];

#[test]
fn the_weight_caps_bind_every_non_ordinary_mode() {
    let fixture = Fixture::new();
    let before = weights(&source());
    for mode in NON_ORDINARY {
        let out = format!("zero-{mode}");
        let (_, best, _) = cli_ok(
            &fixture,
            &out,
            &[
                "--variational-mode",
                match mode {
                    VariationalMode::PointEstimate => "point-estimate",
                    VariationalMode::Jitter => "jitter",
                    _ => "variational",
                },
                "--maximum-weight-adjustment-scale",
                "0",
            ],
        );
        assert_eq!(weights(&parse_creature_json(&best).unwrap()), before);

        let run = |cap: f64, limit: f64| {
            let out = format!("cap-{mode}-{cap}-{limit}");
            let mut knobs = Knobs::new(&out, explicit(mode));
            knobs.maximum_weight_adjustment_scale = cap;
            knobs.limit_weight_scale = limit;
            // A scorer that always improves, so the proposal is exported.
            let scorer = fixture.scorer(&format!("s-{out}"), &["0.1", "0.9"]);
            knobs.scorer = Some(&scorer);
            knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
            weights(&train(&fixture, knobs).unwrap().creature)
        };
        let after = run(1e-3, 100_000.0);
        assert!(
            after
                .iter()
                .zip(&before)
                .all(|(a, b)| (a - b).abs() <= 1e-3 + 1e-12),
            "{mode}: {after:?}"
        );
        assert_ne!(after, before, "{mode}");
        let limited = run(10.0, 0.05);
        assert!(
            limited.iter().all(|w| w.abs() <= 0.05),
            "{mode}: {limited:?}"
        );
    }
}

#[test]
fn a_deadline_in_candidate_evaluation_leaves_an_unjudged_attempt() {
    let fixture = Fixture::new();
    let mut seen = false;
    for tick in 1..400 {
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(tick, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let out = format!("unjudged-{tick}");
        let scorer = fixture.scorer(&format!("s-{out}"), &["0.1", "0.9"]);
        let mut knobs = Knobs::new(&out, VariationalOptions::ordinary());
        knobs.scorer = Some(&scorer);
        knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
        let result = train_within(&fixture, knobs, Some(&deadline)).unwrap();
        if matches!(
            result.status,
            TrainStatus::TimedOut {
                phase: TimeoutPhase::CandidateEvaluation,
                ..
            }
        ) {
            let record = result.variational;
            assert_eq!((record.attempts, record.unjudged_attempts), (1, 1));
            assert_eq!(record.outcome, RunOutcome::Unjudged);
            seen = true;
            break;
        }
    }
    assert!(seen, "no tick cut the candidate evaluation");
}

#[test]
fn a_deadline_on_a_second_backtrack_counts_the_first() {
    let fixture = Fixture::new();
    let mut seen = false;
    for tick in 1..600 {
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(tick, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let out = format!("backtrack-{tick}");
        // The scorer never improves, so every attempt is judged and rejected.
        let scorer = fixture.scorer(&format!("s-{out}"), &["0.5", "0.1"]);
        let mut knobs = Knobs::new(&out, VariationalOptions::ordinary());
        knobs.scorer = Some(&scorer);
        knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
        knobs.max_backtracks = 3;
        let record = train_within(&fixture, knobs, Some(&deadline))
            .unwrap()
            .variational;
        if record.unjudged_attempts == 1 && record.attempts == 2 {
            assert_eq!(record.outcome, RunOutcome::Rejected);
            seen = true;
            break;
        }
    }
    assert!(seen, "no tick cut the second attempt");
}

#[test]
fn accepting_an_epoch_that_moved_no_weight_is_no_contribution() {
    let fixture = Fixture::new();
    let (record, best, _) = cli_ok(
        &fixture,
        "out",
        &[
            "--seed",
            "7",
            "--variational-mode",
            "variational",
            "--accept-always",
            "--learning-rate",
            "0",
        ],
    );
    assert_eq!(record["acceptedEpochs"], 1);
    assert_eq!(
        weights(&parse_creature_json(&best).unwrap()),
        weights(&source())
    );
    assert_eq!(record["contributed"], false);
    assert_eq!(
        tag(&best, "variationalBackpropagation").as_deref(),
        Some(INHERITED)
    );
}

#[test]
fn a_scorer_guided_run_cut_after_a_minibatch_is_unjudged() {
    let fixture = Fixture::new();
    let scorer = fixture.scorer("scorer", &["0.5"]);
    let run = |tick: u64| {
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(tick, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let out = format!("cut-{tick}");
        let mut knobs = Knobs::new(&out, explicit(VariationalMode::Variational));
        knobs.scorer = Some(&scorer);
        knobs.acceptance = AcceptanceMode::Scorer(ScorerAcceptance::default());
        train_within(&fixture, knobs, Some(&deadline)).unwrap()
    };
    // The first cut that leaves a candidate: one full minibatch was completed.
    let result = (1..100)
        .map(run)
        .find(|result| {
            matches!(
                result.status,
                TrainStatus::TimedOut {
                    phase: TimeoutPhase::Accumulation,
                    ..
                }
            ) && result.variational.attempts > 0
        })
        .expect("a tick cuts the accumulation after a minibatch");
    let record = &result.variational;
    assert_eq!((record.attempts, record.unjudged_attempts), (1, 1));
    assert_eq!(record.outcome, RunOutcome::Unjudged);
    assert_eq!(record.accepted_epochs, 0);
    assert!(!record.contributed);
    assert_eq!(weights(&result.creature), weights(&source()));
}
