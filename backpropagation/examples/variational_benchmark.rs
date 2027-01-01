//! Reproducible benchmark of Bayes by Backprop weights (issue #248).
//!
//! Runs paired `train` processes through the standalone CLI, each set sharing
//! one starting creature, corpus, seed and budget. Four arms:
//!
//! - `ordinary`: the existing trainer.
//! - `jitter`: matched random weight noise, no gradient.
//! - `point-estimate`: Bayes by Backprop's optimiser (minibatch Adam on exact
//!   gradients, KL mean term) with no weight noise.
//! - `variational`: Bayes by Backprop.
//!
//! Two generated fixtures are used:
//!
//! - `plateau`: a learnable target, starting from a creature already matured by
//!   the ordinary trainer.
//! - `negative-control`: a target that is pure noise, starting from (nearly)
//!   the best constant. Any verified win here is luck or overfitting.
//!
//! The example is also its own scorer: given exactly two existing directories
//! (`<creature-dir> <training-data-dir>`) it scores every creature over the
//! whole corpus with `neat_core::score` and prints one JSON line.
//!
//! Every comparison is paired seed by seed: one arm beats another only with
//! more wins than losses and a two-sided sign test p < 0.05, ties dropped.
//! The verdict is a null result unless variational beats both `ordinary` and
//! `jitter` on verified gain. It then credits the weight distribution only if
//! variational also beats `point-estimate` on both verified gain and held-out
//! error; failing that, it credits the optimiser only if `point-estimate`
//! itself beats both `ordinary` and `jitter`, and otherwise credits neither.
//! Held-out error is compared because verified gain is scored on the training
//! corpus.
//!
//! ```text
//! cargo build --release -p neat_ai_backpropagation && cargo run --release \
//!   -p neat_ai_backpropagation --example variational_benchmark -- \
//!   [--out DIR] [--scorer PATH] [--trainer PATH] [--pairs N] [--epochs E]
//! ```

use clap::Parser;
use neat_core::score::{calculate_score, complexity_penalty, compute_score_components};
use neat_core::{compile_creature, parse_creature_json};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Growth cost the built-in scorer charges per unit of complexity.
const GROWTH_COST: f64 = 1e-7;
const INPUTS: usize = 2;
const HIDDEN: usize = 6;
const TRAIN_FILES: usize = 4;
const RECORDS_PER_FILE: usize = 250;
const HELD_OUT_RECORDS: usize = 1000;
const MAX_RECORDS: &str = "400";
const MATURE_EPOCHS: &str = "60";
const ARMS: [&str; 4] = ["ordinary", "jitter", "point-estimate", "variational"];
/// Significance level of the paired sign test.
const ALPHA: f64 = 0.05;
/// Most pairs for which the sign test's counts stay exact in `u128`.
const MAX_PAIRS: u64 = 120;

#[derive(Debug, Parser)]
#[command(about = "Paired ordinary / jitter / point-estimate / variational benchmark")]
struct Args {
    /// Output directory; only its two fixture subdirectories are recreated.
    #[arg(long, default_value = ".backprop/variational-benchmark")]
    out: PathBuf,
    /// Scorer binary (default: this example's built-in scorer).
    #[arg(long)]
    scorer: Option<PathBuf>,
    /// Trainer binary (default: the release `neat_ai_backpropagation`).
    #[arg(long)]
    trainer: Option<PathBuf>,
    /// Seeds 1..=N, each run by every arm.
    #[arg(long, default_value_t = 24, value_parser = clap::value_parser!(u64).range(1..=MAX_PAIRS))]
    pairs: u64,
    /// Epochs per arm run.
    #[arg(long, default_value_t = 8)]
    epochs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fixture {
    Plateau,
    NegativeControl,
}

impl Fixture {
    fn name(self) -> &'static str {
        match self {
            Self::Plateau => "plateau",
            Self::NegativeControl => "negative-control",
        }
    }
}

/// Paths and budgets shared by every run.
struct Bench {
    trainer: PathBuf,
    scorer: PathBuf,
    out: PathBuf,
    pairs: u64,
    epochs: u64,
}

/// What one `variational-run.json` reports.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Run {
    seed: u64,
    attempts: u64,
    accepted_epochs: u64,
    gradient_passes: Option<u64>,
    scorer_runs: u64,
    training_ms: f64,
    process_peak_rss_kb: Option<u64>,
    verified_winner: bool,
    score_gain: Option<f64>,
    parent_error: f64,
    clone_error: f64,
    predictive: Option<Predictive>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
struct Predictive {
    posterior_predictive_mse: f64,
    mean_weight_mse: f64,
    predictive_std: f64,
}

impl Run {
    /// Score gain that counts: a verified winner's, otherwise zero.
    fn verified_gain(&self) -> f64 {
        match (self.verified_winner, self.score_gain) {
            (true, Some(gain)) => gain,
            _ => 0.0,
        }
    }
}

/// One table row.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ArmSummary {
    arm: &'static str,
    runs: usize,
    attempts: u64,
    accepted: u64,
    verified_wins: usize,
    total_verified_gain: f64,
    verified_gain_per_hour: f64,
    wins_per_hour: f64,
    mean_elapsed_ms: f64,
    overhead_vs_ordinary: f64,
    peak_rss_mb: Option<f64>,
    held_out_parent_error: f64,
    held_out_mean_clone_error: f64,
    posterior_predictive_mse: Option<f64>,
    mean_weight_mse: Option<f64>,
    predictive_std: Option<f64>,
    per_run: Vec<Run>,
}

/// Seed-by-seed tally from the subject's side.
#[derive(Debug, Default, Clone, Copy, Serialize)]
struct Paired {
    wins: usize,
    ties: usize,
    losses: usize,
}

impl Paired {
    fn add(&mut self, outcome: std::cmp::Ordering) {
        match outcome {
            std::cmp::Ordering::Greater => self.wins += 1,
            std::cmp::Ordering::Equal => self.ties += 1,
            std::cmp::Ordering::Less => self.losses += 1,
        }
    }

    fn p_value(self) -> f64 {
        sign_test(self.wins, self.losses)
    }

    /// More wins than losses, and unlikely to be a fair coin.
    fn majority(self) -> bool {
        self.wins > self.losses && self.p_value() < ALPHA
    }
}

/// Two-sided exact sign test of `wins` against `losses` (ties already dropped).
fn sign_test(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    // Row `n` of Pascal's triangle, in integers.
    let mut row = vec![1u128];
    for _ in 0..n {
        let inner = row.windows(2).map(|pair| pair[0] + pair[1]);
        row = std::iter::once(1)
            .chain(inner)
            .chain(std::iter::once(1))
            .collect();
    }
    let tail: u128 = row[..=wins.min(losses)].iter().sum();
    (2.0 * tail as f64 / 2f64.powi(n as i32)).min(1.0)
}

/// What a fixture's numbers support.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
enum Finding {
    /// Variational does not beat both ordinary and jitter.
    Null,
    /// It does, but so does the same optimiser without noise, which
    /// variational does not beat.
    Optimiser,
    /// It beats the point estimate too, on gain and held-out error.
    Distribution,
    /// It beats ordinary and jitter, but neither cause can be credited.
    Unresolved,
}

/// Paired tallies from the first-named arm's side (a held-out win is a lower
/// error).
#[derive(Debug, Clone, Copy)]
struct Evidence {
    gain_vs_ordinary: Paired,
    gain_vs_jitter: Paired,
    gain_vs_point: Paired,
    held_out_vs_point: Paired,
    point_gain_vs_ordinary: Paired,
    point_gain_vs_jitter: Paired,
}

fn finding(e: &Evidence) -> Finding {
    if !(e.gain_vs_ordinary.majority() && e.gain_vs_jitter.majority()) {
        Finding::Null
    } else if e.gain_vs_point.majority() && e.held_out_vs_point.majority() {
        Finding::Distribution
    } else if e.point_gain_vs_ordinary.majority() && e.point_gain_vs_jitter.majority() {
        Finding::Optimiser
    } else {
        Finding::Unresolved
    }
}

/// Seed-by-seed held-out error, variational minus point estimate.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct HeldOutPaired {
    /// A win is a lower held-out error.
    #[serde(flatten)]
    tally: Paired,
    sign_test_p: f64,
    mean_difference: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GainPaired {
    subject: &'static str,
    control: &'static str,
    #[serde(flatten)]
    tally: Paired,
    sign_test_p: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FixtureSummary {
    fixture: &'static str,
    arms: Vec<ArmSummary>,
    paired_verified_gain: Vec<GainPaired>,
    held_out_vs_point_estimate: HeldOutPaired,
    finding: Finding,
    verdict: String,
}

fn main() -> ExitCode {
    let raw: Vec<OsString> = std::env::args_os().skip(1).collect();
    let result = match scorer_role(&raw) {
        Some((creatures, data)) => score_directory(creatures, data),
        None => benchmark(&Args::parse()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("variational_benchmark: {err}");
            ExitCode::FAILURE
        }
    }
}

// ---- Scorer role ----

/// The scorer role is exactly two arguments, both existing directories.
fn scorer_role(args: &[OsString]) -> Option<(&Path, &Path)> {
    match args {
        [a, b] if Path::new(a).is_dir() && Path::new(b).is_dir() => {
            Some((Path::new(a), Path::new(b)))
        }
        _ => None,
    }
}

/// Score every `.json` creature in `creatures` over the full corpus.
fn score_directory(creatures: &Path, data: &Path) -> Result<(), String> {
    let mut scores = BTreeMap::new();
    for entry in fs::read_dir(creatures).map_err(at(creatures))? {
        let path = entry.map_err(at(creatures))?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("{}: unusable file name", path.display()))?;
        scores.insert(stem.to_string(), score_file(&path, data)?);
    }
    if scores.is_empty() {
        return Err(format!("{}: no creatures to score", creatures.display()));
    }
    println!("{}", json!(scores));
    Ok(())
}

fn score_file(path: &Path, data: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(at(path))?;
    let creature = parse_creature_json(&text).map_err(at(path))?;
    let mut network = compile_creature(&creature).map_err(at(path))?;
    let (error, _) = neat_ai_backpropagation::compute_mse(&creature, &mut network, data, None)?;
    let components = compute_score_components(&creature).map_err(at(path))?;
    let score = calculate_score(
        error,
        &components,
        GROWTH_COST,
        creature.semantic_version.as_deref(),
    )
    .map_err(at(path))?;
    Ok(json!({
        "score": score,
        "error": error,
        "complexityPenalty": complexity_penalty(&components, GROWTH_COST),
    }))
}

/// Prefix an error with the path it concerns.
fn at<E: std::fmt::Display>(path: &Path) -> impl Fn(E) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

// ---- Fixtures ----

/// Roughly Gaussian noise: twelve uniforms summed have unit variance.
fn noise(rng: &mut StdRng) -> f32 {
    (0..12).map(|_| rng.random::<f32>()).sum::<f32>() - 6.0
}

/// One record: the inputs, then the target.
fn record(fixture: Fixture, rng: &mut StdRng) -> [f32; INPUTS + 1] {
    let x0: f32 = rng.random_range(-1.0..1.0);
    let x1: f32 = rng.random_range(-1.0..1.0);
    let y = match fixture {
        Fixture::Plateau => (2.5 * x0).sin() * 0.6 + 0.4 * x0 * x1 + 0.05 * noise(rng),
        Fixture::NegativeControl => 0.25 + 0.3 * noise(rng),
    };
    [x0, x1, y]
}

/// Write `files` corpus files into `dir`, returning the mean target.
fn write_corpus(
    fixture: Fixture,
    dir: &Path,
    files: usize,
    records: usize,
    seed: u64,
) -> Result<f64, String> {
    fs::create_dir_all(dir).map_err(at(dir))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut target_sum = 0.0;
    for file in 0..files {
        let mut bytes = Vec::with_capacity(records * (INPUTS + 1) * 4);
        for _ in 0..records {
            let values = record(fixture, &mut rng);
            target_sum += f64::from(values[INPUTS]);
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        let path = dir.join(format!("{file}.bin"));
        fs::write(&path, bytes).map_err(at(&path))?;
    }
    Ok(target_sum / (files * records) as f64)
}

/// 2 inputs → 6 TANH → 1 IDENTITY. With `constant`, the output weights are
/// tiny (not zero) and its bias is that value.
fn creature(seed: u64, constant: Option<f64>) -> Value {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut small = || rng.random_range(-0.5..0.5_f64);
    let mut neurons: Vec<Value> = (0..HIDDEN)
        .map(|h| json!({"type": "hidden", "uuid": format!("h{h}"), "bias": small(), "squash": "TANH"}))
        .collect();
    let bias = constant.unwrap_or_else(&mut small);
    neurons.push(json!({"type": "output", "uuid": "o1", "bias": bias, "squash": "IDENTITY"}));
    // Emitted in (from, to) neuron-index order, the sort neat-core enforces.
    let mut synapses = Vec::new();
    for i in 0..INPUTS {
        for h in 0..HIDDEN {
            synapses.push(json!({
                "fromUUID": format!("input-{i}"), "toUUID": format!("h{h}"), "weight": small()
            }));
        }
    }
    for h in 0..HIDDEN {
        let weight = if constant.is_some() { 1e-4 } else { small() };
        synapses.push(json!({"fromUUID": format!("h{h}"), "toUUID": "o1", "weight": weight}));
    }
    json!({
        "semanticVersion": "4.0.0",
        "forwardOnly": true,
        "input": INPUTS,
        "output": 1,
        "neurons": neurons,
        "synapses": synapses,
    })
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(at(path))?;
    fs::write(path, text + "\n").map_err(at(path))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(at(path))?;
    serde_json::from_str(&text).map_err(at(path))
}

/// Recreate the fixture directory with its corpora and shared starting creature.
fn prepare(bench: &Bench, fixture: Fixture) -> Result<PathBuf, String> {
    let dir = bench.out.join(fixture.name());
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(at(&dir))?;
    }
    let seed = match fixture {
        Fixture::Plateau => 1_000,
        Fixture::NegativeControl => 2_000,
    };
    let mean = write_corpus(
        fixture,
        &dir.join("train"),
        TRAIN_FILES,
        RECORDS_PER_FILE,
        seed,
    )?;
    write_corpus(
        fixture,
        &dir.join("held-out"),
        1,
        HELD_OUT_RECORDS,
        seed + 1,
    )?;
    let start = dir.join("start.json");
    match fixture {
        Fixture::Plateau => mature(bench, &dir, &creature(seed + 2, None), &start)?,
        Fixture::NegativeControl => write_json(&start, &creature(seed + 2, Some(mean)))?,
    }
    Ok(dir)
}

/// Train `initial` with the ordinary trainer and keep its untagged `best.json`.
fn mature(bench: &Bench, dir: &Path, initial: &Value, start: &Path) -> Result<(), String> {
    let initial_path = dir.join("initial.json");
    write_json(&initial_path, initial)?;
    let output_dir = dir.join("mature");
    let mut command = Command::new(&bench.trainer);
    command
        .arg("train")
        .arg(&initial_path)
        .arg(dir.join("train"))
        .args(["--variational-mode", "ordinary", "--epochs", MATURE_EPOCHS])
        .args(["--learning-rate", "1.0", "--step-scale", "0.1"])
        .arg("--output-dir")
        .arg(&output_dir);
    run_child(command)?;
    let best_path = output_dir.join("best.json");
    let mut best = read_json(&best_path)?;
    best.as_object_mut()
        .ok_or_else(|| format!("{}: not a JSON object", best_path.display()))?
        .remove("tags");
    write_json(start, &best)
}

// ---- Arm runs ----

fn run_child(mut command: Command) -> Result<(), String> {
    let output = command
        .output()
        .map_err(|e| format!("failed to spawn {command:?}: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{command:?} failed ({}):\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn run_arm(bench: &Bench, dir: &Path, seed: u64, arm: &str) -> Result<Run, String> {
    let output_dir = dir.join(format!("seed-{seed}")).join(arm);
    let mut command = Command::new(&bench.trainer);
    command
        .arg("train")
        .arg(dir.join("start.json"))
        .arg(dir.join("train"))
        .args(["--epochs", &bench.epochs.to_string()])
        .args(["--max-records", MAX_RECORDS])
        .args(["--seed", &seed.to_string()])
        .args(["--learning-rate", "1.0"])
        .arg("--scorer")
        .arg(&bench.scorer)
        .args(["--variational-mode", arm])
        .args(["--variational-trainable-fraction", "1"])
        .arg("--variational-held-out")
        .arg(dir.join("held-out"))
        .arg("--output-dir")
        .arg(&output_dir);
    run_child(command)?;
    let path = output_dir.join("variational-run.json");
    parse_run(&read_json(&path)?, seed, arm).map_err(at(&path))
}

/// The value at a dotted `key`; absent is an error, `null` is returned.
fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value, String> {
    key.split('.')
        .try_fold(value, |v, part| v.get(part))
        .ok_or_else(|| format!("missing required key `{key}`"))
}

fn number(value: &Value, key: &str) -> Result<f64, String> {
    field(value, key)?
        .as_f64()
        .ok_or_else(|| format!("key `{key}` is not a number"))
}

fn count(value: &Value, key: &str) -> Result<u64, String> {
    field(value, key)?
        .as_u64()
        .ok_or_else(|| format!("key `{key}` is not a non-negative integer"))
}

/// Apply `read` unless the value at `key` is `null`.
fn nullable<T>(
    value: &Value,
    key: &str,
    read: fn(&Value, &str) -> Result<T, String>,
) -> Result<Option<T>, String> {
    if field(value, key)?.is_null() {
        return Ok(None);
    }
    read(value, key).map(Some)
}

fn predictive(value: &Value, key: &str) -> Result<Predictive, String> {
    Ok(Predictive {
        posterior_predictive_mse: number(value, &format!("{key}.posteriorPredictiveMse"))?,
        mean_weight_mse: number(value, &format!("{key}.meanWeightMse"))?,
        predictive_std: number(value, &format!("{key}.predictiveStd"))?,
    })
}

fn parse_run(value: &Value, seed: u64, arm: &str) -> Result<Run, String> {
    // Only the ordinary trainer may report no sampling usage.
    let gradient_passes = if arm == "ordinary" && field(value, "usage")?.is_null() {
        None
    } else {
        Some(count(value, "usage.gradientPasses")?)
    };
    let verified_winner = field(value, "verifiedWinner")?
        .as_bool()
        .ok_or("key `verifiedWinner` is not a boolean")?;
    let score_gain = nullable(value, "scoreGain", number)?;
    if verified_winner && score_gain.is_none() {
        return Err("a verified winner has a null `scoreGain`".into());
    }
    Ok(Run {
        seed,
        attempts: count(value, "attempts")?,
        accepted_epochs: count(value, "acceptedEpochs")?,
        gradient_passes,
        scorer_runs: count(value, "scorerRuns")?,
        training_ms: number(value, "trainingMs")?,
        process_peak_rss_kb: nullable(value, "processPeakRssKb", count)?,
        verified_winner,
        score_gain,
        parent_error: number(value, "heldOut.parentError")?,
        clone_error: number(value, "heldOut.cloneError")?,
        predictive: nullable(value, "heldOut.predictive", predictive)?,
    })
}

// ---- Reporting ----

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    (n > 0).then_some(sum / n as f64)
}

fn summarise(arm: &'static str, runs: Vec<Run>, ordinary_mean_ms: f64) -> ArmSummary {
    let n = runs.len() as f64;
    let training_ms: f64 = runs.iter().map(|r| r.training_ms).sum();
    // A sub-millisecond total must not divide by zero.
    let hours = training_ms.max(1.0) / 3_600_000.0;
    let verified_wins = runs.iter().filter(|r| r.verified_winner).count();
    let total_verified_gain: f64 = runs.iter().map(Run::verified_gain).sum();
    let predictives = || runs.iter().filter_map(|r| r.predictive);
    ArmSummary {
        arm,
        runs: runs.len(),
        attempts: runs.iter().map(|r| r.attempts).sum(),
        accepted: runs.iter().map(|r| r.accepted_epochs).sum(),
        verified_wins,
        total_verified_gain,
        verified_gain_per_hour: total_verified_gain / hours,
        wins_per_hour: verified_wins as f64 / hours,
        mean_elapsed_ms: training_ms / n,
        overhead_vs_ordinary: training_ms / n / ordinary_mean_ms.max(1.0),
        peak_rss_mb: runs
            .iter()
            .filter_map(|r| r.process_peak_rss_kb)
            .max()
            .map(|kb| kb as f64 / 1024.0),
        held_out_parent_error: runs.iter().map(|r| r.parent_error).sum::<f64>() / n,
        held_out_mean_clone_error: runs.iter().map(|r| r.clone_error).sum::<f64>() / n,
        posterior_predictive_mse: mean(predictives().map(|p| p.posterior_predictive_mse)),
        mean_weight_mse: mean(predictives().map(|p| p.mean_weight_mse)),
        predictive_std: mean(predictives().map(|p| p.predictive_std)),
        per_run: runs,
    }
}

/// Per-seed verified gain; both arms' runs are in seed order.
fn paired(subject: &ArmSummary, control: &ArmSummary) -> GainPaired {
    let mut tally = Paired::default();
    for (s, c) in subject.per_run.iter().zip(&control.per_run) {
        tally.add(s.verified_gain().total_cmp(&c.verified_gain()));
    }
    GainPaired {
        subject: subject.arm,
        control: control.arm,
        tally,
        sign_test_p: tally.p_value(),
    }
}

/// Per-seed held-out clone error; the lower error wins.
fn paired_held_out(subject: &ArmSummary, control: &ArmSummary) -> HeldOutPaired {
    let pairs = || subject.per_run.iter().zip(&control.per_run);
    let mut tally = Paired::default();
    for (s, c) in pairs() {
        tally.add(c.clone_error.total_cmp(&s.clone_error));
    }
    HeldOutPaired {
        tally,
        sign_test_p: tally.p_value(),
        mean_difference: mean(pairs().map(|(s, c)| s.clone_error - c.clone_error))
            .unwrap_or_default(),
    }
}

/// `arms` are in [`ARMS`] order.
fn verdict(fixture: Fixture, arms: &[ArmSummary; 4], finding: Finding) -> String {
    let [ordinary, jitter, point, variational] = arms;
    let gains = format!(
        "variational {:.3e}, point-estimate {:.3e}, ordinary {:.3e}, jitter {:.3e}",
        variational.total_verified_gain,
        point.total_verified_gain,
        ordinary.total_verified_gain,
        jitter.total_verified_gain,
    );
    let mut text = match finding {
        Finding::Null => format!(
            "Variational does not reliably beat both ordinary and jitter seed by seed: null \
             result. Total verified gain: {gains}."
        ),
        Finding::Optimiser => format!(
            "Variational and point-estimate each beat ordinary and jitter on a majority of \
             pairs ({gains}), but variational does not beat point-estimate on a majority of \
             pairs in both verified gain and held-out error. The improvement is attributable \
             to the minibatch optimiser; there is no evidence that the weight distribution \
             helped. Null result for the Bayesian question."
        ),
        Finding::Distribution => format!(
            "Variational beats ordinary and jitter ({gains}) and beats point-estimate on a \
             majority of {} pairs in both verified gain and held-out error: evidence for the \
             weight distribution on this fixture.",
            variational.runs
        ),
        Finding::Unresolved => format!(
            "Variational is ahead of ordinary and jitter seed by seed ({gains}), but neither \
             the optimiser nor the weight distribution can be credited: there is no evidence \
             for the distribution."
        ),
    };
    if fixture == Fixture::NegativeControl {
        let held_out: Vec<String> = arms
            .iter()
            .map(|a| {
                let fell = a.held_out_mean_clone_error < a.held_out_parent_error;
                let word = if fell { "fell" } else { "did not fall" };
                format!("{} {word}", a.arm)
            })
            .collect();
        text += &format!(
            " The target is pure noise, so any verified win is luck or overfitting; \
             held-out error: {}.",
            held_out.join(", ")
        );
    }
    text
}

fn or_na(value: Option<f64>, format: impl Fn(f64) -> String) -> String {
    value.map_or_else(|| "n/a".into(), format)
}

fn print_fixture(summary: &FixtureSummary) {
    println!("\n## {}\n", summary.fixture);
    println!(
        "| arm | runs | attempts | accepted | verified wins | total verified gain \
         | gain/hour | wins/hour | mean ms | overhead | peak RSS MB \
         | held-out parent → clone | predictive MSE | predictive std |"
    );
    println!("|{}", " --- |".repeat(14));
    for a in &summary.arms {
        println!(
            "| {} | {} | {} | {} | {} | {:.3e} | {:.3e} | {:.1} | {:.0} | {:.2}x | {} \
             | {:.6} → {:.6} | {} | {} |",
            a.arm,
            a.runs,
            a.attempts,
            a.accepted,
            a.verified_wins,
            a.total_verified_gain,
            a.verified_gain_per_hour,
            a.wins_per_hour,
            a.mean_elapsed_ms,
            a.overhead_vs_ordinary,
            or_na(a.peak_rss_mb, |v| format!("{v:.1}")),
            a.held_out_parent_error,
            a.held_out_mean_clone_error,
            or_na(a.posterior_predictive_mse, |v| format!("{v:.6}")),
            or_na(a.predictive_std, |v| format!("{v:.3e}")),
        );
    }
    println!();
    for p in &summary.paired_verified_gain {
        println!(
            "Paired, {} minus {} (per-seed verified gain): \
             {} wins / {} ties / {} losses, sign test p = {:.3e}.",
            p.subject, p.control, p.tally.wins, p.tally.ties, p.tally.losses, p.sign_test_p
        );
    }
    let h = &summary.held_out_vs_point_estimate;
    println!(
        "Paired, variational minus point-estimate (per-seed held-out error; a win is lower): \
         {} wins / {} ties / {} losses, sign test p = {:.3e}, mean difference {:+.3e}.",
        h.tally.wins, h.tally.ties, h.tally.losses, h.sign_test_p, h.mean_difference
    );
    println!("\nVerdict: {}", summary.verdict);
}

fn run_fixture(bench: &Bench, fixture: Fixture) -> Result<FixtureSummary, String> {
    let dir = prepare(bench, fixture)?;
    let mut runs: [Vec<Run>; 4] = Default::default();
    for seed in 1..=bench.pairs {
        for (arm, arm_runs) in ARMS.iter().zip(&mut runs) {
            eprintln!("{}: seed {seed}, {arm}", fixture.name());
            arm_runs.push(run_arm(bench, &dir, seed, arm)?);
        }
    }
    let ordinary_ms = mean(runs[0].iter().map(|r| r.training_ms)).unwrap_or_default();
    let mut names = ARMS.iter();
    let arms = runs.map(|r| summarise(names.next().expect("one name per arm"), r, ordinary_ms));
    let [ordinary, jitter, point, variational] = &arms;
    let paired_verified_gain = vec![
        paired(variational, ordinary),
        paired(variational, jitter),
        paired(variational, point),
        paired(point, ordinary),
        paired(point, jitter),
    ];
    let held_out = paired_held_out(variational, point);
    let finding = finding(&Evidence {
        gain_vs_ordinary: paired_verified_gain[0].tally,
        gain_vs_jitter: paired_verified_gain[1].tally,
        gain_vs_point: paired_verified_gain[2].tally,
        held_out_vs_point: held_out.tally,
        point_gain_vs_ordinary: paired_verified_gain[3].tally,
        point_gain_vs_jitter: paired_verified_gain[4].tally,
    });
    Ok(FixtureSummary {
        fixture: fixture.name(),
        paired_verified_gain,
        held_out_vs_point_estimate: held_out,
        finding,
        verdict: verdict(fixture, &arms, finding),
        arms: arms.into(),
    })
}

/// The trainer built beside this example: `target/release/examples/..`.
fn default_trainer(example: &Path) -> Result<PathBuf, String> {
    let name = format!("neat_ai_backpropagation{}", std::env::consts::EXE_SUFFIX);
    example
        .parent()
        .and_then(Path::parent)
        .map(|dir| dir.join(name))
        .ok_or_else(|| format!("{}: no parent directory", example.display()))
}

fn resolve(args: &Args) -> Result<Bench, String> {
    let example = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let trainer = match &args.trainer {
        Some(path) => path.clone(),
        None => default_trainer(&example)?,
    };
    if !trainer.is_file() {
        return Err(format!(
            "trainer not found: {}\nbuild it first: \
             cargo build --release -p neat_ai_backpropagation",
            trainer.display()
        ));
    }
    Ok(Bench {
        trainer,
        scorer: args.scorer.clone().unwrap_or(example),
        out: args.out.clone(),
        pairs: args.pairs,
        epochs: args.epochs,
    })
}

fn benchmark(args: &Args) -> Result<(), String> {
    let bench = resolve(args)?;
    fs::create_dir_all(&bench.out).map_err(at(&bench.out))?;
    let mut fixtures = Vec::new();
    for fixture in [Fixture::Plateau, Fixture::NegativeControl] {
        let summary = run_fixture(&bench, fixture)?;
        print_fixture(&summary);
        fixtures.push(summary);
    }
    let note = "Times are training time (`trainingMs`, before the diagnostics) and \
                include process scoring time; on a shared host they are \
                indicative.";
    println!("\nNote: {note}");
    let path = bench.out.join("summary.json");
    write_json(
        &path,
        &json!({
            "pairs": bench.pairs,
            "epochs": bench.epochs,
            "growthCost": GROWTH_COST,
            "note": note,
            "fixtures": fixtures,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn tally(wins: usize, ties: usize, losses: usize) -> Paired {
        Paired { wins, ties, losses }
    }

    #[test]
    fn the_sign_test_has_its_literal_values() {
        assert_eq!(sign_test(8, 0), 0.007_812_5);
        assert_eq!(sign_test(0, 8), 0.007_812_5);
        assert_eq!(sign_test(4, 4), 1.0);
        assert_eq!(sign_test(0, 0), 1.0);
        assert_eq!(sign_test(5, 0), 0.0625);
        assert_eq!(sign_test(9, 1), 0.021_484_375);
        assert!(sign_test(MAX_PAIRS as usize, 0) > 0.0);
    }

    #[test]
    fn a_majority_needs_more_wins_and_significance() {
        assert!(tally(8, 16, 0).majority());
        assert!(!tally(5, 0, 0).majority());
        assert!(!tally(0, 0, 8).majority());
        assert!(!tally(14, 0, 10).majority());
    }

    /// Every comparison won.
    const WON: Evidence = Evidence {
        gain_vs_ordinary: tally(20, 0, 4),
        gain_vs_jitter: tally(20, 0, 4),
        gain_vs_point: tally(20, 0, 4),
        held_out_vs_point: tally(20, 0, 4),
        point_gain_vs_ordinary: tally(20, 0, 4),
        point_gain_vs_jitter: tally(20, 0, 4),
    };
    /// Ahead, but not significantly.
    const WEAK: Paired = tally(13, 4, 7);

    #[test]
    fn the_finding_is_null_unless_both_controls_are_beaten() {
        let ordinary = Evidence {
            gain_vs_ordinary: WEAK,
            ..WON
        };
        let jitter = Evidence {
            gain_vs_jitter: WEAK,
            ..WON
        };
        assert_eq!(finding(&ordinary), Finding::Null);
        assert_eq!(finding(&jitter), Finding::Null);
    }

    #[test]
    fn the_finding_credits_the_distribution_only_on_both_measures() {
        assert_eq!(finding(&WON), Finding::Distribution);
        // The point estimate's record is not needed for this finding.
        let point_weak = Evidence {
            point_gain_vs_ordinary: WEAK,
            point_gain_vs_jitter: WEAK,
            ..WON
        };
        assert_eq!(finding(&point_weak), Finding::Distribution);
        let gain = Evidence {
            gain_vs_point: WEAK,
            ..WON
        };
        let held_out = Evidence {
            held_out_vs_point: WEAK,
            ..WON
        };
        assert_eq!(finding(&gain), Finding::Optimiser);
        assert_eq!(finding(&held_out), Finding::Optimiser);
    }

    #[test]
    fn the_finding_is_unresolved_unless_the_point_estimate_beats_both_controls() {
        let base = Evidence {
            gain_vs_point: WEAK,
            ..WON
        };
        let ordinary = Evidence {
            point_gain_vs_ordinary: WEAK,
            ..base
        };
        let jitter = Evidence {
            point_gain_vs_jitter: WEAK,
            ..base
        };
        assert_eq!(finding(&ordinary), Finding::Unresolved);
        assert_eq!(finding(&jitter), Finding::Unresolved);
    }

    fn arm(arm: &'static str, clone_errors: &[f64]) -> ArmSummary {
        let runs = clone_errors
            .iter()
            .map(|&clone_error| Run {
                seed: 0,
                attempts: 0,
                accepted_epochs: 0,
                gradient_passes: None,
                scorer_runs: 0,
                training_ms: 1.0,
                process_peak_rss_kb: None,
                verified_winner: false,
                score_gain: None,
                parent_error: 1.0,
                clone_error,
                predictive: None,
            })
            .collect();
        summarise(arm, runs, 1.0)
    }

    #[test]
    fn the_lower_held_out_error_wins_the_pair() {
        let subject = arm("variational", &[0.25, 0.25, 0.5, 0.75]);
        let control = arm("point-estimate", &[0.5, 0.5, 0.5, 0.5]);
        let held = paired_held_out(&subject, &control);
        assert_eq!(
            (held.tally.wins, held.tally.ties, held.tally.losses),
            (2, 1, 1)
        );
        // Subject minus control: (-0.25 - 0.25 + 0 + 0.25) / 4.
        assert_eq!(held.mean_difference, -0.0625);
    }

    fn run_record() -> Value {
        json!({
            "usage": {"gradientPasses": 4},
            "verifiedWinner": true,
            "scoreGain": 0.5,
            "attempts": 1,
            "acceptedEpochs": 1,
            "scorerRuns": 2,
            "trainingMs": 3,
            "processPeakRssKb": null,
            "heldOut": {"parentError": 0.5, "cloneError": 0.25, "predictive": null},
        })
    }

    #[test]
    fn a_run_record_missing_a_key_is_refused_by_name() {
        assert!(parse_run(&run_record(), 1, "variational").is_ok());
        for (parent, key, named) in [
            ("/heldOut", "cloneError", "heldOut.cloneError"),
            ("", "scorerRuns", "scorerRuns"),
        ] {
            let mut value = run_record();
            let object = value.pointer_mut(parent).unwrap().as_object_mut().unwrap();
            object.remove(key);
            let err = parse_run(&value, 1, "variational").unwrap_err();
            assert_eq!(err, format!("missing required key `{named}`"));
        }
    }

    #[test]
    fn a_verified_winner_without_a_gain_is_refused() {
        let mut value = run_record();
        value["scoreGain"] = Value::Null;
        let err = parse_run(&value, 1, "variational").unwrap_err();
        assert_eq!(err, "a verified winner has a null `scoreGain`");
    }
}
