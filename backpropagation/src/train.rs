//! `trainDir`-style epoch loop: accumulate → apply → keep or roll back.
//!
//! The judge is [`AcceptanceMode`]: training-slice MSE by default, or
//! `NEAT-AI-scorer` fitness under [`AcceptanceMode::Scorer`] (#104).

pub use crate::acceptance::{
    AcceptReason, AcceptanceMode, DEFAULT_MIN_SCORE_IMPROVEMENT, ScorerAcceptance,
    resolve_acceptance,
};
use crate::backprop::{
    ApplyDeltaCounts, ApplyOptions, BackpropConfig, LearningSignal, calculate_learning_rate,
    count_apply_deltas, effective_step_scale,
};
use crate::cost::{TrainCost, TrainMeasure};
use crate::creature_io::{ObservationWidth, parse_forward_only_creature};
use crate::deadline::{Deadline, TimeoutPhase};
use crate::ladder::{
    LadderEpochOutcome, LadderEpochRequest, LadderRun, run_ladder_epoch, validate_step_scale_ladder,
};
use crate::mse::{ErrorMeasure, compute_mse_first, compute_mse_until};
use crate::propagate_layout::{
    AccumulateReport, Accumulation, NeuronTraceStats, accumulate_creature_learning_until,
};
use crate::sampling::{RecordSample, RecordSelection, plan_record_sample};
use crate::scorer::{ScoreResult, score_creature};
use crate::tags::{BackpropProgress, CreatureMeta, serialize_creature_with_meta};
use crate::trace::{build_creature_trace, write_creature_trace};
use crate::trust_region::{
    TrustRegion, TrustRegionApply, UpdateStats, apply_within_trust_region, measure_update,
};
use crate::validate::TrainedTopology;
use crate::variational::run::MEMORY_LIMIT_BYTES;
use crate::variational::settings::{MAX_WEIGHTS_CEILING, SettingSource};
use crate::variational::{
    EpochProposal, FinishArgs, HeldOutReport, ResolvedSettings, RunBudget, RunStart, RunStatus,
    VariationalEpoch, VariationalEpochRecord, VariationalMode, VariationalOptions, VariationalPlan,
    VariationalRun, VariationalRunRecord, corpus_identity, process_peak_rss_kb, resolve_settings,
};
use neat_core::{
    CreatureExport, SeekingRecordReader, TrainingDataConfig, compile_creature, find_bin_files,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Default apply step scale for a `train` run (#39).
///
/// Every gene's proposal is computed as if the others stay put, so moving all
/// of them the whole way at once overshoots on large creatures. The measured
/// step-scale grid topped out at 1% — the trainer starts there rather than 100×
/// above it, and the backtracking line search shrinks further when needed.
pub const DEFAULT_STEP_SCALE: f64 = 0.01;

/// Trace of the best epoch, written beside `best.json` (issue #78).
pub const BEST_TRACE_FILE: &str = "best-trace.json";

/// Sub-directory of the trace store holding rejected candidates, mirroring
/// NEAT-AI's `traceStore/failed/` (issue #78).
pub const FAILED_TRACE_DIR: &str = "failed";

/// One attempted candidate in the journal — scorer-guided mode only (#104).
///
/// The epoch line records the candidate the epoch finished on; this line
/// records *every* candidate the epoch tried — each step of the backtracking
/// line search, or each rung of the step-scale ladder (#106) — with both the
/// cheap MSE diagnostic and the authoritative scorer delta that decided it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainCandidateRecord {
    /// Discriminator.
    pub kind: String,
    /// 1-based epoch index.
    pub epoch: u64,
    /// 0-based attempt within the epoch: the halving index under the
    /// backtracking line search, or the rung index under the ladder (#106).
    pub attempt: u32,
    /// Step scale this attempt *requested* — the halved step, or the rung.
    pub step_scale: f64,
    /// Step scale actually applied after the trust region rescaled the
    /// proposal (#109). Equal to [`Self::step_scale`] when no budget bound it.
    #[serde(default)]
    pub realised_step_scale: f64,
    /// Aggregate norms of the update this attempt actually wrote (#109).
    #[serde(default)]
    pub update: UpdateStats,
    /// Factor the trust region multiplied the proposal by (`1.0` = untouched).
    #[serde(default)]
    pub update_scale: f64,
    /// Genes the changed-gene budget held at their incumbent value (#109).
    #[serde(default)]
    pub trimmed_genes: usize,
    /// Learning rate this attempt applied.
    pub learning_rate: f64,
    /// Incumbent MSE the candidate was measured against.
    pub incumbent_mse: f64,
    /// Forward MSE of the candidate.
    pub candidate_mse: f64,
    /// `candidate_mse − incumbent_mse` (negative is better).
    pub mse_delta: f64,
    /// Incumbent scorer fitness the candidate was judged against — the run
    /// baseline until an epoch is accepted.
    pub baseline_score: f64,
    /// Candidate scorer fitness, absent when the pre-screen dropped it first.
    #[serde(default)]
    pub candidate_score: Option<f64>,
    /// `candidate_score − baseline_score` (positive is better), absent when the
    /// candidate was never scored.
    #[serde(default)]
    pub score_delta: Option<f64>,
    /// Whether this candidate was kept.
    pub accepted: bool,
    /// Why it was kept or dropped.
    pub accept_reason: AcceptReason,
}

/// Journal header written at the start of a train run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainJournalHeader {
    /// Discriminator.
    pub kind: String,
    /// Crate version (`CARGO_PKG_VERSION`).
    pub version: String,
    /// Seed used for sparse selection.
    pub seed: u64,
    /// Requested epoch count.
    pub epochs: u64,
    /// Optional record cap.
    pub max_records: Option<u64>,
    /// Records the sampled cap actually draws (absent when uncapped).
    #[serde(default)]
    pub sampled_records: Option<u64>,
    /// Records the whole corpus holds (absent when uncapped).
    #[serde(default)]
    pub total_records: Option<u64>,
    /// Whether the cap took each file's leading prefix instead of a seeded
    /// random draw (#77).
    #[serde(default)]
    pub disable_random_samples: bool,
    /// Learning rate used for apply.
    pub learning_rate: f64,
    /// Apply step scale.
    pub step_scale: f64,
    /// Whole-creature update budget the epochs applied within, when one was
    /// configured (#109). Absent = the historical fixed-step apply.
    #[serde(default)]
    pub trust_region: Option<TrustRegion>,
    /// Step-scale ladder the epochs scored, when one was configured (#106).
    #[serde(default)]
    pub step_scale_ladder: Option<Vec<f64>>,
    /// Whether only output genes were written.
    pub outputs_only: bool,
    /// What decided accept / rollback this run (#104).
    #[serde(default)]
    pub acceptance: AcceptanceMode,
    /// The run's own baseline scorer fitness, when it was established before
    /// the loop (scorer-guided runs only, #104).
    ///
    /// Each candidate line's `baselineScore` is the *incumbent* it was judged
    /// against, which moves with every accept — this is the fixed opening
    /// number a total gain is measured from.
    #[serde(default)]
    pub baseline_score: Option<f64>,
    /// The cost every error figure in this journal is measured with
    /// (NEAT-AI #4241). Absent in journals written before costs: MSE.
    #[serde(default)]
    pub cost: TrainCost,
    /// The per-output weights `cost` was weighted with, one per output.
    /// Absent when the run was unweighted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_weights: Option<Vec<f32>>,
    /// The error at which the run stops early, when one was set (NEAT-AI
    /// #4241). Absent = every epoch runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_error: Option<f64>,
}

/// One epoch line in the journal.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainEpochRecord {
    /// Discriminator.
    pub kind: String,
    /// 1-based epoch index.
    pub epoch: u64,
    /// Forward MSE of the incumbent before apply.
    pub before_mse: f64,
    /// Forward MSE of the candidate after apply.
    pub after_mse: f64,
    /// Records used this epoch, or for a partial epoch the verification window
    /// shared by before/after MSE (at most [`PARTIAL_VERIFY_RECORDS`]).
    pub records: u64,
    /// True when the deadline cut the epoch short. The before/after errors cover
    /// the same first `records` records, but the applied learning may cover more.
    /// These figures are comparable to each other but not to full-corpus
    /// figures (#213).
    #[serde(default)]
    pub partial: bool,
    /// Learning rate this epoch resolved from the configured strategy (#39).
    #[serde(default)]
    pub learning_rate: f64,
    /// Whether the candidate was kept.
    pub accepted: bool,
    /// Why the candidate was kept or dropped (#104).
    pub accept_reason: AcceptReason,
    /// Incumbent scorer fitness the candidate was judged against — scorer-guided
    /// runs only (#104).
    #[serde(default)]
    pub baseline_score: Option<f64>,
    /// Candidate scorer fitness — scorer-guided runs only (#104).
    #[serde(default)]
    pub candidate_score: Option<f64>,
    /// `candidate_score − baseline_score` — scorer-guided runs only (#104).
    #[serde(default)]
    pub score_delta: Option<f64>,
    /// Step-scale halvings tried after the initial step this epoch (#38).
    ///
    /// Always `0` on a ladder epoch — see [`Self::ladder_rungs`].
    #[serde(default)]
    pub backtracks: u32,
    /// Rungs the step-scale ladder evaluated this epoch, absent when the epoch
    /// used the backtracking line search (#106).
    #[serde(default)]
    pub ladder_rungs: Option<u32>,
    /// Requested step scale of the final (kept or last-tried) candidate (#38),
    /// or of the winning ladder rung (#106).
    #[serde(default)]
    pub step_scale: f64,
    /// Step scale actually applied after the trust region rescaled the
    /// proposal (#109). Equal to [`Self::step_scale`] when no budget bound it.
    #[serde(default)]
    pub realised_step_scale: f64,
    /// Aggregate norms of the update this epoch's candidate actually wrote —
    /// changed genes, L1/L2/RMS and relative delta, split by gene class (#109).
    #[serde(default)]
    pub update: UpdateStats,
    /// Factor the trust region multiplied the proposal by (`1.0` = untouched).
    #[serde(default)]
    pub update_scale: f64,
    /// Genes the changed-gene budget held at their incumbent value (#109).
    #[serde(default)]
    pub trimmed_genes: usize,
    /// Hidden / constant biases that moved.
    pub hidden_biases: usize,
    /// Output biases that moved.
    pub output_biases: usize,
    /// Non-output-target synapses that moved.
    pub hidden_weights: usize,
    /// Output-target synapses that moved.
    pub output_weights: usize,
}

/// The line of a variational epoch undone for a non-finite value. It judged no
/// candidate, so it is not a completed epoch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainNonFiniteRecord {
    /// Discriminator, always `"nonFiniteEpoch"`.
    pub kind: String,
    /// 1-based epoch index.
    pub epoch: u64,
    /// Error of the incumbent the epoch kept.
    pub incumbent_mse: f64,
}

/// Source of the UUID-only creature JSON a train run starts from.
///
/// The CLI hands over a path; the C ABI (issue #84) hands over the JSON text it
/// received from the caller, so an in-process `trainDir` never round-trips the
/// creature through a temporary file.
#[derive(Debug, Clone, Copy)]
pub enum TrainCreature<'a> {
    /// Read the creature JSON from this path.
    Path(&'a Path),
    /// Use this creature JSON text as-is.
    Json(&'a str),
}

impl<'a> TrainCreature<'a> {
    /// Resolve to the creature JSON text, naming the unreadable path on failure.
    fn read(self) -> Result<String, String> {
        match self {
            Self::Path(path) => {
                fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
            }
            Self::Json(text) => Ok(text.to_string()),
        }
    }
}

impl<'a> From<&'a Path> for TrainCreature<'a> {
    fn from(path: &'a Path) -> Self {
        Self::Path(path)
    }
}

/// Last line of a run that hit its deadline (#213).
///
/// Journalled once, after every epoch line, and only when a run timed out; a
/// run that completes writes nothing new.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainTimedOutRecord {
    /// Discriminator, always `"timedOut"`.
    pub kind: String,
    /// The step at which expiry was observed.
    pub phase: TimeoutPhase,
    /// Journalled non-partial epochs that judged a candidate (not
    /// `nonFiniteEpoch` lines), including one whose backtracking search the
    /// deadline cut short.
    pub completed_epochs: u64,
    /// Whether at least one epoch (full or partial) was accepted.
    pub weights_changed: bool,
    /// The deadline that expired, in milliseconds since the Unix epoch.
    pub deadline_epoch_ms: u64,
}

/// How a run ended (#213).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrainStatus {
    /// Training finished without timing out, possibly after an early stop.
    Completed,
    /// The deadline expired at `phase`; the run kept the learning it had
    /// accepted and finalised without further corpus work.
    TimedOut {
        /// The step at which expiry was observed.
        phase: TimeoutPhase,
        /// Journalled non-partial epochs that judged a candidate (not
        /// `nonFiniteEpoch` lines), including one whose backtracking search
        /// the deadline cut short.
        completed_epochs: u64,
        /// Whether at least one epoch (full or partial) was accepted.
        weights_changed: bool,
    },
}

/// Outcome of [`run_train`] and [`run_train_until`].
#[derive(Debug, Clone)]
pub struct TrainResult {
    /// Best creature after the run.
    pub creature: CreatureExport,
    /// Exact JSON written to `best.json` (tagged when a scorer ran).
    pub best_json: String,
    /// Baseline error of the incumbent, before any apply.
    ///
    /// [`ErrorMeasure::Full`] unless a timeout intervened. A `Partial` figure
    /// is over only the first `records` records and is not comparable to a
    /// `Full` one; `Unmeasured` means nothing was scored.
    pub baseline: ErrorMeasure,
    /// Error of the best creature: the post-apply figure of the last accepted
    /// epoch, or `baseline` when nothing was accepted. The same `Full` /
    /// `Partial` / `Unmeasured` rules as [`Self::baseline`] apply.
    pub best: ErrorMeasure,
    /// Epochs that accepted an apply.
    pub accepted_epochs: u64,
    /// Journalled non-partial epochs that judged a candidate (not
    /// `nonFiniteEpoch` lines), including a rejected one.
    pub completed_epochs: u64,
    /// Optional baseline scorer result.
    pub baseline_score: Option<ScoreResult>,
    /// Optional best-creature scorer result.
    pub best_score: Option<ScoreResult>,
    /// Whether the run completed or stopped at a deadline (#213).
    pub status: TrainStatus,
    /// The record written to `variational-run.json` (#248).
    pub variational: VariationalRunRecord,
}

/// Records the training-selection posterior predictive report reads at most.
pub const PREDICTIVE_RECORDS: u64 = 256;
/// Records the held-out posterior predictive report reads at most.
pub const HELD_OUT_PREDICTIVE_RECORDS: u64 = 1024;
/// Posterior draws per predictive report.
pub const PREDICTIVE_SAMPLES: u32 = 16;

/// Upper bound on the post-deadline comparison scan (#213).
///
/// A partial epoch verifies its candidate against the incumbent over at most
/// this many records, so the post-deadline work is at most 2 × 256 forward
/// passes, including when the corpus is larger than this limit.
pub const PARTIAL_VERIFY_RECORDS: u64 = 256;

/// Arguments for [`run_train`].
pub struct TrainRequest<'a> {
    /// Creature JSON source — a path, or the JSON text itself.
    pub creature: TrainCreature<'a>,
    /// Training-data directory.
    pub training_data: &'a Path,
    /// Backprop config.
    pub config: &'a BackpropConfig,
    /// Epochs to run.
    pub epochs: u64,
    /// Optional record cap (same sample used for accumulate and eval MSE).
    ///
    /// The cap is honoured as a *rate* over the whole corpus: every `.bin`
    /// file contributes `ceil(file_records × cap / total_records)` records
    /// (issue #77), matching NEAT-AI `selectFileSampleIndexes`.
    pub max_records: Option<u64>,
    /// RNG seed — drives both the sparse gene selection and the record sample.
    pub seed: u64,
    /// When true, the record sample is each file's leading prefix instead of a
    /// seeded random draw (NEAT-AI `disableRandomSamples`, issue #77).
    pub disable_random_samples: bool,
    /// Output directory for journal + best creature.
    pub output_dir: &'a Path,
    /// Optional `rust_scorer` binary. When set, scores baseline and best.
    ///
    /// Required — not optional — under [`AcceptanceMode::Scorer`], where the
    /// scorer is the judge rather than an after-the-fact report.
    pub scorer: Option<&'a Path>,
    /// Apply options (step scale / output-only).
    pub apply: ApplyOptions,
    /// Whole-creature update budget (#109).
    ///
    /// [`TrustRegion::default`] — every budget off — is the fixed-step parity
    /// mode: the candidate is exactly what [`Self::apply`]'s step scale
    /// produces. A configured budget rescales each epoch's proposal before the
    /// candidate is created, so the aggregate move stays the same size as the
    /// creature grows.
    pub trust_region: TrustRegion,
    /// What decides accept / rollback (#104). Defaults to slice MSE.
    pub acceptance: AcceptanceMode,
    /// When true, keep the applied creature even if slice MSE rose (for
    /// full-corpus scorer checks). Default false = MSE rollback.
    ///
    /// Refused under [`AcceptanceMode::Scorer`] — keeping every candidate would
    /// silently disable the scorer gate.
    pub accept_always: bool,
    /// Backtracking line search (#38): on a rejected apply, retry the same
    /// accumulated learning at step/2, step/4, … up to this many halvings
    /// before declaring the epoch dry. `0` = single attempt (old behaviour).
    ///
    /// Ignored when [`Self::step_scale_ladder`] is set — the ladder's rungs
    /// are the epoch's attempts.
    pub max_backtracks: u32,
    /// Scorer-guided step-scale ladder (#106): apply the epoch's one
    /// accumulation at each of these step scales, batch-score them all, and
    /// keep the best scorer improvement.
    ///
    /// Empty = off, which is the historical backtracking line search. A
    /// non-empty ladder requires [`AcceptanceMode::Scorer`] — under MSE
    /// acceptance it is refused rather than silently ignored — and every rung
    /// must be finite and within `(0, 1]`.
    pub step_scale_ladder: &'a [f64],
    /// The cost the baseline, every candidate and the best are measured with
    /// (NEAT-AI #4241). [`TrainCost::Mse`] is the historical measure. Any other
    /// cost needs plain acceptance: the scorer judges with its own cost.
    pub cost: TrainCost,
    /// Optional per-output weights for [`Self::cost`]: output `i`'s squared
    /// error is multiplied by `output_weights[i]` before the mean over
    /// outputs, in judging and in the gradient alike. Needs cost MSE or RMSE,
    /// plain acceptance, and exactly one positive, finite weight per output;
    /// anything else is refused before training starts. `None` is unweighted.
    pub output_weights: Option<&'a [f32]>,
    /// Stop after the epoch whose best error, measured with [`Self::cost`],
    /// is at or below this value (NEAT-AI `targetError`, #4241). At least one
    /// epoch runs, as in the TypeScript loop. `None` runs every epoch.
    pub target_error: Option<f64>,
    /// Optional NEAT-AI `traceStore` directory (issue #78).
    ///
    /// When set, every epoch that judged a candidate writes a `CreatureTrace`:
    /// an epoch that lowered the best MSE lands on [`BEST_TRACE_FILE`] beside
    /// `best.json`, and one that did not lands in
    /// `<store>/failed/epoch-<N>.json` — the same failed-candidate store
    /// NEAT-AI's TypeScript trainer writes.
    pub trace_store: Option<&'a Path>,
    /// Variational controls (#248). Anything unset is drawn, so
    /// [`VariationalOptions::ordinary`] asks for the ordinary trainer.
    pub variational: VariationalOptions,
}

/// Why this request cannot run a variational mode, if anything rules it out.
fn variational_conflict(req: &TrainRequest<'_>) -> Option<&'static str> {
    if !req.step_scale_ladder.is_empty() {
        Some("the step-scale ladder needs the ordinary trainer")
    } else if req.trust_region.is_active() {
        Some("a trust region needs the ordinary trainer")
    } else if !matches!(req.cost, TrainCost::Mse | TrainCost::Rmse) {
        Some("the Gaussian likelihood needs a squared-error cost (MSE or RMSE)")
    } else if req.config.l1_weight_decay != 0.0 || req.config.l2_weight_decay != 0.0 {
        Some("weight decay needs the ordinary trainer")
    } else if req.config.disable_weight_adjustment {
        // Weights are all a non-ordinary mode moves.
        Some("disableWeightAdjustment leaves nothing to train")
    } else {
        None
    }
}

/// Resolve the variational settings against what this request can honour.
fn resolve_variational(req: &TrainRequest<'_>) -> Result<ResolvedSettings, String> {
    let mut settings = resolve_settings(&req.variational, req.seed)?;
    if let Some(reason) = variational_conflict(req) {
        settings.constrain_to_ordinary(reason)?;
    }
    Ok(settings)
}

/// Refuse held-out data that could not be scored, before any training.
fn validate_held_out(dir: &Path, config: &TrainingDataConfig) -> Result<(), String> {
    let at = |e: &dyn std::fmt::Display| format!("heldOut '{}': {e}", dir.display());
    // Core lists a missing directory as empty, so open it first.
    fs::read_dir(dir).map_err(|e| at(&e))?;
    let paths = find_bin_files(dir).map_err(|e| at(&e))?;
    if paths.is_empty() {
        return Err(format!("heldOut '{}' holds no .bin files", dir.display()));
    }
    for path in paths {
        // Core's reader refuses a file that ends mid-record.
        let records = SeekingRecordReader::open(&path, config.clone())
            .map_err(|e| format!("heldOut '{}': {e}", path.display()))?
            .total_records();
        if records == 0 {
            return Err(format!("heldOut '{}' holds no records", path.display()));
        }
    }
    Ok(())
}

/// Every input besides the settings, creature, corpus and record budget that
/// shapes the result, for `runId`. The deadline, output directory, scorer
/// path, trace store and held-out directory stay out.
fn run_options(req: &TrainRequest<'_>) -> String {
    // Destructured so that a new field has to be placed here.
    let TrainRequest {
        creature: _,
        training_data: _,
        config,
        epochs: _,
        max_records: _,
        seed: _,
        disable_random_samples,
        output_dir: _,
        scorer: _,
        apply,
        trust_region,
        acceptance,
        accept_always,
        max_backtracks,
        step_scale_ladder,
        cost,
        output_weights,
        target_error,
        trace_store: _,
        variational: _,
    } = req;
    format!(
        "{:?}",
        (
            (config, apply, trust_region, step_scale_ladder),
            (acceptance, accept_always, max_backtracks),
            (cost, output_weights, target_error, disable_random_samples),
        )
    )
}

/// The run options a non-ordinary mode does not use, by name.
fn unused_run_options(req: &TrainRequest<'_>, mode: VariationalMode) -> Vec<String> {
    if mode == VariationalMode::Ordinary {
        return Vec::new();
    }
    // Destructured so that a new field has to be placed here.
    let BackpropConfig {
        // The rate and its schedule: see `learningRate` below.
        learning_rate: _,
        initial_learning_rate,
        learning_rate_strategy: _,
        learning_rate_decay: _,
        generations: _,
        maximum_bias_adjustment_scale: _,
        maximum_weight_adjustment_scale: _,
        limit_bias_scale: _,
        limit_weight_scale: _,
        plank_constant: _,
        disable_bias_adjustment: _,
        // A conflict, not an unused option: see `variational_conflict`.
        disable_weight_adjustment: _,
        l1_bias_decay: _,
        l2_bias_decay: _,
        l1_weight_decay: _,
        l2_weight_decay: _,
        sparse_ratio: _,
        // The run's own `disableRandomSamples` picks the sample; this copy
        // only stops an ordinary run early.
        disable_random_samples: _,
        normalise_gradients: _,
        training_mutation_rate: _,
    } = req.config;
    let ApplyOptions {
        step_scale: _,
        outputs_only: _,
        hidden_only: _,
    } = req.apply;
    let mut unused = vec![
        "stepScale",
        "maxBacktracks",
        "maximumBiasAdjustmentScale",
        "limitBiasScale",
        "generations",
        "plankConstant (only the reported update statistics use it)",
        "disableBiasAdjustment",
        "l1BiasDecay",
        "l2BiasDecay",
        "sparseRatio",
        "normaliseGradients",
        "trainingMutationRate",
    ];
    if mode == VariationalMode::Jitter {
        unused.extend(["learningRate", "learningRateStrategy", "learningRateDecay"]);
    } else if *initial_learning_rate != 0.0 {
        unused.push("learningRate (only its schedule, or zero, has an effect)");
    }
    unused.into_iter().map(String::from).collect()
}

/// The experiment for a non-ordinary mode. A creature it cannot train forces a
/// drawn mode back to ordinary and refuses an explicit one.
fn build_variational_run(
    settings: &mut ResolvedSettings,
    incumbent: &CreatureExport,
    apply: ApplyOptions,
    config: &BackpropConfig,
    limit: u64,
) -> Result<Option<VariationalRun>, String> {
    let mode = settings.mode.value;
    if mode == VariationalMode::Ordinary {
        return Ok(None);
    }
    // An explicit fraction wins over a drawn cap.
    let drawn_cap = settings.max_weights.value;
    let raise = settings.trainable_fraction.source == SettingSource::Explicit
        && settings.max_weights.source == SettingSource::Drawn;
    let plan = VariationalPlan {
        mode,
        trainable_fraction: settings.trainable_fraction.value,
        max_weights: if raise {
            MAX_WEIGHTS_CEILING
        } else {
            drawn_cap
        },
        prior_scale: settings.prior_scale.value,
        posterior_scale: settings.posterior_scale.value,
        kl_strength: settings.kl_strength.value,
        samples: settings.samples.value,
        samples_drawn: settings.samples.source == SettingSource::Drawn,
        seed: settings.seed,
        maximum_weight_adjustment_scale: config.maximum_weight_adjustment_scale,
        limit_weight_scale: config.limit_weight_scale,
        outputs_only: apply.outputs_only,
        hidden_only: apply.hidden_only,
    };
    match VariationalRun::new(incumbent, &plan, limit) {
        Ok(run) => {
            let trained = run.coverage().trainable_weights;
            if mode == VariationalMode::Variational && run.samples() < settings.samples.value {
                settings.samples.note = Some(format!(
                    "drew {}; lowered to stay within the memory limit",
                    settings.samples.value
                ));
                settings.samples.value = run.samples();
                settings.samples.source = SettingSource::Constrained;
            }
            if raise && trained > drawn_cap {
                settings.max_weights.value = trained;
                settings.max_weights.source = SettingSource::Constrained;
                settings.max_weights.note = Some(format!(
                    "drew {drawn_cap}; raised to honour the explicit trainableFraction"
                ));
            }
            Ok(Some(run))
        }
        Err(error) => {
            settings.constrain_to_ordinary(&error)?;
            Ok(None)
        }
    }
}

/// The posterior-mean clone in the shape an apply hands to the judge.
fn proposed_apply(
    incumbent: &CreatureExport,
    proposal: &EpochProposal,
    plank: f64,
) -> Result<TrustRegionApply, String> {
    let update = measure_update(incumbent, &proposal.candidate, plank)?;
    Ok(TrustRegionApply {
        candidate: proposal.candidate.clone(),
        requested_step_scale: 1.0,
        realised_step_scale: 1.0,
        scale: 1.0,
        proposed: update,
        realised: update,
        trimmed_genes: 0,
    })
}

/// The accumulate-shaped report of a proposal: no learning signal, and the
/// incumbent's error as the "before" figure.
fn proposal_report(
    incumbent: &CreatureExport,
    proposal: &EpochProposal,
    incumbent_mse: f64,
) -> AccumulateReport {
    AccumulateReport {
        learning: LearningSignal::new(incumbent.neurons.len(), incumbent.synapses.len()),
        neuron_traces: vec![NeuronTraceStats::default(); incumbent.neurons.len()],
        mse: incumbent_mse,
        records: proposal.records,
    }
}

/// The record line of a judged proposal.
fn epoch_record(
    epoch: u64,
    proposal: &EpochProposal,
    accepted: bool,
    mode: VariationalMode,
) -> VariationalEpochRecord {
    VariationalEpochRecord {
        epoch,
        records: proposal.records,
        partial: proposal.partial,
        sampled_loss: (!proposal.sampled_loss.is_nan()).then_some(proposal.sampled_loss),
        // Only a variational run has a posterior to report.
        kl: (mode == VariationalMode::Variational).then_some(proposal.kl),
        non_finite: false,
        accepted,
    }
}

/// Parent and exported-clone error over the whole held-out directory. `None`
/// when the deadline cut either scan short; `predictive` is `None` when it cut
/// that report, or no `run` was given.
fn evaluate_held_out(
    dir: &Path,
    measure: TrainMeasure<'_>,
    parent: &CreatureExport,
    exported: &CreatureExport,
    run: Option<&VariationalRun>,
    deadline: Option<&Deadline<'_>>,
) -> Result<Option<HeldOutReport>, String> {
    let selection = RecordSelection::Prefix(None);
    let error_of = |creature: &CreatureExport| -> Result<ErrorMeasure, String> {
        let mut network = compile_creature(creature).map_err(|e| e.to_string())?;
        compute_mse_until(measure, creature, &mut network, dir, selection, deadline)
    };
    let ErrorMeasure::Full {
        mse: parent_error,
        records,
    } = error_of(parent)?
    else {
        return Ok(None);
    };
    let ErrorMeasure::Full {
        mse: clone_error, ..
    } = error_of(exported)?
    else {
        return Ok(None);
    };
    let predictive = match run {
        Some(run) => run.predictive(
            exported,
            dir,
            selection,
            measure.effective_weights(),
            HELD_OUT_PREDICTIVE_RECORDS,
            PREDICTIVE_SAMPLES,
            deadline,
        )?,
        None => None,
    };
    Ok(Some(HeldOutReport {
        records,
        parent_error,
        clone_error,
        predictive,
    }))
}

/// Resolve the scorer-guided settings, refusing a configuration that would
/// silently disable the gate (#104).
///
/// `Ok(None)` is plain MSE acceptance; `Ok(Some(..))` pairs the scorer binary
/// the mode requires with its validated settings.
fn resolve_scorer_acceptance<'a>(
    req: &TrainRequest<'a>,
) -> Result<Option<(&'a Path, ScorerAcceptance)>, String> {
    let AcceptanceMode::Scorer(settings) = req.acceptance else {
        if !req.step_scale_ladder.is_empty() {
            return Err(
                "the step-scale ladder only applies to scorer-guided acceptance — set acceptance \
                 to \"scorer\""
                    .into(),
            );
        }
        return Ok(None);
    };
    if !req.step_scale_ladder.is_empty() {
        validate_step_scale_ladder(req.step_scale_ladder)?;
    }
    if req.cost != TrainCost::Mse {
        return Err(format!(
            "cost {} only applies to plain acceptance — scorer-guided acceptance judges with \
             the scorer's own cost",
            req.cost
        ));
    }
    if req.output_weights.is_some() {
        return Err(
            "outputWeights only apply to plain acceptance — scorer-guided acceptance judges \
             with the scorer's own cost"
                .into(),
        );
    }
    let Some(scorer) = req.scorer else {
        return Err(
            "scorer-guided acceptance needs a scorer binary — pass the rust_scorer path".into(),
        );
    };
    if req.accept_always {
        return Err(
            "scorer-guided acceptance cannot be combined with acceptAlways — keeping every \
             candidate would disable the scorer gate"
                .into(),
        );
    }
    Ok(Some((scorer, settings.validate()?)))
}

/// Step scale the next backtracking attempt should request (#38, #109).
///
/// Historically this was simply "halve the request". Under a trust region that
/// is not enough: a budget clips every step above it to the *same* update, so
/// halving the request alone would re-apply an identical candidate — and, under
/// scorer-guided acceptance, pay for another scorer run — until the request
/// finally fell below the budget. Halving the step the region actually
/// realised skips that plateau and keeps every attempt strictly smaller than
/// the last.
///
/// A realised step that is zero or non-finite cannot seed the next attempt, so
/// the request is halved instead.
fn next_backtrack_step(requested: f64, realised: f64) -> f64 {
    if realised.is_finite() && realised > 0.0 {
        realised.min(requested) / 2.0
    } else {
        requested / 2.0
    }
}

/// What one epoch's search settled on, whichever search ran it.
///
/// The backtracking line search and the step-scale ladder (#106) reach the
/// same place — one candidate, its movement counts, its judged outcome and the
/// update it actually wrote — so both hand back this shape and the journalling
/// below has one path.
struct EpochOutcome {
    /// The candidate the epoch reports.
    candidate: CreatureExport,
    /// Gene movement counts for that candidate.
    deltas: ApplyDeltaCounts,
    /// Slice MSE of that candidate.
    after_mse: f64,
    /// Scorer result, absent when the candidate was never scored.
    score: Option<ScoreResult>,
    /// Verdict for that candidate.
    reason: AcceptReason,
    /// Step scale actually applied after the trust region (#109).
    realised_step_scale: f64,
    /// Aggregate norms of the update the candidate carries (#109).
    update: UpdateStats,
    /// Factor the trust region multiplied the proposal by (#109).
    update_scale: f64,
    /// Genes the changed-gene budget held back (#109).
    trimmed_genes: usize,
    /// Set when the epoch was cut short by the deadline (#213): the incumbent
    /// and candidate were verified over the first records they share.
    partial: Option<PartialVerification>,
}

/// Verification of a partial epoch (#213): the incumbent's error and the
/// record count both figures cover.
#[derive(Debug, Clone, Copy)]
struct PartialVerification {
    /// Incumbent error over the first `records` records.
    before_mse: f64,
    /// Records both figures cover.
    records: u64,
}

/// Verdict for a plain MSE candidate: an improvement, then `accept_always`,
/// then rejection.
fn mse_verdict(improved: bool, accept_always: bool) -> AcceptReason {
    if improved {
        AcceptReason::MseImproved
    } else if accept_always {
        AcceptReason::AcceptAlways
    } else {
        AcceptReason::MseNotImproved
    }
}

/// Finish a partial epoch (#213): judge the single applied candidate against
/// the incumbent over the first `measured_records` records, capped at
/// `PARTIAL_VERIFY_RECORDS`. Both figures are real measurements over the same
/// records, so the verdict never compares a partial figure with a full one.
#[allow(clippy::too_many_arguments)]
fn partial_outcome(
    measure: TrainMeasure<'_>,
    incumbent: &CreatureExport,
    applied: TrustRegionApply,
    measured_records: u64,
    training_data: &Path,
    selection: RecordSelection<'_>,
    config: &BackpropConfig,
    accept_always: bool,
) -> Result<EpochOutcome, String> {
    let verify = measured_records.min(PARTIAL_VERIFY_RECORDS);
    let mut before_net = compile_creature(incumbent).map_err(|e| e.to_string())?;
    let (before_mse, _) = compute_mse_first(
        measure,
        incumbent,
        &mut before_net,
        training_data,
        selection,
        verify,
    )?;
    let mut after_net = compile_creature(&applied.candidate).map_err(|e| e.to_string())?;
    let (after_mse, records) = compute_mse_first(
        measure,
        &applied.candidate,
        &mut after_net,
        training_data,
        selection,
        verify,
    )?;
    let reason = mse_verdict(after_mse < before_mse, accept_always);
    Ok(EpochOutcome {
        deltas: count_apply_deltas(incumbent, &applied.candidate, config.plank_constant),
        candidate: applied.candidate,
        after_mse,
        score: None,
        reason,
        realised_step_scale: applied.realised_step_scale,
        update: applied.realised,
        update_scale: applied.scale,
        trimmed_genes: applied.trimmed_genes,
        partial: Some(PartialVerification {
            before_mse,
            records,
        }),
    })
}

/// Run the experimental trainer and write `journal.jsonl` + `best.json`.
///
/// Equivalent to [`run_train_until`] with no deadline.
pub fn run_train(req: TrainRequest<'_>) -> Result<TrainResult, String> {
    run_train_until(req, None)
}

/// Refuse a `targetError` that could never be compared with an error.
fn validate_target_error(target_error: Option<f64>) -> Result<(), String> {
    match target_error {
        Some(t) if !t.is_finite() || t < 0.0 => Err(format!(
            "targetError must be a finite number at or above 0, got {t}"
        )),
        _ => Ok(()),
    }
}

/// True when a fully measured best error is at or below the target.
fn reached_target_error(target_error: Option<f64>, best: &ErrorMeasure) -> bool {
    match (target_error, best.full_mse()) {
        (Some(target), Some(error)) => error <= target,
        _ => false,
    }
}

/// Run the experimental trainer under an optional cooperative deadline (#213).
///
/// Units and expiry semantics are documented on [`crate::deadline`].
///
/// # Check granularity and partial results
///
/// The deadline is read at entry; before every baseline-evaluation batch (32
/// records); at each epoch top; before every accumulated record; before every
/// candidate-evaluation batch; before each backtracking retry; and before every
/// external scorer launch (baseline, each candidate, each ladder rung or batch,
/// and finalisation). Nothing preempts a running scorer process or a single
/// batch.
///
/// On expiry the run keeps every epoch it accepted, journals a final `timedOut`
/// line, and finalises without re-evaluating the corpus. An epoch the deadline
/// cut short during accumulation, or while its single candidate was measured
/// under plain MSE, is applied once and verified over at most 256 records; its
/// journal line has `partial: true`, and `best` then reports only that verified
/// window. A ladder rung or scorer-judged candidate cut short is never judged,
/// so the incumbent is kept. `baseline` and `best` are `Full` unless a timeout
/// intervened.
///
/// The post-training variational diagnostics are the exception: an expired
/// deadline skips them, records why in `diagnosticsSkipped` (#248) and leaves
/// the status as it was.
pub fn run_train_until(
    req: TrainRequest<'_>,
    deadline: Option<&Deadline<'_>>,
) -> Result<TrainResult, String> {
    let started = Instant::now();
    // Refuse an unusable acceptance configuration before any work — and before
    // the scorer is spawned — so a bad request fails loudly and cheaply (#104).
    let scorer_acceptance = resolve_scorer_acceptance(&req)?;
    // Same reason as the acceptance gate: an unusable update budget is refused
    // before the corpus is read, not on the first epoch's apply (#109).
    req.trust_region.validate()?;
    validate_target_error(req.target_error)?;
    let mut settings = resolve_variational(&req)?;
    // `train` also mines the raw text for tags, so it parses the text it read
    // rather than re-reading via `load_forward_only_creature`.
    let text = req.creature.read()?;
    // `parse_forward_only_creature` already rejects `input < 1` / `output < 1`
    // (issue #92); `width` pins the source width so every creature this run
    // writes — candidate, scorer copy, `best.json` — is checked against it.
    let mut incumbent = parse_forward_only_creature(&text)?;
    let width = ObservationWidth::of(&incumbent)?;
    // One measure judges the baseline, every candidate, a partial epoch and
    // the best; weights that do not fit the creature are refused here, before
    // the corpus is read.
    let measure = TrainMeasure::new(req.cost, req.output_weights);
    measure.check(incumbent.output)?;
    if let Some(dir) = &req.variational.held_out {
        validate_held_out(
            dir,
            &TrainingDataConfig::new(incumbent.input, incumbent.output),
        )?;
    }
    let mut variational = build_variational_run(
        &mut settings,
        &incumbent,
        req.apply,
        req.config,
        MEMORY_LIMIT_BYTES,
    )?;
    let mode = settings.mode.value;
    let parent = req
        .variational
        .held_out
        .is_some()
        .then(|| incumbent.clone());
    // Issue #94: pinned here, checked once at the end of the run — training
    // moves biases and weights, never genes.
    let topology = TrainedTopology::of(&incumbent);
    // Issue #238: a creature with frozen structure is checked at the same gate
    // against the source it started from. Cloned only when something is frozen.
    let frozen_source = neat_core::has_frozen(&incumbent).then(|| incumbent.clone());
    let mut meta = CreatureMeta::from_creature_json(&text);
    fs::create_dir_all(req.output_dir).map_err(|e| e.to_string())?;
    let initial_lr = calculate_learning_rate(req.config, 0, None);

    // Plan the epoch sample once per run, not per epoch. NEAT-AI's TypeScript
    // trainer caches its per-file index sets for the whole `trainDir` call, so
    // every epoch — and both passes inside an epoch — see the same records and
    // accept / rollback stays a like-for-like comparison (issue #77).
    let sample: Option<RecordSample> = match req.max_records {
        Some(cap) => Some(plan_record_sample(
            req.training_data,
            &TrainingDataConfig::new(incumbent.input, incumbent.output),
            cap,
            req.seed,
            req.disable_random_samples,
        )?),
        None => None,
    };
    let selection = match &sample {
        Some(s) => RecordSelection::Sample(s),
        None => RecordSelection::Prefix(None),
    };

    // Written now, as incomplete, so a failed run never leaves an earlier
    // run's record behind.
    let mut record = VariationalRunRecord::new(RunStart {
        run_seed: req.seed,
        settings,
        creature_text: &text,
        corpus: corpus_identity(
            req.training_data,
            &TrainingDataConfig::new(incumbent.input, incumbent.output),
        )
        .map_err(|e| format!("training data {e}"))?,
        budget: RunBudget {
            epochs: req.epochs,
            max_records: req.max_records,
            selected_records: sample.as_ref().map(RecordSample::selected),
            deadline_epoch_ms: deadline.map(Deadline::epoch_ms),
        },
        run_options: run_options(&req),
    });
    record.unused_run_options = unused_run_options(&req, mode);
    record.write(req.output_dir)?;
    let mut attempts = 0u64;
    // Candidates the deadline cut before a verdict.
    let mut unjudged = 0u64;
    let mut scorer_runs = 0u64;

    // The step at which the deadline was first observed. Every timeout path
    // ends in finalisation below; nothing returns early (#213).
    let expired = || deadline.is_some_and(Deadline::expired);
    let mut timeout: Option<TimeoutPhase> = None;

    let mut network = compile_creature(&incumbent).map_err(|e| e.to_string())?;
    let baseline = if expired() {
        timeout = Some(TimeoutPhase::Start);
        ErrorMeasure::Unmeasured
    } else {
        let measured = compute_mse_until(
            measure,
            &incumbent,
            &mut network,
            req.training_data,
            selection,
            deadline,
        )?;
        if !measured.is_full() {
            timeout = Some(TimeoutPhase::BaselineEvaluation);
        }
        measured
    };
    // Only a `Full` baseline reaches the epoch loop, so the NaN fallback for an
    // unmeasured baseline is never compared against a candidate.
    let mut best_mse = baseline.mse().unwrap_or(f64::NAN);
    let mut best = baseline;
    if let (Some(run), ErrorMeasure::Full { mse, records }) = (&mut variational, baseline) {
        // `τ²` is a squared error, whatever the cost reports.
        let tau2 = if req.cost == TrainCost::Rmse {
            mse * mse
        } else {
            mse
        };
        let used = run.set_likelihood(tau2, records);
        // Both of these fit the likelihood; jitter does not.
        if mode != VariationalMode::Jitter {
            record.noise_variance = Some(used);
        }
    }

    let score_dir = req.output_dir.join("scorer-work");
    // Scorer-guided runs establish the baseline *before* the loop: epoch 1 has a
    // real incumbent fitness to beat, instead of a comparison made after every
    // accept / rollback decision has already been taken (#104). The baseline is
    // scored from the same normalised serialisation the candidates use, so the
    // comparison is like for like.
    let mut baseline_score = None;
    let mut incumbent_score: Option<ScoreResult> = None;
    if let (Some((scorer, _)), None) = (scorer_acceptance, timeout) {
        if expired() {
            timeout = Some(TimeoutPhase::Scoring);
        } else {
            let scored = score_creature(
                scorer,
                &width.checked_json_pretty(&incumbent)?,
                req.training_data,
                &score_dir.join("baseline"),
            )?;
            scorer_runs += 1;
            baseline_score = Some(scored.clone());
            incumbent_score = Some(scored);
        }
    }

    let journal_path = req.output_dir.join("journal.jsonl");
    let header = TrainJournalHeader {
        kind: "runHeader".into(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        seed: req.seed,
        epochs: req.epochs,
        max_records: req.max_records,
        sampled_records: sample.as_ref().map(RecordSample::selected),
        total_records: sample.as_ref().map(RecordSample::total_records),
        disable_random_samples: req.disable_random_samples,
        learning_rate: initial_lr,
        step_scale: req.apply.step_scale,
        trust_region: req.trust_region.is_active().then_some(req.trust_region),
        step_scale_ladder: (!req.step_scale_ladder.is_empty())
            .then(|| req.step_scale_ladder.to_vec()),
        outputs_only: req.apply.outputs_only,
        acceptance: req.acceptance,
        baseline_score: baseline_score.as_ref().map(|s| s.score),
        cost: req.cost,
        output_weights: req.output_weights.map(<[f32]>::to_vec),
        target_error: req.target_error,
    };
    let mut journal = String::new();
    journal.push_str(&serde_json::to_string(&header).map_err(|e| e.to_string())?);
    journal.push('\n');

    let mut accepted_epochs = 0u64;
    // Whether an accepted non-ordinary epoch changed a synapse weight.
    let mut weights_moved = false;
    let mut completed_epochs = 0u64;
    let mut rng = StdRng::seed_from_u64(req.seed);
    let mut previous_mse: Option<f64> = None;

    for epoch in 1..=req.epochs {
        // A timeout ends the run: no further epoch starts (#213).
        if timeout.is_some() {
            break;
        }
        if expired() {
            timeout = Some(TimeoutPhase::EpochStart);
            break;
        }
        // Resolve the epoch's rate from the configured strategy (#39): fixed
        // holds steady, decay / warm-restart follow the epoch index, adaptive
        // reacts to the last epoch's MSE movement.
        let lr = calculate_learning_rate(
            req.config,
            epoch - 1,
            previous_mse.map(|prev| (prev, best_mse)),
        );
        previous_mse = Some(best_mse);
        // A variational run proposes a candidate; the control accumulates
        // learning to apply. Both reach the same judge below.
        let mut proposal: Option<Box<EpochProposal>> = None;
        let (report, partial_epoch) = if let Some(run) = &mut variational {
            let initial = req.config.initial_learning_rate;
            // A non-finite rate is left to the epoch's non-finite rollback.
            let rate = if initial == 0.0 { 0.0 } else { lr / initial };
            match run.epoch(
                &incumbent,
                req.training_data,
                selection,
                measure.effective_weights(),
                deadline,
                rate,
            )? {
                VariationalEpoch::Proposed(proposed) => {
                    let report = proposal_report(&incumbent, &proposed, best_mse);
                    let partial = proposed.partial;
                    proposal = Some(proposed);
                    (report, partial)
                }
                VariationalEpoch::Expired => {
                    timeout = Some(TimeoutPhase::Accumulation);
                    break;
                }
                VariationalEpoch::NonFinite => {
                    record.epochs.push(VariationalEpochRecord {
                        epoch,
                        non_finite: true,
                        ..VariationalEpochRecord::default()
                    });
                    let line = TrainNonFiniteRecord {
                        kind: "nonFiniteEpoch".into(),
                        epoch,
                        incumbent_mse: best_mse,
                    };
                    journal.push_str(&serde_json::to_string(&line).map_err(|e| e.to_string())?);
                    journal.push('\n');
                    if reached_target_error(req.target_error, &best) {
                        break;
                    }
                    continue;
                }
            }
        } else {
            let mut net = compile_creature(&incumbent).map_err(|e| e.to_string())?;
            match accumulate_creature_learning_until(
                &incumbent,
                &mut net,
                req.training_data,
                req.config,
                selection,
                &mut rng,
                deadline,
                measure.output_weights,
            )? {
                Accumulation::Complete(report) => (report, false),
                Accumulation::Partial(report) => (report, true),
                Accumulation::Expired => {
                    timeout = Some(TimeoutPhase::Accumulation);
                    break;
                }
            }
        };
        // A partial epoch's candidate is judged only by plain MSE: a scorer verdict
        // needs the full learning, so the incumbent is kept (#213). A step-scale
        // ladder is accepted only with scorer acceptance (see
        // `resolve_scorer_acceptance`), so this covers ladder runs too.
        if partial_epoch && scorer_acceptance.is_some() {
            if proposal.is_some() {
                attempts += 1;
                unjudged += 1;
            }
            timeout = Some(TimeoutPhase::Accumulation);
            break;
        }
        // Scorer-guided step-scale ladder (#106): the accumulate above is the
        // expensive part, so apply it at every configured step scale, score
        // the whole grid in one batch, and keep the best scorer improvement —
        // rather than stopping at the first step the judge happens to pass.
        let ladder_epoch: Option<LadderEpochOutcome> = match scorer_acceptance {
            Some((scorer, settings)) if !req.step_scale_ladder.is_empty() => {
                let incumbent_fitness = incumbent_score
                    .as_ref()
                    .map(|scored| scored.score)
                    .ok_or("scorer-guided acceptance has no baseline score")?;
                match run_ladder_epoch(LadderEpochRequest {
                    epoch,
                    incumbent: &incumbent,
                    learning: &report.learning,
                    config: req.config,
                    learning_rate: lr,
                    apply: req.apply,
                    trust_region: req.trust_region,
                    ladder: req.step_scale_ladder,
                    width,
                    training_data: req.training_data,
                    selection,
                    incumbent_mse: best_mse,
                    scorer,
                    score_dir: &score_dir.join("ladder"),
                    settings,
                    incumbent_fitness,
                    deadline,
                })? {
                    LadderRun::Done(outcome) => Some(*outcome),
                    LadderRun::TimedOut {
                        phase,
                        built,
                        unjudged: cut,
                    } => {
                        attempts += u64::from(built);
                        unjudged += u64::from(cut);
                        timeout = Some(phase);
                        break;
                    }
                }
            }
            _ => None,
        };
        // Backtracking line search (#38): the accumulate above is the
        // expensive part — on a rejected apply, halve the step and re-test
        // the same learning instead of discarding the epoch.
        // A posterior-mean clone is applied whole.
        let mut step_scale = if proposal.is_some() {
            1.0
        } else {
            effective_step_scale(req.apply.step_scale)
        };
        let mut backtracks = 0u32;
        let mut ladder_rungs = None;
        let outcome = if partial_epoch {
            // A partial epoch takes one apply at the epoch's step scale, with no
            // backtracking, and is verified over the records it covers (#213).
            timeout = Some(TimeoutPhase::Accumulation);
            let applied = match &proposal {
                Some(proposed) => proposed_apply(&incumbent, proposed, req.config.plank_constant)?,
                None => apply_within_trust_region(
                    &incumbent,
                    &report.learning,
                    req.config,
                    lr,
                    ApplyOptions {
                        step_scale,
                        ..req.apply
                    },
                    req.trust_region,
                )?,
            };
            Some(partial_outcome(
                measure,
                &incumbent,
                applied,
                report.records,
                req.training_data,
                selection,
                req.config,
                req.accept_always,
            )?)
        } else if let Some(outcome) = ladder_epoch {
            // Every rung is journalled — score and MSE for every step — so a
            // dry epoch is an auditable grid rather than a single line.
            for line in &outcome.journal {
                journal.push_str(&serde_json::to_string(line).map_err(|e| e.to_string())?);
                journal.push('\n');
            }
            // One launch scores the whole batch.
            if outcome.journal.iter().any(|l| l.candidate_score.is_some()) {
                scorer_runs += 1;
            }
            step_scale = outcome.step_scale;
            ladder_rungs = Some(outcome.rungs);
            Some(EpochOutcome {
                candidate: outcome.candidate,
                deltas: outcome.deltas,
                after_mse: outcome.after_mse,
                score: outcome.score,
                reason: outcome.reason,
                realised_step_scale: outcome.realised_step_scale,
                update: outcome.update,
                update_scale: outcome.update_scale,
                trimmed_genes: outcome.trimmed_genes,
                partial: None,
            })
        } else {
            loop {
                // The trust region bounds the *whole-creature* move (#109): the
                // proposal is measured at the requested step and rescaled when
                // its aggregate norms exceed the configured budget. An
                // unconfigured region leaves the fixed-step apply untouched.
                let applied = match &proposal {
                    Some(proposed) => {
                        proposed_apply(&incumbent, proposed, req.config.plank_constant)?
                    }
                    None => apply_within_trust_region(
                        &incumbent,
                        &report.learning,
                        req.config,
                        lr,
                        ApplyOptions {
                            step_scale,
                            ..req.apply
                        },
                        req.trust_region,
                    )?,
                };
                let mut cand_net =
                    compile_creature(&applied.candidate).map_err(|e| e.to_string())?;
                let measured = compute_mse_until(
                    measure,
                    &applied.candidate,
                    &mut cand_net,
                    req.training_data,
                    selection,
                    deadline,
                )?;
                let after_mse = match measured {
                    ErrorMeasure::Full { mse, .. } => mse,
                    ErrorMeasure::Partial { records, .. } => {
                        // A partly measured candidate has no scorer verdict, so
                        // only plain MSE finishes it as a partial epoch (#213).
                        timeout = Some(TimeoutPhase::CandidateEvaluation);
                        if scorer_acceptance.is_some() {
                            break None;
                        }
                        break Some(partial_outcome(
                            measure,
                            &incumbent,
                            applied,
                            records,
                            req.training_data,
                            selection,
                            req.config,
                            req.accept_always,
                        )?);
                    }
                    ErrorMeasure::Unmeasured => {
                        // Nothing of the candidate was measured, but the
                        // accumulation completed, so plain MSE still verifies the
                        // candidate over the records that accumulation covered,
                        // bounded by `PARTIAL_VERIFY_RECORDS` (#213).
                        timeout = Some(TimeoutPhase::CandidateEvaluation);
                        if scorer_acceptance.is_some() {
                            break None;
                        }
                        break Some(partial_outcome(
                            measure,
                            &incumbent,
                            applied,
                            report.records,
                            req.training_data,
                            selection,
                            req.config,
                            req.accept_always,
                        )?);
                    }
                };
                let candidate = applied.candidate;
                let deltas = count_apply_deltas(&incumbent, &candidate, req.config.plank_constant);
                let mse_improved = after_mse < best_mse;
                // The fitness the candidate must beat: the run baseline until an
                // epoch is accepted, the last accepted candidate's score after.
                let incumbent_fitness = match &incumbent_score {
                    Some(scored) => Some(scored.score),
                    None if scorer_acceptance.is_some() => {
                        return Err("scorer-guided acceptance has no baseline score".into());
                    }
                    None => None,
                };
                // The acceptance gate. Under MSE the slice decides; under
                // scorer-guided acceptance the slice is only a diagnostic (or an
                // opt-in pre-screen) and `rust_scorer` returns the verdict (#104).
                let (candidate_score, reason) = match scorer_acceptance {
                    None if mse_improved => (None, AcceptReason::MseImproved),
                    None if req.accept_always => (None, AcceptReason::AcceptAlways),
                    None => (None, AcceptReason::MseNotImproved),
                    Some((_, settings)) if settings.mse_pre_screen && !mse_improved => {
                        (None, AcceptReason::MsePreScreenRejected)
                    }
                    Some((scorer, settings)) => {
                        // A scorer launch is not preempted, but none starts after
                        // expiry (#213).
                        if expired() {
                            timeout = Some(TimeoutPhase::Scoring);
                            break None;
                        }
                        // One reused directory, not one per attempt: a production
                        // creature is megabytes and `--max-backtracks` defaults to
                        // 6, so per-attempt copies would grow without bound. The
                        // rejected candidate itself is already captured by
                        // `candidate.json` and the trace store (#78).
                        let scored = score_creature(
                            scorer,
                            &width.checked_json_pretty(&candidate)?,
                            req.training_data,
                            &score_dir.join("candidate"),
                        )?;
                        scorer_runs += 1;
                        let incumbent_fitness = incumbent_fitness
                            .ok_or("scorer-guided acceptance has no baseline score")?;
                        let reason = settings.verdict(scored.score, incumbent_fitness);
                        (Some(scored), reason)
                    }
                };
                // Scorer-guided runs journal every candidate the line search tried,
                // MSE delta beside scorer delta, so a rejected epoch is auditable
                // rather than a single "0 accepts" line (#104).
                if let Some(baseline_fitness) =
                    incumbent_fitness.filter(|_| scorer_acceptance.is_some())
                {
                    let attempt = TrainCandidateRecord {
                        kind: "candidate".into(),
                        epoch,
                        attempt: backtracks,
                        step_scale,
                        realised_step_scale: applied.realised_step_scale,
                        update: applied.realised,
                        update_scale: applied.scale,
                        trimmed_genes: applied.trimmed_genes,
                        learning_rate: lr,
                        incumbent_mse: best_mse,
                        candidate_mse: after_mse,
                        mse_delta: after_mse - best_mse,
                        baseline_score: baseline_fitness,
                        candidate_score: candidate_score.as_ref().map(|s| s.score),
                        score_delta: candidate_score.as_ref().map(|s| s.score - baseline_fitness),
                        accepted: reason.accepted(),
                        accept_reason: reason,
                    };
                    journal.push_str(&serde_json::to_string(&attempt).map_err(|e| e.to_string())?);
                    journal.push('\n');
                }
                let attempt_outcome = EpochOutcome {
                    candidate,
                    deltas,
                    after_mse,
                    score: candidate_score,
                    reason,
                    realised_step_scale: applied.realised_step_scale,
                    update: applied.realised,
                    update_scale: applied.scale,
                    trimmed_genes: applied.trimmed_genes,
                    partial: None,
                };
                // One attempt for a proposal: halving a posterior mean would
                // not be the posterior mean.
                if reason.accepted() || backtracks >= req.max_backtracks || proposal.is_some() {
                    break Some(attempt_outcome);
                }
                // A retry is a new scan: an expired clock ends the search with
                // this rejected attempt as the epoch's verdict (#213).
                if expired() {
                    timeout = Some(TimeoutPhase::Backtracking);
                    break Some(attempt_outcome);
                }
                backtracks += 1;
                step_scale = next_backtrack_step(step_scale, applied.realised_step_scale);
            }
        };
        // A candidate that never reached a verdict leaves no epoch record and the
        // incumbent is kept (#213).
        let Some(outcome) = outcome else {
            // The last candidate built was cut before its verdict.
            attempts += u64::from(backtracks) + 1;
            unjudged += 1;
            break;
        };
        attempts += ladder_rungs.map_or(u64::from(backtracks) + 1, u64::from);
        let EpochOutcome {
            candidate,
            deltas,
            after_mse,
            score: candidate_score,
            reason,
            realised_step_scale,
            update,
            update_scale,
            trimmed_genes,
            partial,
        } = outcome;
        let accepted = reason.accepted();
        if let (Some(run), Some(proposed)) = (&mut variational, &proposal) {
            run.settle(accepted);
            record
                .epochs
                .push(epoch_record(epoch, proposed, accepted, mode));
        }
        fs::write(
            req.output_dir.join("candidate.json"),
            width.checked_json_pretty(&candidate)?,
        )
        .map_err(|e| e.to_string())?;
        // NEAT-AI's traceStore keys off "did this iteration make the network
        // worse", not off the accept flag — under --accept-always a kept but
        // worse candidate is still a failed candidate worth capturing (#78).
        // Under scorer-guided acceptance "worse" is the scorer's verdict, not
        // the slice's (#104). A partial epoch compares its own verified window.
        let improved = if scorer_acceptance.is_some() {
            accepted
        } else if let Some(verified) = partial {
            after_mse < verified.before_mse
        } else {
            after_mse < best_mse
        };
        if let Some(store) = req.trace_store {
            let trace = build_creature_trace(&candidate, &report)?;
            let path = if improved {
                req.output_dir.join(BEST_TRACE_FILE)
            } else {
                store
                    .join(FAILED_TRACE_DIR)
                    .join(format!("epoch-{epoch}.json"))
            };
            write_creature_trace(&path, &trace)?;
        }
        let baseline_fitness = incumbent_score.as_ref().map(|s| s.score);
        if accepted {
            weights_moved |= proposal.is_some()
                && incumbent
                    .synapses
                    .iter()
                    .map(|s| s.weight)
                    .ne(candidate.synapses.iter().map(|s| s.weight));
            incumbent = candidate;
            best_mse = after_mse;
            accepted_epochs += 1;
            best = match partial {
                Some(verified) => ErrorMeasure::Partial {
                    mse: after_mse,
                    records: verified.records,
                },
                None => ErrorMeasure::Full {
                    mse: after_mse,
                    records: report.records,
                },
            };
            if let Some(scored) = candidate_score.clone() {
                incumbent_score = Some(scored);
            }
        }
        let (before_mse, records) = match partial {
            Some(verified) => (verified.before_mse, verified.records),
            None => (report.mse, report.records),
        };
        let rec = TrainEpochRecord {
            kind: "epoch".into(),
            epoch,
            before_mse,
            after_mse,
            records,
            partial: partial.is_some(),
            learning_rate: lr,
            accepted,
            accept_reason: reason,
            baseline_score: scorer_acceptance
                .is_some()
                .then_some(baseline_fitness)
                .flatten(),
            candidate_score: candidate_score.as_ref().map(|s| s.score),
            score_delta: candidate_score
                .as_ref()
                .zip(baseline_fitness)
                .map(|(s, base)| s.score - base),
            backtracks,
            ladder_rungs,
            step_scale,
            realised_step_scale,
            update,
            update_scale,
            trimmed_genes,
            hidden_biases: deltas.hidden_biases,
            output_biases: deltas.output_biases,
            hidden_weights: deltas.hidden_weights,
            output_weights: deltas.output_weights,
        };
        journal.push_str(&serde_json::to_string(&rec).map_err(|e| e.to_string())?);
        journal.push('\n');
        if partial.is_none() {
            completed_epochs += 1;
        }
        // Per-epoch progress stays in journal.jsonl only — do not eprintln here.
        // Memetic / Deno FFI callers run many trainDir jobs in one process; epoch
        // spam on stderr drowns the host (NEAT-AI parallel tests / evolve).
        // With deterministic accumulation (full sparse ratio, no random
        // samples) a rejected epoch would recompute the identical learning —
        // further epochs cannot make progress, so stop early (#38).
        if timeout.is_some() {
            break;
        }
        // A variational run's retry is a new candidate: it draws fresh noise, or
        // for a point estimate steps half as far.
        if variational.is_none()
            && !accepted
            && req.config.sparse_ratio >= 1.0
            && req.config.disable_random_samples
        {
            break;
        }
        // NEAT-AI `targetError` (#4241): stop once the best error meets it.
        if reached_target_error(req.target_error, &best) {
            break;
        }
    }

    // A proposal the deadline left unjudged is dropped from the posterior.
    if let Some(run) = &mut variational {
        run.settle(false);
    }

    // Issue #94 — the output gate. Once per completed run, never per epoch:
    // the intermediate `candidate.json` dumps above are working state, while
    // this is the creature the run hands back. Everything downstream (the
    // scorer copy, `best.json`, `TrainResult`) is on the far side of it, so a
    // run that diverged into a `NaN` bias fails here rather than shipping a
    // broken creature.
    let produced_by = format!(
        "train run in {} after {} epochs ({accepted_epochs} accepted)",
        req.output_dir.display(),
        req.epochs
    );
    topology.assert_valid(&incumbent, &produced_by)?;
    if let Some(source) = &frozen_source {
        crate::validate::assert_frozen_kept(source, &incumbent, &produced_by)?;
    }

    // Score before writing best.json so GRQ can read `score` / `backpropagation`
    // tags without a second rescore pass (GRQ #3991). Untagged best.json when
    // --scorer is omitted — callers that need the gate must pass a scorer.
    // Finalisation scans obey the same rule as the loop: none starts once the
    // deadline has expired, and a timed-out run never re-evaluates the corpus (#213).
    let mut best_score = None;
    let compact_best = width.checked_json_pretty(&incumbent)?;
    if let Some(scorer) = req.scorer {
        if baseline_score.is_none() {
            if timeout.is_none() && !expired() {
                baseline_score = Some(score_creature(
                    scorer,
                    &text,
                    req.training_data,
                    &score_dir.join("baseline"),
                )?);
                scorer_runs += 1;
            } else {
                timeout = timeout.or(Some(TimeoutPhase::Scoring));
            }
        }
        // A scorer-guided run already scored the winner inside the loop, and
        // `incumbent_score` was measured on the identical bytes `compact_best`
        // holds — re-running a full-corpus scorer to learn the same number
        // would double the cost of every accepted epoch (#104).
        best_score = match incumbent_score {
            Some(scored) => Some(scored),
            None if timeout.is_none() && !expired() => {
                let scored = score_creature(
                    scorer,
                    &compact_best,
                    req.training_data,
                    &score_dir.join("best"),
                )?;
                scorer_runs += 1;
                Some(scored)
            }
            None => {
                timeout = timeout.or(Some(TimeoutPhase::Scoring));
                None
            }
        };
        if let (Some(baseline), Some(best)) = (&baseline_score, &best_score) {
            meta.stamp_train_result(&BackpropProgress {
                accepted_epochs,
                epochs: req.epochs,
                score: best.score,
                error: best.error,
                opening_score: baseline.score,
            });
        } else if timeout.is_some() && accepted_epochs > 0 && best_score.is_none() {
            // The input's measurements describe different weights from the
            // retained, unscored creature. Preserve unrelated pedigree tags.
            meta.tags
                .retain(|tag| !matches!(tag.name.as_str(), "score" | "error" | "backpropagation"));
        }
    }

    record.coverage = variational.as_ref().map(|run| run.coverage().clone());
    record.usage = variational.as_ref().map(|run| run.usage().clone());
    record.finish(FinishArgs {
        status: if timeout.is_some() {
            RunStatus::TimedOut
        } else {
            RunStatus::Completed
        },
        timeout_phase: timeout,
        attempts,
        unjudged_attempts: unjudged,
        accepted_epochs,
        weights_moved,
        completed_epochs,
        scorer_runs,
        baseline_score: baseline_score.as_ref().map(|s| s.score),
        best_score: best_score.as_ref().map(|s| s.score),
    });
    // Ordinary runs add no tag, so their `best.json` is unchanged.
    if record.contributed {
        meta.record_variational_run(&record.provenance_entry());
    }

    // Refuses (and writes nothing) if the width drifted or is < 1 (#92).
    let best_json = serialize_creature_with_meta(&incumbent, &meta, width)?;
    fs::write(req.output_dir.join("best.json"), &best_json).map_err(|e| e.to_string())?;
    if let Some(phase) = timeout {
        let stopped = TrainTimedOutRecord {
            kind: "timedOut".into(),
            phase,
            completed_epochs,
            weights_changed: accepted_epochs > 0,
            deadline_epoch_ms: deadline
                .map(Deadline::epoch_ms)
                .ok_or("internal: timeout recorded without a deadline")?,
        };
        journal.push_str(&serde_json::to_string(&stopped).map_err(|e| e.to_string())?);
        journal.push('\n');
    }
    fs::write(&journal_path, journal).map_err(|e| e.to_string())?;

    record.training_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    // Written as `incomplete` first, so a diagnostics failure still leaves the
    // run's totals and outcome on disk.
    let finished = record.status;
    record.status = RunStatus::Incomplete;
    record.elapsed_ms = record.training_ms;
    record.write(req.output_dir)?;

    // Diagnostics only, after `best.json` and the journal so that an expiring
    // host cannot lose them: nothing here changes `timeout`, the journal or the
    // creature, and an ordinary run without held-out data reads neither the
    // clock nor the corpus.
    run_diagnostics(
        &mut record,
        variational.as_ref(),
        DiagnosticsInput {
            incumbent: &incumbent,
            parent: parent.as_ref(),
            training_data: req.training_data,
            held_out: req.variational.held_out.as_deref(),
            selection,
            measure,
            timed_out: timeout.is_some(),
            deadline,
        },
    )?;
    record.status = finished;
    record.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    record.process_peak_rss_kb = process_peak_rss_kb();
    record.write(req.output_dir)?;

    let status = match timeout {
        Some(phase) => TrainStatus::TimedOut {
            phase,
            completed_epochs,
            weights_changed: accepted_epochs > 0,
        },
        None => TrainStatus::Completed,
    };
    Ok(TrainResult {
        creature: incumbent,
        best_json,
        baseline,
        best,
        accepted_epochs,
        completed_epochs,
        baseline_score,
        best_score,
        status,
        variational: record,
    })
}

/// What the post-training diagnostics read.
struct DiagnosticsInput<'a> {
    incumbent: &'a CreatureExport,
    parent: Option<&'a CreatureExport>,
    training_data: &'a Path,
    held_out: Option<&'a Path>,
    selection: RecordSelection<'a>,
    measure: TrainMeasure<'a>,
    timed_out: bool,
    deadline: Option<&'a Deadline<'a>>,
}

/// Fill in the record's predictive and held-out reports, and why any was
/// skipped.
fn run_diagnostics(
    record: &mut VariationalRunRecord,
    variational: Option<&VariationalRun>,
    input: DiagnosticsInput<'_>,
) -> Result<(), String> {
    let DiagnosticsInput {
        incumbent,
        parent,
        training_data,
        held_out,
        selection,
        measure,
        timed_out,
        deadline,
    } = input;
    let posterior =
        variational.filter(|_| record.settings.mode.value == VariationalMode::Variational);
    let mut skipped = Vec::new();
    let mut over_memory = Vec::new();
    // A report over the memory limit is not attempted.
    let fits = posterior.filter(|run| run.predictive_fits(PREDICTIVE_SAMPLES));
    if posterior.is_some() && fits.is_none() {
        over_memory.push("posterior predictive");
        if held_out.is_some() {
            over_memory.push("held-out posterior predictive");
        }
    }
    if let Some(run) = fits {
        if !timed_out {
            record.predictive = run.predictive(
                incumbent,
                training_data,
                selection,
                measure.effective_weights(),
                PREDICTIVE_RECORDS,
                PREDICTIVE_SAMPLES,
                deadline,
            )?;
        }
        if record.predictive.is_none() {
            skipped.push("posterior predictive");
        }
    }
    if let (Some(dir), Some(parent)) = (held_out, parent) {
        if !timed_out {
            record.held_out = evaluate_held_out(dir, measure, parent, incumbent, fits, deadline)?;
        }
        match &record.held_out {
            None => skipped.push("held-out evaluation"),
            Some(report) if fits.is_some() && report.predictive.is_none() => {
                skipped.push("held-out posterior predictive");
            }
            Some(_) => {}
        }
    }
    let why = if timed_out {
        "run timed out"
    } else {
        "deadline expired"
    };
    let reasons: Vec<String> = [(why, skipped), ("memory limit", over_memory)]
        .into_iter()
        .filter(|(_, what)| !what.is_empty())
        .map(|(why, what)| format!("{why}: skipped {}", what.join(", ")))
        .collect();
    record.diagnostics_skipped = (!reasons.is_empty()).then(|| reasons.join("; "));
    Ok(())
}

/// Default output directory name.
pub fn default_output_dir() -> PathBuf {
    PathBuf::from(".backprop")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backprop::BackpropConfig;
    use std::io::Write;
    use tempfile::tempdir;

    /// Journalling the crate version is what remote GRQ runners use to spot a
    /// stale binary, so assert it off a real `run_train` journal rather than
    /// off a struct literal (#25).
    #[test]
    fn journal_header_carries_crate_version() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        // input=1 → identity chain → 1; target=2 so there is error to learn.
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &BackpropConfig::default(),
            epochs: 1,
            max_records: Some(1),
            seed: 7,
            output_dir: &out,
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
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();

        let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        let first_line = journal.lines().next().expect("journal has a header line");
        let header: TrainJournalHeader = serde_json::from_str(first_line).unwrap();
        assert_eq!(header.kind, "runHeader");
        assert_eq!(header.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(header.seed, 7);
    }

    /// The journal is how a remote GRQ runner audits which slice an epoch
    /// scored, so the sampled cap has to be visible there (#77).
    #[test]
    fn journal_header_records_the_sampled_slice() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        // Two files of ten records: a cap of 4 is a rate of 0.2, so each file
        // contributes ceil(10 × 0.2) = 2 records.
        for file in 0..2u32 {
            let mut f = fs::File::create(data.join(format!("{file}.bin"))).unwrap();
            for i in 0..10u32 {
                f.write_all(&1.0f32.to_le_bytes()).unwrap();
                f.write_all(&((file * 10 + i) as f32).to_le_bytes())
                    .unwrap();
            }
        }
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &BackpropConfig::default(),
            epochs: 1,
            max_records: Some(4),
            seed: 3,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
            output_dir: &out,
            scorer: None,
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: true,
            max_backtracks: 0,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
        })
        .unwrap();

        let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        let mut lines = journal.lines();
        let header: TrainJournalHeader = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(header.max_records, Some(4));
        assert_eq!(header.sampled_records, Some(4));
        assert_eq!(header.total_records, Some(20));
        assert!(!header.disable_random_samples);

        // The epoch scored the sampled slice, not the whole corpus.
        let epoch: TrainEpochRecord = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(epoch.records, 4);
    }

    #[test]
    fn one_epoch_identity_chain_can_accept() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        // input=1 → identity chain → 1; target=2 so there is error to learn.
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        let cfg = BackpropConfig::default();
        let result = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &cfg,
            epochs: 1,
            max_records: Some(1),
            seed: 1,
            output_dir: &out,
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
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        assert!(result.baseline.full_mse().unwrap() > 0.0);
        assert!(out.join("best.json").is_file());
        assert!(out.join("journal.jsonl").is_file());
    }

    /// Issue #238: a run that accepts an epoch hands back the frozen bias and
    /// weight bit-identical, with their marks, while unfrozen genes learn.
    #[test]
    fn a_trained_creature_keeps_its_frozen_values_and_marks() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.125,"squash":"IDENTITY","frozen":true},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":0.75,"frozen":true},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        let cfg = BackpropConfig::default();
        let result = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &cfg,
            epochs: 1,
            max_records: Some(1),
            seed: 1,
            output_dir: &out,
            scorer: None,
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: true,
            max_backtracks: 0,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        assert!(result.baseline.full_mse().unwrap() > 0.0);
        let best =
            neat_core::parse_creature_json(&fs::read_to_string(out.join("best.json")).unwrap())
                .unwrap();
        let h1 = best.neurons.iter().find(|n| n.uuid == "h1").unwrap();
        assert!(h1.is_frozen());
        assert_eq!(h1.bias.to_bits(), 0.125_f64.to_bits());
        let frozen_edge = best.synapses.iter().find(|s| s.to_uuid == "h1").unwrap();
        assert!(frozen_edge.is_frozen());
        assert_eq!(frozen_edge.weight.to_bits(), 0.75_f64.to_bits());
        // The unfrozen control learned, so the run did apply an update.
        let o1 = best.neurons.iter().find(|n| n.uuid == "o1").unwrap();
        let out_edge = best.synapses.iter().find(|s| s.to_uuid == "o1").unwrap();
        assert!(o1.bias != 0.0 || out_edge.weight != 1.0, "nothing learned");
    }

    #[test]
    fn rejected_deterministic_epoch_stops_early() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        // input=1 → identity chain → 1; target=1 so MSE is already 0 and no
        // apply can strictly improve it — every epoch must reject.
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        let result = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &BackpropConfig::default(),
            epochs: 5,
            max_records: Some(1),
            seed: 1,
            output_dir: &out,
            scorer: None,
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: false,
            max_backtracks: 2,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        assert_eq!(result.accepted_epochs, 0);
        let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        let epoch_lines = journal
            .lines()
            .filter(|l| l.contains("\"kind\":\"epoch\""))
            .count();
        // Deterministic accumulation + rejection → early stop after epoch 1,
        // not 5 identical rejected epochs (#38).
        assert_eq!(epoch_lines, 1);
    }

    #[test]
    fn backtracking_accepts_when_full_step_overshoots() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        // input=1 → identity chain → 1; target=1.5. With a large learning
        // rate the proposed jump overshoots past the target (worse MSE at
        // full step) but a halved step lands closer — the line search must
        // find it instead of rejecting the epoch.
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&1.5f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let cfg = BackpropConfig {
            learning_rate: 1.0,
            initial_learning_rate: 1.0,
            ..BackpropConfig::default()
        };
        let out_no_ls = dir.path().join("out-no-ls");
        let baseline = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &cfg,
            epochs: 1,
            max_records: Some(1),
            seed: 1,
            output_dir: &out_no_ls,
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
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        let out_ls = dir.path().join("out-ls");
        let with_ls = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &cfg,
            epochs: 1,
            max_records: Some(1),
            seed: 1,
            output_dir: &out_ls,
            scorer: None,
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: false,
            max_backtracks: 8,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        // The line-search run must never do worse than the single-attempt
        // run, and when the full step overshoots it must recover an accept.
        assert!(with_ls.best.full_mse().unwrap() <= baseline.best.full_mse().unwrap());
        if baseline.accepted_epochs == 0 {
            assert_eq!(with_ls.accepted_epochs, 1);
            let journal = fs::read_to_string(out_ls.join("journal.jsonl")).unwrap();
            assert!(journal.contains("\"backtracks\":"));
        }
    }

    /// Two dense identity layers into one output — many genes, many paths, so
    /// per-gene proposals (each computed as if the others hold still) compound
    /// when applied together.
    fn dense_creature_json(layer_a: usize, layer_b: usize) -> String {
        let mut neurons = Vec::new();
        for i in 0..layer_a {
            neurons.push(format!(
                r#"{{"type":"hidden","uuid":"a{i}","bias":0.01,"squash":"IDENTITY"}}"#
            ));
        }
        for j in 0..layer_b {
            neurons.push(format!(
                r#"{{"type":"hidden","uuid":"b{j}","bias":0.01,"squash":"IDENTITY"}}"#
            ));
        }
        neurons.push(r#"{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}"#.to_string());
        // Synapses must be emitted sorted by (from, to) neuron index — the
        // `SORT_FAILURE` rule `neat_core::creature_validate` enforces. Index
        // order here is input-0, a0..aN, b0..bN, o1, so every `input-0` edge
        // comes first, then each `a` layer's edges, then the `b` layer's.
        let mut synapses = Vec::new();
        for i in 0..layer_a {
            synapses.push(format!(
                r#"{{"fromUUID":"input-0","toUUID":"a{i}","weight":0.1}}"#
            ));
        }
        for i in 0..layer_a {
            for j in 0..layer_b {
                synapses.push(format!(
                    r#"{{"fromUUID":"a{i}","toUUID":"b{j}","weight":0.05}}"#
                ));
            }
        }
        for j in 0..layer_b {
            synapses.push(format!(
                r#"{{"fromUUID":"b{j}","toUUID":"o1","weight":0.05}}"#
            ));
        }
        format!(
            r#"{{"semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[{}],"synapses":[{}]}}"#,
            neurons.join(","),
            synapses.join(",")
        )
    }

    /// `y = 0.5x + 0.25` over a deterministic sweep of inputs.
    fn write_linear_records(path: &Path, count: usize) {
        let mut f = fs::File::create(path).unwrap();
        for i in 0..count {
            let x = (i as f32) / (count as f32) * 2.0 - 1.0;
            f.write_all(&x.to_le_bytes()).unwrap();
            f.write_all(&(0.5 * x + 0.25).to_le_bytes()).unwrap();
        }
    }

    fn run_at_step(
        creature: &Path,
        data: &Path,
        out: &Path,
        step_scale: f64,
        learning_rate: f64,
    ) -> TrainResult {
        let cfg = BackpropConfig {
            learning_rate,
            initial_learning_rate: learning_rate,
            ..BackpropConfig::default()
        };
        run_train(TrainRequest {
            creature: TrainCreature::Path(creature),
            training_data: data,
            config: &cfg,
            epochs: 1,
            max_records: None,
            seed: 1,
            output_dir: out,
            scorer: None,
            apply: ApplyOptions {
                step_scale,
                ..ApplyOptions::default()
            },
            // Keep the candidate either way so the raw post-apply MSE of each
            // step scale is comparable.
            acceptance: AcceptanceMode::Mse,
            accept_always: true,
            max_backtracks: 0,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap()
    }

    #[test]
    fn default_step_scale_improves_where_the_full_step_overshoots() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        write_linear_records(&data.join("0.bin"), 64);
        let creature_path = dir.path().join("creature.json");
        fs::write(&creature_path, dense_creature_json(8, 8)).unwrap();

        let full = run_at_step(
            &creature_path,
            &data,
            &dir.path().join("out-full"),
            1.0,
            0.5,
        );
        let default = run_at_step(
            &creature_path,
            &data,
            &dir.path().join("out-default"),
            DEFAULT_STEP_SCALE,
            0.5,
        );
        assert!(
            full.best.full_mse().unwrap() > full.baseline.full_mse().unwrap(),
            "full step should overshoot: {} -> {}",
            full.baseline.full_mse().unwrap(),
            full.best.full_mse().unwrap()
        );
        assert!(
            default.best.full_mse().unwrap() < default.baseline.full_mse().unwrap(),
            "sweep-informed step should improve: {} -> {}",
            default.baseline.full_mse().unwrap(),
            default.best.full_mse().unwrap()
        );
    }

    #[test]
    fn decay_strategy_lowers_the_learning_rate_each_epoch() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let cfg = BackpropConfig {
            learning_rate_strategy: crate::backprop::LearningRateStrategy::Decay,
            learning_rate: 0.1,
            initial_learning_rate: 0.1,
            learning_rate_decay: 0.5,
            ..BackpropConfig::default()
        };
        let out = dir.path().join("out");
        run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &cfg,
            epochs: 3,
            max_records: Some(1),
            seed: 1,
            output_dir: &out,
            scorer: None,
            // accept_always keeps all three epochs running so the schedule is
            // observable end to end.
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: true,
            max_backtracks: 0,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        let rates: Vec<f64> = journal
            .lines()
            .filter(|l| l.contains("\"kind\":\"epoch\""))
            .map(|l| {
                serde_json::from_str::<TrainEpochRecord>(l)
                    .unwrap()
                    .learning_rate
            })
            .collect();
        assert_eq!(rates.len(), 3);
        assert!((rates[0] - 0.1).abs() < 1e-12, "epoch 1 lr {}", rates[0]);
        assert!((rates[1] - 0.05).abs() < 1e-12, "epoch 2 lr {}", rates[1]);
        assert!((rates[2] - 0.025).abs() < 1e-12, "epoch 3 lr {}", rates[2]);
    }

    #[test]
    fn fixed_strategy_journals_a_constant_learning_rate() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
            }"#,
        )
        .unwrap();
        let out = dir.path().join("out");
        run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &BackpropConfig::default(),
            epochs: 2,
            max_records: Some(1),
            seed: 1,
            output_dir: &out,
            scorer: None,
            apply: ApplyOptions::default(),
            acceptance: AcceptanceMode::Mse,
            accept_always: true,
            max_backtracks: 0,
            step_scale_ladder: &[],
            trust_region: TrustRegion::default(),
            trace_store: None,
            cost: TrainCost::Mse,
            output_weights: None,
            target_error: None,
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap();
        let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        for line in journal.lines().filter(|l| l.contains("\"kind\":\"epoch\"")) {
            let rec: TrainEpochRecord = serde_json::from_str(line).unwrap();
            assert!((rec.learning_rate - 0.01).abs() < 1e-12);
        }
    }

    /// The line search must always make progress: under a trust region the
    /// requested step alone can be halved several times while the *applied*
    /// step stays pinned at the budget (#109).
    #[test]
    fn a_backtrack_halves_the_step_that_was_actually_applied() {
        // No budget: the realised step is the requested one, so this is the
        // historical halving, unchanged.
        assert!((next_backtrack_step(0.01, 0.01) - 0.005).abs() < 1e-18);
        // Budget-clipped: halve the clip, not the request, so the next attempt
        // is strictly smaller than the update just rejected.
        assert!((next_backtrack_step(0.01, 0.001) - 0.0005).abs() < 1e-18);
        // A realised step above the request (impossible today, but the region
        // must never be able to grow the search) cannot widen the next step.
        assert!((next_backtrack_step(0.01, 0.5) - 0.005).abs() < 1e-18);
        // Nothing usable to halve — fall back to halving the request rather
        // than seeding the next attempt with a zero the applier reads as 1.0.
        for unusable in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                (next_backtrack_step(0.01, unusable) - 0.005).abs() < 1e-18,
                "{unusable}"
            );
        }
    }

    #[test]
    fn rejects_reentrant_creature() {
        let dir = tempdir().unwrap();
        let data = dir.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut f = fs::File::create(data.join("0.bin")).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        let creature_path = dir.path().join("creature.json");
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":false,"input":1,"output":1,
              "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
            }"#,
        )
        .unwrap();
        let err = run_train(TrainRequest {
            creature: TrainCreature::Path(&creature_path),
            training_data: &data,
            config: &BackpropConfig::default(),
            epochs: 1,
            max_records: Some(1),
            seed: 1,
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
            disable_random_samples: false,
            variational: VariationalOptions::ordinary(),
        })
        .unwrap_err();
        assert!(err.contains("forward-only"));
    }

    /// The variational run `options` ask for on a one-weight creature under
    /// `limit` bytes.
    fn limited_run(
        options: VariationalOptions,
        limit: u64,
    ) -> (CreatureExport, ResolvedSettings, VariationalRun) {
        let creature = neat_core::parse_creature_json(
            r#"{"input":1,"output":1,"forwardOnly":true,
              "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":0.5}]}"#,
        )
        .unwrap();
        let mut settings = resolve_settings(&options, 1).unwrap();
        let run = build_variational_run(
            &mut settings,
            &creature,
            ApplyOptions::default(),
            &BackpropConfig::default(),
            limit,
        )
        .unwrap()
        .unwrap();
        (creature, settings, run)
    }

    /// Variational, with more than one sample drawn.
    fn drawn_samples() -> VariationalOptions {
        (0..100)
            .map(|seed| VariationalOptions {
                mode: Some(VariationalMode::Variational),
                seed: Some(seed),
                ..VariationalOptions::default()
            })
            .find(|o| resolve_settings(o, 1).unwrap().samples.value > 1)
            .expect("a seed draws several samples")
    }

    #[test]
    fn a_lowered_sample_count_is_recorded_in_the_settings() {
        let drawn = resolve_settings(&drawn_samples(), 1).unwrap().samples.value;
        // State 112 and 424 a sample: room for one.
        let (_, settings, _) = limited_run(drawn_samples(), 112 + 424);
        assert!(drawn > 1);
        assert_eq!(settings.samples.value, 1);
        assert_eq!(settings.samples.source, SettingSource::Constrained);
        assert_eq!(
            settings.samples.note,
            Some(format!(
                "drew {drawn}; lowered to stay within the memory limit"
            ))
        );
    }

    #[test]
    fn an_over_memory_predictive_report_is_skipped_and_held_out_errors_kept() {
        let (creature, settings, run) = limited_run(drawn_samples(), 112 + 424);
        let dir = tempdir().unwrap();
        // input 1.0, target 1.0: the creature predicts 0.5.
        let mut bytes = 1.0f32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        fs::write(dir.path().join("0.bin"), bytes).unwrap();
        let mut record = VariationalRunRecord::new(RunStart {
            run_seed: 1,
            settings,
            creature_text: "{}",
            corpus: None,
            budget: RunBudget::default(),
            run_options: String::new(),
        });
        run_diagnostics(
            &mut record,
            Some(&run),
            DiagnosticsInput {
                incumbent: &creature,
                parent: Some(&creature),
                training_data: dir.path(),
                held_out: Some(dir.path()),
                selection: RecordSelection::Prefix(None),
                measure: TrainMeasure::new(TrainCost::Mse, None),
                timed_out: false,
                deadline: None,
            },
        )
        .unwrap();
        assert_eq!(
            record.diagnostics_skipped.as_deref(),
            Some("memory limit: skipped posterior predictive, held-out posterior predictive")
        );
        assert!(record.predictive.is_none());
        let held = record.held_out.unwrap();
        assert_eq!((held.parent_error, held.clone_error), (0.25, 0.25));
        assert!(held.predictive.is_none());
    }
}
