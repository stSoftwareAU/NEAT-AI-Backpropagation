//! Experimental standalone backpropagation CLI.

use clap::parser::ValueSource;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use neat_ai_backpropagation::backprop::{ApplyOptions, BackpropConfig, LearningRateStrategy};
use neat_ai_backpropagation::deadline::Deadline;
use neat_ai_backpropagation::ffi::{TRAIN_RESULT_FILE, build_train_response, capabilities_json};
use neat_ai_backpropagation::ladder::{DEFAULT_STEP_SCALE_LADDER_CSV, parse_step_scale_ladder};
use neat_ai_backpropagation::train::{
    AcceptanceMode, DEFAULT_MIN_SCORE_IMPROVEMENT, DEFAULT_STEP_SCALE, TrainCreature, TrainRequest,
    default_output_dir, resolve_acceptance, run_train_until,
};
use neat_ai_backpropagation::trust_region::TrustRegion;
use neat_ai_backpropagation::{
    TrainCost, TrainMeasure, VARIATIONAL_RECORD_FILE, VariationalOptions, VariationalRunRecord,
};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(name = "neat_ai_backpropagation")]
#[command(about = "Experimental standalone backpropagation for production NEAT-AI creatures")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// Learning-rate strategy selectable from the CLI (mirrors [`LearningRateStrategy`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LearningRateStrategyArg {
    /// Constant learning rate.
    Fixed,
    /// Multiplicative decay each epoch.
    Decay,
    /// Boost / shrink from epoch-to-epoch MSE feedback.
    Adaptive,
    /// Decay with a periodic warm restart.
    WarmRestart,
}

impl LearningRateStrategyArg {
    /// Map the CLI value onto the library strategy.
    fn to_config(self) -> LearningRateStrategy {
        match self {
            Self::Fixed => LearningRateStrategy::Fixed,
            Self::Decay => LearningRateStrategy::Decay,
            Self::Adaptive => LearningRateStrategy::Adaptive,
            Self::WarmRestart => LearningRateStrategy::WarmRestart,
        }
    }
}

/// What decides accept / rollback, selectable from the CLI (#104).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AcceptanceModeArg {
    /// Training-slice MSE (the historical behaviour).
    Mse,
    /// `NEAT-AI-scorer` fitness — requires `--scorer`.
    Scorer,
}

impl AcceptanceModeArg {
    /// Map the CLI value onto the library acceptance mode, refusing scorer
    /// settings an MSE run would ignore.
    fn to_config(
        self,
        min_improvement: f64,
        mse_pre_screen: bool,
    ) -> Result<AcceptanceMode, String> {
        resolve_acceptance(self == Self::Scorer, min_improvement, mse_pre_screen)
    }
}

/// Corpus slice of `train` (issue #137).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct CorpusArgs {
    /// Max records to consume (omit for the full directory).
    ///
    /// `train` honours it as a rate over the whole corpus: every `.bin` file
    /// contributes ceil(file_records × max_records / total_records)
    /// seeded-random records, matching NEAT-AI trainingSampleRate.
    #[arg(long)]
    max_records: Option<u64>,
    /// Seed for sparse selection and record sampling.
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

/// Learning rate and per-gene clamps of `train` (issue #137).
#[derive(Debug, Clone, Args)]
struct RateArgs {
    /// Learning rate — the initial rate under `--learning-rate-strategy`.
    #[arg(long, default_value_t = 0.01)]
    learning_rate: f64,
    /// Maximum |Δbias| per apply / propose (TS trainDir default is 1).
    #[arg(long, default_value_t = 1.0)]
    maximum_bias_adjustment_scale: f64,
    /// Maximum |Δweight| per apply / propose.
    #[arg(long, default_value_t = 1.0)]
    maximum_weight_adjustment_scale: f64,
}

impl RateArgs {
    /// Fixed-strategy config that [`train_backprop_config`] builds on.
    fn to_config(&self) -> BackpropConfig {
        BackpropConfig {
            learning_rate: self.learning_rate,
            initial_learning_rate: self.learning_rate,
            maximum_bias_adjustment_scale: self.maximum_bias_adjustment_scale,
            maximum_weight_adjustment_scale: self.maximum_weight_adjustment_scale,
            ..BackpropConfig::default()
        }
    }
}

/// Which genes an apply / propose may touch (issue #137).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct GeneScopeArgs {
    /// Restrict to output neurons and the synapses that target them.
    #[arg(long, default_value_t = false)]
    outputs_only: bool,
    /// Restrict to hidden / constant genes (skip output).
    #[arg(long, default_value_t = false)]
    hidden_only: bool,
}

/// Build the `train` backprop config from its CLI arguments.
fn train_backprop_config(
    rate: &RateArgs,
    strategy: LearningRateStrategyArg,
    learning_rate_decay: f64,
    normalise_gradients: bool,
) -> BackpropConfig {
    BackpropConfig {
        learning_rate_strategy: strategy.to_config(),
        learning_rate_decay,
        normalise_gradients,
        ..rate.to_config()
    }
}

/// Build the `train` trust-region budget from its CLI arguments (#109).
///
/// All-`None` is the fixed-step parity mode; the library validates each budget
/// before the corpus is read.
fn train_trust_region(
    l2: Option<f64>,
    rms: Option<f64>,
    relative_rms: Option<f64>,
    bias_l2: Option<f64>,
    weight_l2: Option<f64>,
    max_changed_genes: Option<usize>,
) -> TrustRegion {
    TrustRegion {
        l2,
        rms,
        relative_rms,
        bias_l2,
        weight_l2,
        max_changed_genes,
    }
}

// `Capabilities` is a unit variant; the enum is parsed once per process, so
// boxing `Train` would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum Commands {
    /// trainDir-style epochs: apply only when post-apply MSE improves.
    Train {
        /// Creature JSON (UUID-only export).
        creature: PathBuf,
        /// Directory of little-endian f32 `.bin` records.
        training_data: PathBuf,
        /// Epochs to run.
        #[arg(long, default_value_t = 1)]
        epochs: u64,
        #[command(flatten)]
        corpus: CorpusArgs,
        /// Take each file's leading records for --max-records instead of a
        /// seeded random draw (NEAT-AI disableRandomSamples).
        #[arg(long, default_value_t = false)]
        disable_random_samples: bool,
        #[command(flatten)]
        rate: RateArgs,
        /// Learning-rate schedule across epochs.
        #[arg(long, value_enum, default_value = "fixed")]
        learning_rate_strategy: LearningRateStrategyArg,
        /// Per-epoch decay factor for the decay / warm-restart strategies.
        #[arg(long, default_value_t = 0.95)]
        learning_rate_decay: f64,
        /// Divide multi-path gradients by sqrt(path count) (NEAT-AI #1872).
        #[arg(long, default_value_t = false)]
        normalise_gradients: bool,
        /// Multiply (proposed − current) by this factor before writing.
        #[arg(long, default_value_t = DEFAULT_STEP_SCALE)]
        step_scale: f64,
        /// Trust region (#109): maximum L2 norm of the whole-creature update.
        ///
        /// The proposal is measured at --step-scale and the *whole* update is
        /// rescaled when it exceeds the budget, so the aggregate move stays a
        /// stable size as the creature grows. Omit every --trust-region-* flag
        /// for the fixed-step parity mode.
        #[arg(long)]
        trust_region_l2: Option<f64>,
        /// Trust region: maximum RMS per-gene delta of the update.
        #[arg(long)]
        trust_region_rms: Option<f64>,
        /// Trust region: maximum RMS *relative* parameter change (Δ / value).
        #[arg(long)]
        trust_region_relative_rms: Option<f64>,
        /// Trust region: maximum L2 norm of the bias genes alone.
        #[arg(long)]
        trust_region_bias_l2: Option<f64>,
        /// Trust region: maximum L2 norm of the weight genes alone.
        #[arg(long)]
        trust_region_weight_l2: Option<f64>,
        /// Trust region: maximum genes one update may move. The largest moves
        /// are kept; the rest are held at their incumbent value.
        #[arg(long)]
        trust_region_max_genes: Option<usize>,
        /// Comma-separated step scales to score as a ladder (#106).
        ///
        /// Requires `--acceptance scorer`. The epoch's one accumulation is
        /// applied at every rung, the whole grid is scored in a single
        /// `rust_scorer` call, and the best scorer improvement wins —
        /// superseding the `--max-backtracks` halving search. Pass the flag
        /// without a value for the default grid.
        #[arg(long, num_args = 0..=1, default_missing_value = DEFAULT_STEP_SCALE_LADDER_CSV)]
        step_scale_ladder: Option<String>,
        #[command(flatten)]
        scope: GeneScopeArgs,
        /// What decides accept / rollback: slice MSE, or the scorer (#104).
        ///
        /// `scorer` requires `--scorer` and makes `NEAT-AI-scorer` the judge
        /// during the loop — MSE stays a journalled diagnostic.
        #[arg(long, value_enum, default_value = "mse")]
        acceptance: AcceptanceModeArg,
        /// Minimum scorer gain to keep a candidate under `--acceptance scorer`.
        #[arg(long, default_value_t = DEFAULT_MIN_SCORE_IMPROVEMENT)]
        min_score_improvement: f64,
        /// Under `--acceptance scorer`, drop a candidate whose slice MSE did
        /// not fall instead of paying for a scorer run.
        #[arg(long, default_value_t = false)]
        mse_pre_screen: bool,
        /// Keep the applied creature even if slice MSE rose.
        #[arg(long, default_value_t = false)]
        accept_always: bool,
        /// Backtracking line search (#38): halvings of step-scale to retry a
        /// rejected apply with, reusing the epoch's accumulated learning.
        #[arg(long, default_value_t = 6)]
        max_backtracks: u32,
        /// Optional `rust_scorer` binary for before/after score.
        #[arg(long)]
        scorer: Option<PathBuf>,
        /// Output directory for `best.json` and `journal.jsonl`.
        #[arg(long, default_value_os_t = default_output_dir())]
        output_dir: PathBuf,
        /// NEAT-AI traceStore directory for CreatureTrace artifacts.
        ///
        /// An epoch that lowered the best MSE writes `best-trace.json` beside
        /// `best.json`; one that did not writes
        /// `<store>/failed/epoch-<N>.json`, matching NEAT-AI's failed-candidate
        /// store. Omit to write no traces.
        #[arg(long)]
        trace_store: Option<PathBuf>,
        /// Absolute deadline in milliseconds since the Unix epoch (#214).
        ///
        /// The same unit and expiry as the C ABI `deadlineEpochMs`. Once it
        /// passes the run stops, keeps the learning it has accepted, and writes
        /// `result.json` with `timedOut` set. Omit for an unbounded run.
        #[arg(long)]
        deadline_epoch_ms: Option<u64>,
        /// What measures the error that picks the best epoch (NEAT-AI #4241).
        ///
        /// `MAE` and `RMSE` apply under plain acceptance only.
        #[arg(long, value_enum, default_value = "MSE")]
        cost: TrainCost,
        /// Per-output weights for `--cost`, comma-separated, one positive
        /// weight per creature output (e.g. `4,2,1,0.5,0.25`).
        ///
        /// Each output's squared error is multiplied by its weight before the
        /// mean over outputs, when judging and when training. Needs `--cost`
        /// `MSE` or `RMSE` and plain acceptance.
        #[arg(long, value_delimiter = ',', num_args = 1..)]
        output_weights: Option<Vec<f32>>,
        /// Stop after the epoch whose best error, measured with `--cost`, is at
        /// or below this value (NEAT-AI `targetError`, #4241). At least one
        /// epoch runs. Omit to run every epoch.
        #[arg(long)]
        target_error: Option<f64>,
        /// Variational (Bayes by Backprop) controls (#248).
        #[command(flatten)]
        variational: VariationalOptions,
    },
    /// Print the JSON capability probe (including deadline support) and exit (#214).
    ///
    /// An older build without this subcommand has no deadline support.
    Capabilities,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Parse the command line, noting a `train` run that was given no `--seed`.
fn parse_cli<I, T>(argv: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let matches = Cli::command().try_get_matches_from(argv)?;
    let mut cli = Cli::from_arg_matches(&matches)?;
    if let Commands::Train { variational, .. } = &mut cli.command {
        variational.run_seed_missing = matches
            .subcommand_matches("train")
            .and_then(|train| train.value_source("seed"))
            == Some(ValueSource::DefaultValue);
    }
    Ok(cli)
}

/// The one-line stderr summary of a run's variational record.
fn variational_summary(record: &VariationalRunRecord, output_dir: &Path) -> String {
    let outcome = serde_json::to_value(record.outcome)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{:?}", record.outcome));
    format!(
        "variational: run={} mode={} outcome={outcome} record={}",
        record.run_id,
        record.settings.mode.value,
        output_dir.join(VARIATIONAL_RECORD_FILE).display()
    )
}

fn run() -> Result<(), String> {
    let cli = parse_cli(std::env::args_os()).unwrap_or_else(|e| e.exit());
    match cli.command {
        Commands::Train {
            creature,
            training_data,
            epochs,
            corpus,
            disable_random_samples,
            rate,
            learning_rate_strategy,
            learning_rate_decay,
            normalise_gradients,
            step_scale,
            trust_region_l2,
            trust_region_rms,
            trust_region_relative_rms,
            trust_region_bias_l2,
            trust_region_weight_l2,
            trust_region_max_genes,
            step_scale_ladder,
            scope,
            acceptance,
            min_score_improvement,
            mse_pre_screen,
            accept_always,
            max_backtracks,
            scorer,
            output_dir,
            trace_store,
            deadline_epoch_ms,
            cost,
            output_weights,
            target_error,
            variational,
        } => {
            let cfg = train_backprop_config(
                &rate,
                learning_rate_strategy,
                learning_rate_decay,
                normalise_gradients,
            );
            // Parsed here, validated by the library — one gate every caller
            // (CLI and C ABI alike) goes through.
            let ladder = match step_scale_ladder.as_deref() {
                Some(raw) => parse_step_scale_ladder(raw)?,
                None => Vec::new(),
            };
            let trust_region = train_trust_region(
                trust_region_l2,
                trust_region_rms,
                trust_region_relative_rms,
                trust_region_bias_l2,
                trust_region_weight_l2,
                trust_region_max_genes,
            );
            let deadline = deadline_epoch_ms.map(Deadline::at_epoch_ms);
            let result = run_train_until(
                TrainRequest {
                    creature: TrainCreature::Path(&creature),
                    training_data: &training_data,
                    config: &cfg,
                    epochs,
                    max_records: corpus.max_records,
                    seed: corpus.seed,
                    disable_random_samples,
                    output_dir: &output_dir,
                    scorer: scorer.as_deref(),
                    apply: ApplyOptions {
                        step_scale,
                        outputs_only: scope.outputs_only,
                        hidden_only: scope.hidden_only,
                    },
                    trust_region,
                    acceptance: acceptance.to_config(min_score_improvement, mse_pre_screen)?,
                    accept_always,
                    max_backtracks,
                    step_scale_ladder: &ladder,
                    cost,
                    output_weights: output_weights.as_deref(),
                    target_error,
                    trace_store: trace_store.as_deref(),
                    variational,
                },
                deadline.as_ref(),
            )?;
            let show =
                |mse: Option<f64>| mse.map_or_else(|| "n/a".to_string(), |v| format!("{v:.12}"));
            eprintln!(
                "train: baseline_mse={} best_mse={} accepted_epochs={}",
                show(result.baseline.full_mse()),
                show(result.best.full_mse()),
                result.accepted_epochs
            );
            if let (Some(b), Some(a)) = (&result.baseline_score, &result.best_score) {
                eprintln!(
                    "scorer: baseline={:.12} best={:.12} Δ={:+.6e}",
                    b.score,
                    a.score,
                    a.score - b.score
                );
            }
            eprintln!("{}", variational_summary(&result.variational, &output_dir));
            let response = build_train_response(
                result,
                TrainMeasure::new(cost, output_weights.as_deref()),
                epochs,
                &output_dir,
                trace_store.as_deref(),
                deadline_epoch_ms,
            );
            if let Some(timeout) = &response.timeout {
                eprintln!(
                    "train: timed out at {:?} completed_epochs={} weights_changed={} deadline_epoch_ms={}",
                    timeout.phase,
                    timeout.completed_epochs,
                    timeout.weights_changed,
                    timeout.deadline_epoch_ms
                );
            }
            let result_path = output_dir.join(TRAIN_RESULT_FILE);
            let body = serde_json::to_string(&response)
                .map_err(|e| format!("failed to encode train result: {e}"))?;
            std::fs::write(&result_path, body)
                .map_err(|e| format!("failed to write {}: {e}", result_path.display()))?;
            eprintln!("train: wrote {}", result_path.display());
            Ok(())
        }
        Commands::Capabilities => {
            println!("{}", capabilities_json());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_ai_backpropagation::train::ScorerAcceptance;

    /// Parse a bare `train` invocation and hand back its arguments.
    fn parse_train(extra: &[&str]) -> Commands {
        let mut argv = vec!["neat_ai_backpropagation", "train", "creature.json", "data"];
        argv.extend_from_slice(extra);
        Cli::parse_from(argv).command
    }

    #[test]
    fn a_missing_seed_is_noted_though_the_run_seed_stays_one() {
        let seeds = |extra: &[&str]| {
            let mut argv = vec!["neat_ai_backpropagation", "train", "creature.json", "data"];
            argv.extend_from_slice(extra);
            match parse_cli(argv).expect("parse").command {
                Commands::Train {
                    corpus,
                    variational,
                    ..
                } => (corpus.seed, variational.run_seed_missing, variational.seed),
                Commands::Capabilities => panic!("expected train"),
            }
        };
        assert_eq!(seeds(&[]), (1, true, None));
        assert_eq!(seeds(&["--seed", "1"]), (1, false, None));
        assert_eq!(seeds(&["--variational-seed", "9"]), (1, true, Some(9)));
    }

    #[test]
    fn train_step_scale_defaults_to_at_most_one_percent() {
        let Commands::Train { step_scale, .. } = parse_train(&[]) else {
            panic!("expected train");
        };
        // #39: the old 1.0 default was 100× the 1% ceiling and overshot.
        assert!(
            step_scale <= 0.01,
            "train default step scale {step_scale} exceeds the 1% ceiling"
        );
        assert!((step_scale - DEFAULT_STEP_SCALE).abs() < 1e-12);
    }

    #[test]
    fn train_output_weights_parse_comma_separated_and_default_to_none() {
        let Commands::Train { output_weights, .. } = parse_train(&[]) else {
            panic!("expected train");
        };
        assert_eq!(output_weights, None);
        let Commands::Train { output_weights, .. } =
            parse_train(&["--output-weights", "4,2,1,0.5,0.25"])
        else {
            panic!("expected train");
        };
        assert_eq!(output_weights, Some(vec![4.0, 2.0, 1.0, 0.5, 0.25]));
    }

    #[test]
    fn train_clamps_default_to_one_not_ten() {
        let Commands::Train { rate, .. } = parse_train(&[]) else {
            panic!("expected train");
        };
        // The ±10 library default mirrors the TypeScript trainer; the CLI
        // must not inherit it (#39).
        assert!((rate.maximum_bias_adjustment_scale - 1.0).abs() < 1e-12);
        assert!((rate.maximum_weight_adjustment_scale - 1.0).abs() < 1e-12);
        assert!(
            (BackpropConfig::default().maximum_bias_adjustment_scale - 10.0).abs() < 1e-12,
            "the library default must stay at the TS value"
        );
    }

    #[test]
    fn train_learning_rate_defaults_to_fixed_schedule() {
        let Commands::Train {
            rate,
            learning_rate_strategy,
            normalise_gradients,
            ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        assert!((rate.learning_rate - 0.01).abs() < 1e-12);
        assert_eq!(learning_rate_strategy, LearningRateStrategyArg::Fixed);
        assert!(!normalise_gradients);
    }

    #[test]
    fn train_accepts_schedule_and_normalisation_flags() {
        let Commands::Train {
            learning_rate_strategy,
            learning_rate_decay,
            normalise_gradients,
            ..
        } = parse_train(&[
            "--learning-rate-strategy",
            "warm-restart",
            "--learning-rate-decay",
            "0.5",
            "--normalise-gradients",
        ])
        else {
            panic!("expected train");
        };
        assert_eq!(learning_rate_strategy, LearningRateStrategyArg::WarmRestart);
        assert!((learning_rate_decay - 0.5).abs() < 1e-12);
        assert!(normalise_gradients);
    }

    #[test]
    fn train_config_carries_schedule_and_normalisation() {
        let rate = RateArgs {
            learning_rate: 0.2,
            maximum_bias_adjustment_scale: 1.0,
            maximum_weight_adjustment_scale: 2.0,
        };
        let cfg = train_backprop_config(&rate, LearningRateStrategyArg::Decay, 0.5, true);
        assert_eq!(cfg.learning_rate_strategy, LearningRateStrategy::Decay);
        assert!((cfg.initial_learning_rate - 0.2).abs() < 1e-12);
        assert!((cfg.learning_rate_decay - 0.5).abs() < 1e-12);
        assert!((cfg.maximum_bias_adjustment_scale - 1.0).abs() < 1e-12);
        assert!((cfg.maximum_weight_adjustment_scale - 2.0).abs() < 1e-12);
        assert!(cfg.normalise_gradients);
    }

    /// `--max-records` defaults to a seeded *random* draw (#77) — the flag has
    /// to be asked for, and the bridge relies on that default.
    #[test]
    fn record_sampling_is_random_unless_disabled() {
        let Commands::Train {
            disable_random_samples,
            corpus,
            ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        assert!(!disable_random_samples);
        assert_eq!(corpus.seed, 1);

        let Commands::Train {
            disable_random_samples,
            corpus,
            ..
        } = parse_train(&["--disable-random-samples", "--seed", "42"])
        else {
            panic!("expected train");
        };
        assert!(disable_random_samples);
        assert_eq!(corpus.seed, 42);
    }

    /// MSE acceptance stays the default, so an existing `train` invocation is
    /// unchanged by #104 — the scorer gate has to be asked for.
    #[test]
    fn acceptance_defaults_to_mse_with_a_conservative_epsilon() {
        let Commands::Train {
            acceptance,
            min_score_improvement,
            mse_pre_screen,
            ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        assert_eq!(acceptance, AcceptanceModeArg::Mse);
        assert!((min_score_improvement - DEFAULT_MIN_SCORE_IMPROVEMENT).abs() < 1e-18);
        assert!(!mse_pre_screen);
        assert_eq!(
            acceptance
                .to_config(min_score_improvement, mse_pre_screen)
                .unwrap(),
            AcceptanceMode::Mse
        );
    }

    /// A scorer knob on an MSE run is a misconfiguration, not a no-op — the
    /// run would otherwise look configured and quietly judge on MSE (#104).
    #[test]
    fn scorer_settings_on_an_mse_run_are_refused() {
        let err = AcceptanceModeArg::Mse
            .to_config(DEFAULT_MIN_SCORE_IMPROVEMENT, true)
            .unwrap_err();
        assert!(err.contains("msePreScreen"), "unexpected error: {err}");

        let err = AcceptanceModeArg::Mse.to_config(0.5, false).unwrap_err();
        assert!(
            err.contains("minScoreImprovement"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn scorer_acceptance_carries_its_epsilon_and_pre_screen() {
        let Commands::Train {
            acceptance,
            min_score_improvement,
            mse_pre_screen,
            ..
        } = parse_train(&[
            "--acceptance",
            "scorer",
            "--min-score-improvement",
            "0.005",
            "--mse-pre-screen",
        ])
        else {
            panic!("expected train");
        };
        assert_eq!(acceptance, AcceptanceModeArg::Scorer);
        assert_eq!(
            acceptance
                .to_config(min_score_improvement, mse_pre_screen)
                .unwrap(),
            AcceptanceMode::Scorer(ScorerAcceptance {
                min_improvement: 0.005,
                mse_pre_screen: true,
            })
        );
    }

    /// The ladder is off unless it is asked for, and the bare flag selects the
    /// default grid (#106).
    #[test]
    fn the_step_scale_ladder_is_opt_in_with_a_default_grid() {
        let Commands::Train {
            step_scale_ladder, ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        assert_eq!(step_scale_ladder, None);

        let Commands::Train {
            step_scale_ladder, ..
        } = parse_train(&["--step-scale-ladder"])
        else {
            panic!("expected train");
        };
        assert_eq!(
            parse_step_scale_ladder(&step_scale_ladder.expect("bare flag takes the default grid"))
                .unwrap(),
            parse_step_scale_ladder(DEFAULT_STEP_SCALE_LADDER_CSV).unwrap()
        );

        let Commands::Train {
            step_scale_ladder, ..
        } = parse_train(&["--step-scale-ladder", "0.002,0.02"])
        else {
            panic!("expected train");
        };
        assert_eq!(
            parse_step_scale_ladder(&step_scale_ladder.expect("explicit grid")).unwrap(),
            vec![0.002, 0.02]
        );
    }

    /// Every budget is off unless it is asked for — an existing `train`
    /// invocation keeps the fixed-step apply (#109).
    #[test]
    fn the_trust_region_budgets_are_off_by_default() {
        let Commands::Train {
            trust_region_l2,
            trust_region_rms,
            trust_region_relative_rms,
            trust_region_bias_l2,
            trust_region_weight_l2,
            trust_region_max_genes,
            ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        let region = train_trust_region(
            trust_region_l2,
            trust_region_rms,
            trust_region_relative_rms,
            trust_region_bias_l2,
            trust_region_weight_l2,
            trust_region_max_genes,
        );
        assert_eq!(region, TrustRegion::default());
        assert!(!region.is_active(), "the parity mode is the default");
    }

    #[test]
    fn the_trust_region_flags_build_the_library_budget() {
        let Commands::Train {
            trust_region_l2,
            trust_region_rms,
            trust_region_relative_rms,
            trust_region_bias_l2,
            trust_region_weight_l2,
            trust_region_max_genes,
            ..
        } = parse_train(&[
            "--trust-region-l2",
            "0.5",
            "--trust-region-rms",
            "0.01",
            "--trust-region-relative-rms",
            "0.02",
            "--trust-region-bias-l2",
            "0.1",
            "--trust-region-weight-l2",
            "0.4",
            "--trust-region-max-genes",
            "512",
        ])
        else {
            panic!("expected train");
        };
        let region = train_trust_region(
            trust_region_l2,
            trust_region_rms,
            trust_region_relative_rms,
            trust_region_bias_l2,
            trust_region_weight_l2,
            trust_region_max_genes,
        );
        // Every flag must land on its own budget — a swapped pair would show
        // up here as a mismatched field, not as two green tests.
        assert_eq!(
            region,
            TrustRegion {
                l2: Some(0.5),
                rms: Some(0.01),
                relative_rms: Some(0.02),
                bias_l2: Some(0.1),
                weight_l2: Some(0.4),
                max_changed_genes: Some(512),
            }
        );
        region.validate().expect("a positive budget is usable");
    }

    /// `train creature.json data <extra...>`, for the shared argument groups.
    fn parse_subcommand(subcommand: &str, extra: &[&str]) -> Commands {
        let mut argv = vec![
            "neat_ai_backpropagation",
            subcommand,
            "creature.json",
            "data",
        ];
        argv.extend_from_slice(extra);
        Cli::parse_from(argv).command
    }

    /// The corpus slice of `train`.
    fn corpus_of(command: &Commands) -> &CorpusArgs {
        match command {
            Commands::Train { corpus, .. } => corpus,
            other => panic!("subcommand carries no corpus group: {other:?}"),
        }
    }

    /// The rate group of `train`.
    fn rate_of(command: &Commands) -> &RateArgs {
        match command {
            Commands::Train { rate, .. } => rate,
            other => panic!("subcommand carries no rate group: {other:?}"),
        }
    }

    /// The gene scope of `train`.
    fn gene_scope_of(command: &Commands) -> &GeneScopeArgs {
        match command {
            Commands::Train { scope, .. } => scope,
            other => panic!("subcommand carries no gene scope: {other:?}"),
        }
    }

    /// The shared groups keep every flag name and default (issue #137).
    #[test]
    fn the_corpus_group_parses_its_flags_and_defaults() {
        let subcommand = "train";
        assert_eq!(
            corpus_of(&parse_subcommand(subcommand, &[])),
            &CorpusArgs {
                max_records: None,
                seed: 1,
            },
            "{subcommand} corpus defaults"
        );
        assert_eq!(
            corpus_of(&parse_subcommand(
                subcommand,
                &["--max-records", "7", "--seed", "42"]
            )),
            &CorpusArgs {
                max_records: Some(7),
                seed: 42,
            },
            "{subcommand} corpus flags"
        );
    }

    #[test]
    fn the_rate_group_parses_its_flags_and_defaults() {
        let subcommand = "train";
        let defaults = parse_subcommand(subcommand, &[]);
        let rate = rate_of(&defaults);
        assert!(
            (rate.learning_rate - 0.01).abs() < 1e-12,
            "{subcommand} learning-rate default"
        );
        assert!(
            (rate.maximum_bias_adjustment_scale - 1.0).abs() < 1e-12,
            "{subcommand} bias clamp default"
        );
        assert!(
            (rate.maximum_weight_adjustment_scale - 1.0).abs() < 1e-12,
            "{subcommand} weight clamp default"
        );

        let explicit = parse_subcommand(
            subcommand,
            &[
                "--learning-rate",
                "0.25",
                "--maximum-bias-adjustment-scale",
                "2",
                "--maximum-weight-adjustment-scale",
                "3",
            ],
        );
        let rate = rate_of(&explicit);
        assert!((rate.learning_rate - 0.25).abs() < 1e-12, "{subcommand}");
        assert!(
            (rate.maximum_bias_adjustment_scale - 2.0).abs() < 1e-12,
            "{subcommand}"
        );
        assert!(
            (rate.maximum_weight_adjustment_scale - 3.0).abs() < 1e-12,
            "{subcommand}"
        );
    }

    #[test]
    fn the_gene_scope_group_parses_its_flags_and_defaults() {
        let subcommand = "train";
        assert_eq!(
            gene_scope_of(&parse_subcommand(subcommand, &[])),
            &GeneScopeArgs {
                outputs_only: false,
                hidden_only: false,
            },
            "{subcommand} scope defaults"
        );
        assert_eq!(
            gene_scope_of(&parse_subcommand(subcommand, &["--outputs-only"])),
            &GeneScopeArgs {
                outputs_only: true,
                hidden_only: false,
            },
            "{subcommand} --outputs-only"
        );
        assert_eq!(
            gene_scope_of(&parse_subcommand(subcommand, &["--hidden-only"])),
            &GeneScopeArgs {
                outputs_only: false,
                hidden_only: true,
            },
            "{subcommand} --hidden-only"
        );
    }

    /// The rate group builds the fixed-strategy config `train` starts from —
    /// the mapping must carry every field.
    #[test]
    fn the_rate_group_builds_the_fixed_strategy_config() {
        let parsed = parse_subcommand(
            "train",
            &[
                "--learning-rate",
                "0.25",
                "--maximum-bias-adjustment-scale",
                "2",
                "--maximum-weight-adjustment-scale",
                "3",
            ],
        );
        let cfg = rate_of(&parsed).to_config();
        assert!((cfg.learning_rate - 0.25).abs() < 1e-12);
        assert!((cfg.initial_learning_rate - 0.25).abs() < 1e-12);
        assert!((cfg.maximum_bias_adjustment_scale - 2.0).abs() < 1e-12);
        assert!((cfg.maximum_weight_adjustment_scale - 3.0).abs() < 1e-12);
        assert_eq!(cfg.learning_rate_strategy, LearningRateStrategy::Fixed);
        assert!(!cfg.normalise_gradients);
    }

    /// `--deadline-epoch-ms` is an absolute Unix-epoch millisecond, and an
    /// unbounded run is the default (#214).
    #[test]
    fn train_deadline_flag_parses_an_absolute_epoch_millisecond() {
        let Commands::Train {
            deadline_epoch_ms, ..
        } = parse_train(&["--deadline-epoch-ms", "1700000000000"])
        else {
            panic!("expected train");
        };
        assert_eq!(deadline_epoch_ms, Some(1_700_000_000_000));
    }

    #[test]
    fn train_deadline_is_unbounded_unless_asked_for() {
        let Commands::Train {
            deadline_epoch_ms, ..
        } = parse_train(&[])
        else {
            panic!("expected train");
        };
        assert_eq!(deadline_epoch_ms, None);
    }

    /// A negative or non-numeric deadline is refused by the parser, not run
    /// unbounded (#214).
    #[test]
    fn train_deadline_rejects_negative_and_non_numeric_values() {
        for value in ["--deadline-epoch-ms=-5", "--deadline-epoch-ms=abc"] {
            let err = Cli::try_parse_from([
                "neat_ai_backpropagation",
                "train",
                "creature.json",
                "data",
                value,
            ])
            .unwrap_err();
            assert!(
                err.to_string().contains("--deadline-epoch-ms"),
                "unexpected error for {value}: {err}"
            );
        }
    }

    #[test]
    fn capabilities_subcommand_parses() {
        assert!(matches!(
            Cli::parse_from(["neat_ai_backpropagation", "capabilities"]).command,
            Commands::Capabilities
        ));
    }
}
