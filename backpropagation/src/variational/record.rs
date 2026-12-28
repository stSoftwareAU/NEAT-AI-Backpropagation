//! The machine-readable record of a variational run, and its provenance line.

use crate::acceptance::DEFAULT_MIN_SCORE_IMPROVEMENT;
use crate::deadline::TimeoutPhase;
use crate::variational::run::{Coverage, PredictiveReport, RunUsage};
use crate::variational::settings::{ResolvedSettings, VariationalMode};
use neat_core::corpus::corpus_info;
use neat_core::{TrainingDataConfig, find_bin_files};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// File the run record is written to, in the output directory.
pub const VARIATIONAL_RECORD_FILE: &str = "variational-run.json";
/// Creature tag carrying the provenance entries.
pub const VARIATIONAL_TAG: &str = "variationalBackpropagation";
/// Experiment name.
pub const EXPERIMENT_NAME: &str = "bayes-by-backprop";
/// Bumped when the experiment's behaviour changes.
pub const EXPERIMENT_VERSION: u32 = 1;

/// The budget a run was given.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunBudget {
    /// Epochs requested.
    pub epochs: u64,
    /// Record cap.
    pub max_records: Option<u64>,
    /// Records the cap selected.
    pub selected_records: Option<u64>,
    /// Wall-clock deadline.
    pub deadline_epoch_ms: Option<u64>,
}

/// One epoch of the run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariationalEpochRecord {
    /// 1-based epoch.
    pub epoch: u64,
    /// Records behind the proposal.
    pub records: u64,
    /// Whether the deadline cut the epoch short.
    pub partial: bool,
    /// Mean sampled-weight MSE.
    pub sampled_loss: Option<f64>,
    /// Total KL.
    pub kl: Option<f64>,
    /// Whether a non-finite value undid the epoch.
    pub non_finite: bool,
    /// Whether the proposal was kept.
    pub accepted: bool,
}

/// Whether the run finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunStatus {
    /// Written before the run finished.
    Incomplete,
    /// Ran to completion.
    Completed,
    /// Stopped by the deadline.
    TimedOut,
}

/// What the run produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunOutcome {
    /// Nothing was attempted.
    NoCandidate,
    /// At least one attempt was judged and none accepted.
    Rejected,
    /// The deadline cut every attempt before a verdict.
    Unjudged,
    /// Accepted, without scorer results for both parent and clone.
    AcceptedUnverified,
    /// Accepted, but the scorer did not show the clone to be better.
    AcceptedNotVerifiedBetter,
    /// The full-corpus scorer showed the exported clone beats its parent.
    VerifiedWinner,
}

/// Held-out evaluation; never used to fit or accept.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeldOutReport {
    /// Records scored.
    pub records: u64,
    /// Parent's error.
    pub parent_error: f64,
    /// Exported clone's error.
    pub clone_error: f64,
    /// Posterior predictive diagnostics.
    pub predictive: Option<PredictiveReport>,
}

/// Which corpus a run read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CorpusIdentity {
    /// `.bin` files.
    pub files: u64,
    /// Their total size.
    pub bytes: u64,
    /// neat-core's corpus identity, shared by the family's tools. It covers the
    /// widths and each file's name, size and first and last 64 bytes, so a
    /// change in the middle of a file that keeps its size is missed.
    pub fingerprint: String,
}

/// The record of one variational run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariationalRunRecord {
    /// Always `variationalRun`.
    pub kind: String,
    /// Experiment name.
    pub experiment: String,
    /// Experiment version.
    pub experiment_version: u32,
    /// Crate version.
    pub crate_version: String,
    /// Deterministic identifier of what shapes the result (see
    /// [`VariationalRunRecord::new`]): a replay has the same one.
    pub run_id: String,
    /// The run's seed.
    pub run_seed: u64,
    /// Resolved settings.
    pub settings: ResolvedSettings,
    /// `τ²`.
    pub noise_variance: Option<f64>,
    /// Fingerprint of the parent creature's text.
    pub creature_fingerprint: String,
    /// Corpus identity.
    pub corpus: Option<CorpusIdentity>,
    /// Budget.
    pub budget: RunBudget,
    /// Weight coverage.
    pub coverage: Option<Coverage>,
    /// Resource use.
    pub usage: Option<RunUsage>,
    /// Per-epoch results.
    pub epochs: Vec<VariationalEpochRecord>,
    /// Wall-clock duration.
    pub elapsed_ms: u64,
    /// Wall-clock duration up to the diagnostics.
    #[serde(default)]
    pub training_ms: u64,
    /// Peak resident set size of the whole process.
    pub process_peak_rss_kb: Option<u64>,
    /// Candidates built.
    pub attempts: u64,
    /// Candidates the deadline cut before a verdict.
    #[serde(default)]
    pub unjudged_attempts: u64,
    /// Epochs accepted.
    pub accepted_epochs: u64,
    /// Epochs completed.
    pub completed_epochs: u64,
    /// External scorer runs.
    pub scorer_runs: u64,
    /// Completion status.
    pub status: RunStatus,
    /// Where the deadline was observed.
    pub timeout_phase: Option<TimeoutPhase>,
    /// What the run produced.
    pub outcome: RunOutcome,
    /// Whether the mode was not ordinary.
    pub enabled: bool,
    /// Whether an accepted non-ordinary epoch moved a weight off the incumbent
    /// it replaced.
    pub contributed: bool,
    /// Applies only to full-corpus scorer results for both parent and exported
    /// clone, never to a sampled loss; it may be true for the ordinary control.
    pub verified_winner: bool,
    /// Parent's full-corpus score.
    pub baseline_score: Option<f64>,
    /// Exported clone's full-corpus score.
    pub best_score: Option<f64>,
    /// `best − baseline`.
    pub score_gain: Option<f64>,
    /// Posterior predictive diagnostics.
    pub predictive: Option<PredictiveReport>,
    /// Held-out evaluation.
    pub held_out: Option<HeldOutReport>,
    /// Which diagnostics the deadline or the memory limit skipped, and why.
    pub diagnostics_skipped: Option<String>,
    /// Run options the effective mode does not use; empty for ordinary.
    #[serde(default)]
    pub unused_run_options: Vec<String>,
}

/// What is known when a run starts.
#[derive(Debug, Clone)]
pub struct RunStart<'a> {
    /// The run's seed.
    pub run_seed: u64,
    /// Resolved settings.
    pub settings: ResolvedSettings,
    /// The parent creature's text.
    pub creature_text: &'a str,
    /// Corpus identity.
    pub corpus: Option<CorpusIdentity>,
    /// Budget.
    pub budget: RunBudget,
    /// Every other input that shapes the result.
    pub run_options: String,
}

/// What is known when a run ends.
#[derive(Debug, Clone, Copy)]
pub struct FinishArgs {
    /// Completion status.
    pub status: RunStatus,
    /// Where the deadline was observed.
    pub timeout_phase: Option<TimeoutPhase>,
    /// Candidates built.
    pub attempts: u64,
    /// Candidates the deadline cut before a verdict.
    pub unjudged_attempts: u64,
    /// Epochs accepted.
    pub accepted_epochs: u64,
    /// Whether an accepted non-ordinary epoch moved a weight.
    pub weights_moved: bool,
    /// Epochs completed.
    pub completed_epochs: u64,
    /// External scorer runs.
    pub scorer_runs: u64,
    /// Parent's full-corpus scorer result.
    pub baseline_score: Option<f64>,
    /// Exported clone's full-corpus scorer result.
    pub best_score: Option<f64>,
}

/// FNV-1a, 64 bit.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &b| {
        (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// FNV-1a 64 of `bytes` as 16 hex digits.
pub fn fingerprint(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a(bytes))
}

/// Identify a corpus with neat-core's [`corpus_info`]. `None` when the
/// directory holds no `.bin` file.
///
/// # Errors
/// A directory or file that cannot be read, or a file that ends mid-record,
/// named with the cause.
pub fn corpus_identity(
    dir: &Path,
    config: &TrainingDataConfig,
) -> Result<Option<CorpusIdentity>, String> {
    let at = |e: &dyn std::fmt::Display| format!("'{}': {e}", dir.display());
    // Core lists a missing directory as empty, so open it first.
    fs::read_dir(dir).map_err(|e| at(&e))?;
    if find_bin_files(dir).map_err(|e| at(&e))?.is_empty() {
        return Ok(None);
    }
    let info = corpus_info(dir, config)?;
    Ok(Some(CorpusIdentity {
        files: info.file_count as u64,
        bytes: info.record_count * config.bytes_per_record() as u64,
        fingerprint: info.identity,
    }))
}

/// Peak resident set size in kB (`VmHWM`), where `/proc` provides it.
pub fn process_peak_rss_kb() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    line.split_whitespace().next()?.parse().ok()
}

impl VariationalRunRecord {
    /// A record for a run that has just started.
    ///
    /// `run_id` hashes the experiment and crate versions, the run seed, the
    /// effective setting values (mode, the six values and the experiment seed,
    /// never where they came from), [`RunStart::run_options`], the creature
    /// text, the corpus fingerprint, the epoch count and the record budget. The
    /// deadline, output directory, scorer path, trace store and held-out
    /// directory are left out.
    pub fn new(start: RunStart<'_>) -> Self {
        let RunStart {
            run_seed,
            settings,
            creature_text,
            corpus,
            budget,
            run_options,
        } = start;
        let crate_version = env!("CARGO_PKG_VERSION").to_string();
        // Values only, so a replay passing them explicitly keeps the id.
        let ResolvedSettings {
            mode,
            trainable_fraction,
            prior_scale,
            posterior_scale,
            kl_strength,
            samples,
            max_weights,
            seed,
            seed_source: _,
        } = &settings;
        let values = serde_json::json!([
            mode.value,
            trainable_fraction.value,
            prior_scale.value,
            posterior_scale.value,
            kl_strength.value,
            samples.value,
            max_weights.value,
            seed,
        ]);
        // The deadline is a wall-clock instant, so it would change on replay.
        let identity = serde_json::json!([
            EXPERIMENT_VERSION,
            crate_version,
            run_seed,
            values,
            run_options,
            creature_text,
            corpus.as_ref().map(|c| &c.fingerprint),
            [
                Some(budget.epochs),
                budget.max_records,
                budget.selected_records
            ],
        ]);
        Self {
            kind: "variationalRun".into(),
            experiment: EXPERIMENT_NAME.into(),
            experiment_version: EXPERIMENT_VERSION,
            run_id: format!("vb1-{}", fingerprint(identity.to_string().as_bytes())),
            crate_version,
            run_seed,
            enabled: settings.mode.value != VariationalMode::Ordinary,
            settings,
            noise_variance: None,
            creature_fingerprint: fingerprint(creature_text.as_bytes()),
            corpus,
            budget,
            coverage: None,
            usage: None,
            epochs: Vec::new(),
            elapsed_ms: 0,
            training_ms: 0,
            process_peak_rss_kb: None,
            attempts: 0,
            unjudged_attempts: 0,
            accepted_epochs: 0,
            completed_epochs: 0,
            scorer_runs: 0,
            status: RunStatus::Incomplete,
            timeout_phase: None,
            outcome: RunOutcome::NoCandidate,
            contributed: false,
            verified_winner: false,
            baseline_score: None,
            best_score: None,
            score_gain: None,
            predictive: None,
            held_out: None,
            diagnostics_skipped: None,
            unused_run_options: Vec::new(),
        }
    }

    /// Fill in the totals and derive the outcome. The caller sets `elapsed_ms`
    /// and `process_peak_rss_kb` once its diagnostics are done.
    pub fn finish(&mut self, args: FinishArgs) {
        self.status = args.status;
        self.timeout_phase = args.timeout_phase;
        self.attempts = args.attempts;
        self.unjudged_attempts = args.unjudged_attempts;
        self.accepted_epochs = args.accepted_epochs;
        self.completed_epochs = args.completed_epochs;
        self.scorer_runs = args.scorer_runs;
        self.baseline_score = args.baseline_score;
        self.best_score = args.best_score;
        self.score_gain = args
            .baseline_score
            .zip(args.best_score)
            .map(|(before, after)| after - before);
        self.outcome = match self.score_gain {
            _ if args.attempts == 0 => RunOutcome::NoCandidate,
            _ if args.accepted_epochs == 0 && args.unjudged_attempts == args.attempts => {
                RunOutcome::Unjudged
            }
            _ if args.accepted_epochs == 0 => RunOutcome::Rejected,
            None => RunOutcome::AcceptedUnverified,
            Some(gain) if gain.is_finite() && gain >= DEFAULT_MIN_SCORE_IMPROVEMENT => {
                RunOutcome::VerifiedWinner
            }
            Some(_) => RunOutcome::AcceptedNotVerifiedBetter,
        };
        self.contributed = self.enabled && args.weights_moved;
        self.verified_winner = self.outcome == RunOutcome::VerifiedWinner;
    }

    /// Write the record into `output_dir`.
    ///
    /// # Errors
    /// Serialisation or I/O failure.
    pub fn write(&self, output_dir: &Path) -> Result<(), String> {
        let path = output_dir.join(VARIATIONAL_RECORD_FILE);
        let mut text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        text.push('\n');
        fs::create_dir_all(output_dir)
            .and_then(|()| fs::write(&path, text))
            .map_err(|e| format!("variational record '{}': {e}", path.display()))
    }

    /// Compact one-line provenance for the creature tag. Only settings the
    /// effective mode applied are named.
    pub fn provenance_entry(&self) -> String {
        let s = &self.settings;
        let weights = self.coverage.as_ref().map_or_else(
            || "-".to_string(),
            |c| format!("{}/{}", c.trainable_weights, c.eligible_weights),
        );
        let applied = |name: &str, applied: bool, value: String| {
            if applied {
                format!(" {name}={value}")
            } else {
                String::new()
            }
        };
        format!(
            "{} mode={}{} weights={weights}{}{}{}{} accepted={}/{} verified={}",
            self.run_id,
            s.mode.value,
            applied(
                "fraction",
                s.trainable_fraction.applied,
                s.trainable_fraction.value.to_string()
            ),
            applied(
                "prior",
                s.prior_scale.applied,
                s.prior_scale.value.to_string()
            ),
            applied(
                "posterior",
                s.posterior_scale.applied,
                s.posterior_scale.value.to_string()
            ),
            applied("kl", s.kl_strength.applied, s.kl_strength.value.to_string()),
            applied("samples", s.samples.applied, s.samples.value.to_string()),
            self.accepted_epochs,
            self.attempts,
            if self.verified_winner { "yes" } else { "no" },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variational::settings::{VariationalOptions, resolve_settings};

    fn record(mode: VariationalMode, seed: u64) -> VariationalRunRecord {
        let options = VariationalOptions {
            mode: Some(mode),
            ..Default::default()
        };
        VariationalRunRecord::new(RunStart {
            run_seed: seed,
            settings: resolve_settings(&options, seed).unwrap(),
            creature_text: "{}",
            corpus: None,
            budget: RunBudget {
                epochs: 4,
                ..Default::default()
            },
            run_options: String::new(),
        })
    }

    #[test]
    fn the_run_id_is_stable_and_follows_the_seed() {
        let a = record(VariationalMode::Variational, 1);
        assert_eq!(a.run_id, record(VariationalMode::Variational, 1).run_id);
        assert_ne!(a.run_id, record(VariationalMode::Variational, 2).run_id);
        assert!(a.run_id.starts_with("vb1-") && a.run_id.len() == 20);
        assert_eq!(a.status, RunStatus::Incomplete);
        // Published FNV-1a 64 test vector.
        assert_eq!(fingerprint(b"a"), "af63dc4c8601ec8c");
    }

    #[test]
    fn outcomes_follow_attempts_accepts_and_scores() {
        let finish = |mode, attempts, accepted_epochs, baseline_score, best_score| {
            let mut r = record(mode, 1);
            r.finish(FinishArgs {
                status: RunStatus::Completed,
                timeout_phase: None,
                attempts,
                unjudged_attempts: 0,
                accepted_epochs,
                weights_moved: accepted_epochs > 0,
                completed_epochs: attempts,
                scorer_runs: 0,
                baseline_score,
                best_score,
            });
            (r.outcome, r.contributed, r.verified_winner)
        };
        use RunOutcome::*;
        let v = VariationalMode::Variational;
        assert_eq!(finish(v, 0, 0, None, None), (NoCandidate, false, false));
        let mut cut = record(v, 1);
        for (unjudged_attempts, wanted) in [(2, Unjudged), (1, Rejected)] {
            cut.finish(FinishArgs {
                status: RunStatus::TimedOut,
                timeout_phase: None,
                attempts: 2,
                unjudged_attempts,
                accepted_epochs: 0,
                weights_moved: false,
                completed_epochs: 0,
                scorer_runs: 0,
                baseline_score: None,
                best_score: None,
            });
            assert_eq!(cut.outcome, wanted);
        }
        assert_eq!(
            finish(v, 2, 0, Some(1.0), Some(2.0)),
            (Rejected, false, false)
        );
        assert_eq!(
            finish(v, 2, 1, Some(1.0), None),
            (AcceptedUnverified, true, false)
        );
        assert_eq!(
            finish(v, 2, 1, Some(1.0), Some(1.0)),
            (AcceptedNotVerifiedBetter, true, false)
        );
        assert_eq!(
            finish(v, 2, 1, Some(1.0), Some(f64::INFINITY)),
            (AcceptedNotVerifiedBetter, true, false)
        );
        assert_eq!(
            finish(v, 2, 1, Some(1.0), Some(1.5)),
            (VerifiedWinner, true, true)
        );
        assert_eq!(
            finish(VariationalMode::Ordinary, 2, 1, Some(1.0), Some(1.5)),
            (VerifiedWinner, false, true)
        );
    }

    #[test]
    fn the_record_round_trips_and_names_no_improvement() {
        let dir = tempfile::tempdir().unwrap();
        let r = record(VariationalMode::Variational, 1);
        r.write(dir.path()).unwrap();
        let text = fs::read_to_string(dir.path().join(VARIATIONAL_RECORD_FILE)).unwrap();
        assert_eq!(
            serde_json::from_str::<VariationalRunRecord>(&text).unwrap(),
            r
        );
        let entry = r.provenance_entry();
        assert!(entry.contains("mode=variational") && entry.ends_with("verified=no"));
    }

    #[test]
    fn corpus_identity_is_cores_and_follows_the_first_bytes() {
        let dir = tempfile::tempdir().unwrap();
        // One input and one output: eight bytes a record.
        let config = TrainingDataConfig::new(1, 1);
        assert_eq!(corpus_identity(dir.path(), &config), Ok(None));
        let err = corpus_identity(&dir.path().join("nowhere"), &config).unwrap_err();
        assert!(
            err.contains("nowhere") && err.contains("No such file or directory"),
            "{err}"
        );
        let write = |bytes: &[u8]| fs::write(dir.path().join("0.bin"), bytes).unwrap();
        let identity = || corpus_identity(dir.path(), &config).unwrap().unwrap();
        write(&[0; 16]);
        let first = identity();
        assert_eq!((first.files, first.bytes), (1, 16));
        let core = corpus_info(dir.path(), &config).unwrap();
        assert_eq!(first.fingerprint, core.identity);
        write(&[0; 24]);
        assert_ne!(identity().fingerprint, first.fingerprint);
        // The first bytes change and the size does not.
        let mut changed = [0; 16];
        changed[0] = 1;
        write(&changed);
        assert_ne!(identity().fingerprint, first.fingerprint);
        // A file that ends mid-record.
        write(&[0; 12]);
        let err = corpus_identity(dir.path(), &config).unwrap_err();
        assert!(err.contains("0.bin"), "{err}");
    }
}
