//! Run controls: what the caller asked for, and what a run resolved it to.
//!
//! Anything the caller leaves unset is drawn from a small documented grid with
//! a seeded stream. Every setting is always drawn, in a fixed order, so
//! overriding one never shifts another.

use crate::variational::posterior::MIN_SCALE;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// Salt for the settings draws.
pub(crate) const SETTINGS_SALT: u64 = 0x9E6C_63D0_876A_46B5;
/// Salt for the trainable-subset shuffle.
pub(crate) const SUBSET_SALT: u64 = 0xC2B2_AE3D_27D4_EB4F;
/// Salt for the weight-noise stream.
pub(crate) const NOISE_SALT: u64 = 0x5851_F42D_4C95_7F2D;

/// A drawn seed is masked to 53 bits so that it survives a JSON number.
const SEED_MASK: u64 = (1 << 53) - 1;

/// How a run proposes its candidates.
///
/// [`Display`](fmt::Display) writes the serde (JSON) name; the CLI spells a
/// two-word mode in kebab case (`point-estimate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "camelCase")]
pub enum VariationalMode {
    /// The existing deterministic trainer (the control).
    Ordinary,
    /// Bayes by Backprop. Against `PointEstimate` it isolates the weight
    /// distribution: sampled weights and a learnt scale.
    Variational,
    /// Matched noise control: random weight jitter, no gradient. Isolates what
    /// random moves alone get past the gate. Explicit only.
    Jitter,
    /// Optimiser control: the same subset, minibatches, Adam mean step and KL
    /// mean term (MAP) as `Variational`, but no weight noise and no scale
    /// update. Isolates the optimiser from the weight distribution. The
    /// posterior scale only sets the optimiser's step. Explicit only.
    PointEstimate,
}

impl fmt::Display for VariationalMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ordinary => "ordinary",
            Self::Variational => "variational",
            Self::Jitter => "jitter",
            Self::PointEstimate => "pointEstimate",
        })
    }
}

/// Modes drawn when none is given: one run in four trials the experiment and
/// three keep the current behaviour (a conservative budget).
pub const MODE_GRID: [VariationalMode; 4] = [
    VariationalMode::Ordinary,
    VariationalMode::Ordinary,
    VariationalMode::Ordinary,
    VariationalMode::Variational,
];
/// Drawn trainable fractions.
pub const TRAINABLE_FRACTION_GRID: [f64; 3] = [0.1, 0.25, 1.0];
/// Drawn prior scales.
pub const PRIOR_SCALE_GRID: [f64; 3] = [0.05, 0.2, 1.0];
/// Drawn initial posterior scales.
pub const POSTERIOR_SCALE_GRID: [f64; 3] = [0.001, 0.005, 0.02];
/// Drawn KL strengths.
pub const KL_STRENGTH_GRID: [f64; 3] = [0.01, 0.1, 1.0];
/// Drawn Monte Carlo sample counts.
pub const SAMPLES_GRID: [u32; 3] = [1, 2, 4];
/// Most trainable weights a run may have.
pub const MAX_WEIGHTS_CEILING: usize = 1_000_000;
/// Drawn caps on trainable weights.
pub const MAX_WEIGHTS_GRID: [usize; 2] = [1024, 4096];

/// The caller's variational controls; anything unset is drawn.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct VariationalOptions {
    /// Proposal mode: ordinary, variational (Bayes by Backprop), jitter
    /// (matched noise control) or point-estimate (same optimiser, no noise;
    /// the posterior scale only sets its step). Unset: drawn (ordinary or
    /// variational only).
    #[arg(long = "variational-mode", value_enum)]
    pub mode: Option<VariationalMode>,
    /// Fraction of eligible weights to train, in (0, 1].
    #[arg(long = "variational-trainable-fraction")]
    pub trainable_fraction: Option<f64>,
    /// Prior standard deviation about the parent weight, in [1e-12, 1000].
    #[arg(long = "variational-prior-scale")]
    pub prior_scale: Option<f64>,
    /// Initial posterior standard deviation, in [1e-12, 1000].
    #[arg(long = "variational-posterior-scale")]
    pub posterior_scale: Option<f64>,
    /// KL strength, in [0, 1000000]; 0 removes the KL term.
    #[arg(long = "variational-kl-strength")]
    pub kl_strength: Option<f64>,
    /// Monte Carlo weight samples per minibatch, 1 to 64.
    #[arg(long = "variational-samples")]
    pub samples: Option<u32>,
    /// Cap on trainable weights, 1 to 1000000. An explicit trainable fraction
    /// raises a drawn cap.
    #[arg(long = "variational-max-weights")]
    pub max_weights: Option<usize>,
    /// Experiment seed; overrides the run seed.
    #[arg(id = "variational_seed", long = "variational-seed")]
    pub seed: Option<u64>,
    /// Held-out data directory: evaluated only, never fitted or used to accept.
    #[arg(long = "variational-held-out", value_name = "DIR")]
    pub held_out: Option<PathBuf>,
    /// Set by the caller when no run seed was given at all.
    #[serde(skip)]
    #[arg(skip)]
    pub run_seed_missing: bool,
}

impl VariationalOptions {
    /// Options that ask for the ordinary trainer.
    pub fn ordinary() -> Self {
        Self {
            mode: Some(VariationalMode::Ordinary),
            ..Self::default()
        }
    }
}

/// Where a resolved value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SettingSource {
    /// Given by the caller.
    Explicit,
    /// Drawn from the documented grid.
    Drawn,
    /// Forced to what the run can or must honour.
    Constrained,
}

/// One resolved setting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Setting<T> {
    /// The resolved value.
    pub value: T,
    /// Where it came from.
    pub source: SettingSource,
    /// Whether the effective mode uses it.
    pub applied: bool,
    /// Why it is constrained or unused.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
}

/// Where the experiment seed came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SeedSource {
    /// `--variational-seed`.
    Explicit,
    /// The run's own seed.
    RunSeed,
    /// Fresh entropy, because the caller gave no seed.
    Drawn,
}

/// Every setting a run resolved to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedSettings {
    /// Proposal mode.
    pub mode: Setting<VariationalMode>,
    /// Fraction of eligible weights trained.
    pub trainable_fraction: Setting<f64>,
    /// Prior standard deviation.
    pub prior_scale: Setting<f64>,
    /// Initial posterior standard deviation.
    pub posterior_scale: Setting<f64>,
    /// KL strength.
    pub kl_strength: Setting<f64>,
    /// Monte Carlo samples.
    pub samples: Setting<u32>,
    /// Cap on trainable weights.
    pub max_weights: Setting<usize>,
    /// Experiment seed.
    pub seed: u64,
    /// Where the seed came from.
    pub seed_source: SeedSource,
}

impl ResolvedSettings {
    /// Force a drawn mode back to ordinary.
    ///
    /// # Errors
    /// When the caller asked for the mode explicitly.
    pub fn constrain_to_ordinary(&mut self, reason: &str) -> Result<(), String> {
        let previous = self.mode.value;
        if previous == VariationalMode::Ordinary {
            return Ok(());
        }
        if self.mode.source == SettingSource::Explicit {
            return Err(format!("variational mode {previous} cannot run: {reason}"));
        }
        self.mode.value = VariationalMode::Ordinary;
        self.mode.source = SettingSource::Constrained;
        self.mode.note = Some(format!("drew {previous}; {reason}"));
        self.refresh_applied();
        Ok(())
    }

    /// Mark which settings the effective mode uses.
    fn refresh_applied(&mut self) {
        let mode = self.mode.value;
        let subset = mode != VariationalMode::Ordinary;
        let fitted = matches!(
            mode,
            VariationalMode::Variational | VariationalMode::PointEstimate
        );
        mark(&mut self.trainable_fraction, subset, mode);
        mark(&mut self.prior_scale, fitted, mode);
        mark(&mut self.posterior_scale, subset, mode);
        mark(&mut self.kl_strength, fitted, mode);
        mark(
            &mut self.samples,
            mode == VariationalMode::Variational,
            mode,
        );
        mark(&mut self.max_weights, subset, mode);
    }
}

fn mark<T>(setting: &mut Setting<T>, applied: bool, mode: VariationalMode) {
    setting.applied = applied;
    setting.note = (!applied).then(|| format!("not applicable to {mode} mode"));
}

/// Take the given value, else a draw from `grid`. The draw always happens.
fn pick<T: Copy>(given: Option<T>, grid: &[T], rng: &mut StdRng) -> Setting<T> {
    let drawn = grid[rng.random_range(0..grid.len())];
    Setting {
        value: given.unwrap_or(drawn),
        source: if given.is_some() {
            SettingSource::Explicit
        } else {
            SettingSource::Drawn
        },
        applied: true,
        note: None,
    }
}

fn check<T: PartialOrd + fmt::Display + Copy>(
    name: &str,
    value: Option<T>,
    valid: impl Fn(T) -> bool,
    range: &str,
) -> Result<(), String> {
    match value {
        Some(v) if !valid(v) => Err(format!("{name} {v} is out of range {range}")),
        _ => Ok(()),
    }
}

/// Validate `options` and resolve every setting.
///
/// Given values are validated even when the effective mode ignores them.
///
/// # Errors
/// A value outside its range (NaN and infinities included).
pub fn resolve_settings(
    options: &VariationalOptions,
    run_seed: u64,
) -> Result<ResolvedSettings, String> {
    // NaN fails every comparison, so these also refuse it.
    check(
        "trainableFraction",
        options.trainable_fraction,
        |v| v > 0.0 && v <= 1.0,
        "(0, 1]",
    )?;
    check(
        "priorScale",
        options.prior_scale,
        |v| (MIN_SCALE..=1000.0).contains(&v),
        "[1e-12, 1000]",
    )?;
    check(
        "posteriorScale",
        options.posterior_scale,
        |v| (MIN_SCALE..=1000.0).contains(&v),
        "[1e-12, 1000]",
    )?;
    check(
        "klStrength",
        options.kl_strength,
        |v| (0.0..=1e6).contains(&v),
        "[0, 1000000]",
    )?;
    check(
        "samples",
        options.samples,
        |v| (1..=64).contains(&v),
        "1..=64",
    )?;
    check(
        "maxWeights",
        options.max_weights,
        |v| (1..=MAX_WEIGHTS_CEILING).contains(&v),
        "1..=1000000",
    )?;

    let (seed, seed_source) = match options.seed {
        Some(seed) => (seed, SeedSource::Explicit),
        None if options.run_seed_missing => (rand::random::<u64>() & SEED_MASK, SeedSource::Drawn),
        None => (run_seed, SeedSource::RunSeed),
    };
    let mut rng = StdRng::seed_from_u64(seed ^ SETTINGS_SALT);
    // Field order is the draw order.
    let mut resolved = ResolvedSettings {
        mode: pick(options.mode, &MODE_GRID, &mut rng),
        trainable_fraction: pick(
            options.trainable_fraction,
            &TRAINABLE_FRACTION_GRID,
            &mut rng,
        ),
        prior_scale: pick(options.prior_scale, &PRIOR_SCALE_GRID, &mut rng),
        posterior_scale: pick(options.posterior_scale, &POSTERIOR_SCALE_GRID, &mut rng),
        kl_strength: pick(options.kl_strength, &KL_STRENGTH_GRID, &mut rng),
        samples: pick(options.samples, &SAMPLES_GRID, &mut rng),
        max_weights: pick(options.max_weights, &MAX_WEIGHTS_GRID, &mut rng),
        seed,
        seed_source,
    };
    resolved.refresh_applied();
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(options: &VariationalOptions, seed: u64) -> ResolvedSettings {
        resolve_settings(options, seed).unwrap()
    }

    #[test]
    fn draws_repeat_for_a_seed() {
        let options = VariationalOptions::default();
        assert_eq!(resolve(&options, 7), resolve(&options, 7));
        assert_eq!(resolve(&options, 7).seed_source, SeedSource::RunSeed);
    }

    #[test]
    fn overriding_one_setting_does_not_shift_the_others() {
        for seed in 0..50 {
            let drawn = resolve(&VariationalOptions::default(), seed);
            let part = resolve(
                &VariationalOptions {
                    prior_scale: Some(3.0),
                    ..Default::default()
                },
                seed,
            );
            assert_eq!(part.prior_scale.source, SettingSource::Explicit);
            assert_eq!(part.mode.value, drawn.mode.value);
            assert_eq!(
                part.trainable_fraction.value,
                drawn.trainable_fraction.value
            );
            assert_eq!(part.posterior_scale.value, drawn.posterior_scale.value);
            assert_eq!(part.kl_strength.value, drawn.kl_strength.value);
            assert_eq!(part.samples.value, drawn.samples.value);
            assert_eq!(part.max_weights.value, drawn.max_weights.value);
        }
    }

    #[test]
    fn draws_stay_within_and_cover_the_grids() {
        let runs: Vec<_> = (0..400)
            .map(|seed| resolve(&VariationalOptions::default(), seed))
            .collect();
        macro_rules! covers {
            ($field:ident, $grid:expr) => {
                assert!(runs.iter().all(|r| $grid.contains(&r.$field.value)));
                assert!(
                    $grid
                        .iter()
                        .all(|g| runs.iter().any(|r| r.$field.value == *g))
                );
            };
        }
        covers!(mode, MODE_GRID);
        covers!(trainable_fraction, TRAINABLE_FRACTION_GRID);
        covers!(prior_scale, PRIOR_SCALE_GRID);
        covers!(posterior_scale, POSTERIOR_SCALE_GRID);
        covers!(kl_strength, KL_STRENGTH_GRID);
        covers!(samples, SAMPLES_GRID);
        covers!(max_weights, MAX_WEIGHTS_GRID);
        assert!(runs.iter().all(|r| !matches!(
            r.mode.value,
            VariationalMode::Jitter | VariationalMode::PointEstimate
        )));
    }

    #[test]
    fn zero_kl_and_full_fraction_are_honoured() {
        let r = resolve(
            &VariationalOptions {
                mode: Some(VariationalMode::Variational),
                kl_strength: Some(0.0),
                trainable_fraction: Some(1.0),
                ..Default::default()
            },
            1,
        );
        assert_eq!(r.kl_strength.value, 0.0);
        assert_eq!(r.kl_strength.source, SettingSource::Explicit);
        assert!(r.kl_strength.applied);
        assert_eq!(r.trainable_fraction.value, 1.0);
        assert_eq!(r.trainable_fraction.source, SettingSource::Explicit);
    }

    #[test]
    fn applied_flags_follow_the_mode() {
        let with = |mode| {
            resolve(
                &VariationalOptions {
                    mode: Some(mode),
                    ..Default::default()
                },
                1,
            )
        };
        let ordinary = with(VariationalMode::Ordinary);
        assert!(!ordinary.max_weights.applied && !ordinary.samples.applied);
        assert_eq!(
            ordinary.samples.note.as_deref(),
            Some("not applicable to ordinary mode")
        );
        let jitter = with(VariationalMode::Jitter);
        assert!(jitter.trainable_fraction.applied && jitter.posterior_scale.applied);
        assert!(jitter.max_weights.applied);
        assert!(!jitter.prior_scale.applied && !jitter.kl_strength.applied);
        assert!(!jitter.samples.applied);
        let point = with(VariationalMode::PointEstimate);
        assert!(point.trainable_fraction.applied && point.posterior_scale.applied);
        assert!(point.prior_scale.applied && point.kl_strength.applied);
        assert!(point.max_weights.applied);
        assert!(!point.samples.applied);
        assert_eq!(
            point.samples.note.as_deref(),
            Some("not applicable to pointEstimate mode")
        );
    }

    #[test]
    fn invalid_values_are_refused_by_name_and_neighbours_accepted() {
        type Set = fn(&mut VariationalOptions, f64);
        let floats: [(&str, Set, &[f64], f64); 4] = [
            (
                "trainableFraction",
                |o, v| o.trainable_fraction = Some(v),
                &[0.0, 1.0001, f64::NAN],
                1.0,
            ),
            (
                "priorScale",
                |o, v| o.prior_scale = Some(v),
                &[0.0, 9e-13, 1e-200, 1000.5, f64::NAN],
                1000.0,
            ),
            (
                "posteriorScale",
                |o, v| o.posterior_scale = Some(v),
                &[-1.0, 0.0, 9e-13, f64::INFINITY, f64::NAN],
                1e-12,
            ),
            (
                "klStrength",
                |o, v| o.kl_strength = Some(v),
                &[-1e-9, 2e6, f64::NAN],
                1e6,
            ),
        ];
        for (name, set, bad, good) in floats {
            let range = match name {
                "trainableFraction" => "(0, 1]",
                "klStrength" => "[0, 1000000]",
                "posteriorScale" => "[1e-12, 1000]",
                _ => "[1e-12, 1000]",
            };
            let mut options = VariationalOptions::ordinary();
            for &v in bad {
                set(&mut options, v);
                let err = resolve_settings(&options, 1).unwrap_err();
                assert_eq!(err, format!("{name} {v} is out of range {range}"));
            }
            set(&mut options, good);
            assert!(resolve_settings(&options, 1).is_ok());
        }
        for (samples, max_weights, message) in [
            (Some(0), None, "samples 0 is out of range 1..=64"),
            (Some(65), None, "samples 65 is out of range 1..=64"),
            (None, Some(0), "maxWeights 0 is out of range 1..=1000000"),
            (
                None,
                Some(1_000_001),
                "maxWeights 1000001 is out of range 1..=1000000",
            ),
        ] {
            let options = VariationalOptions {
                samples,
                max_weights,
                ..Default::default()
            };
            assert_eq!(resolve_settings(&options, 1).unwrap_err(), message);
        }
        let options = VariationalOptions {
            samples: Some(64),
            max_weights: Some(1_000_000),
            ..Default::default()
        };
        assert!(resolve_settings(&options, 1).is_ok());
    }

    #[test]
    fn constrain_moves_a_drawn_mode_and_refuses_an_explicit_one() {
        let seed = (0..200)
            .find(|&s| {
                resolve(&VariationalOptions::default(), s).mode.value
                    == VariationalMode::Variational
            })
            .unwrap();
        let mut drawn = resolve(&VariationalOptions::default(), seed);
        drawn.constrain_to_ordinary("no scorer").unwrap();
        assert_eq!(drawn.mode.value, VariationalMode::Ordinary);
        assert_eq!(drawn.mode.source, SettingSource::Constrained);
        assert_eq!(
            drawn.mode.note.as_deref(),
            Some("drew variational; no scorer")
        );
        assert!(!drawn.samples.applied);

        let mut explicit = resolve(
            &VariationalOptions {
                mode: Some(VariationalMode::Jitter),
                ..Default::default()
            },
            1,
        );
        let err = explicit.constrain_to_ordinary("no scorer").unwrap_err();
        assert_eq!(err, "variational mode jitter cannot run: no scorer");

        let mut ordinary = resolve(&VariationalOptions::ordinary(), 1);
        assert!(ordinary.constrain_to_ordinary("x").is_ok());
        assert_eq!(ordinary.mode.source, SettingSource::Explicit);
    }

    #[test]
    fn a_missing_run_seed_is_drawn_and_an_explicit_seed_wins() {
        let mut options = VariationalOptions {
            run_seed_missing: true,
            ..Default::default()
        };
        let r = resolve(&options, 5);
        assert_eq!(r.seed_source, SeedSource::Drawn);
        assert!(r.seed < (1 << 53));
        assert_ne!(r.seed, resolve(&options, 5).seed);
        options.seed = Some(99);
        let r = resolve(&options, 5);
        assert_eq!((r.seed, r.seed_source), (99, SeedSource::Explicit));
    }
}
