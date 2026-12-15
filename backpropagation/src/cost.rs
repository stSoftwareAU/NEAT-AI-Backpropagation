//! The cost a `train` run measures its error with (NEAT-AI #4241).
//!
//! Backprop's gradient is the same for every cost: blame starts from
//! `target − activation`, as in NEAT-AI's TypeScript trainer. The cost decides
//! how an epoch's candidate is *judged*: the baseline, every candidate and the
//! reported best are measured with it, and plain (non-scorer) acceptance keeps
//! a candidate only when this measure falls. That is what NEAT-AI's `costName`
//! and `customCost` did in the TypeScript loop.
//!
//! A caller may also weight each output ([`TrainMeasure`]): one weight per
//! output, each output's squared error multiplied by its weight before the
//! mean over outputs. Weights apply to MSE and RMSE, and to the gradient too
//! (see [`crate::propagate_layout::weighted_expected`]), so a multi-output
//! creature is judged and trained with the same weighted measure.
//!
//! The loss maths lives in `neat-core`; this module only names the costs the
//! trainer accepts and routes each to core.

use clap::ValueEnum;
use neat_core::{
    CompiledNetwork, cost_fx_sum_batch_packed, mae_sum_batch_packed, mse_record,
    mse_sum_batch_packed, validate_output_weights, weighted_mse_record,
    weighted_mse_sum_batch_packed,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A cost the trainer can measure with.
///
/// The names match NEAT-AI's cost names exactly (`MSE`, `MAE`, `RMSE`) and
/// GRQ's custom FX cost (`CostFX`), so a caller passes its `costName` through
/// unchanged. Any other name is refused when the request is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
pub enum TrainCost {
    /// Mean squared error: the historical, and default, measure.
    #[default]
    #[serde(rename = "MSE")]
    #[value(name = "MSE")]
    Mse,
    /// Mean absolute error.
    #[serde(rename = "MAE")]
    #[value(name = "MAE")]
    Mae,
    /// Root mean squared error: the square root of the mean squared error,
    /// as `rust_scorer --cost RMSE` reports it. It ranks candidates exactly as
    /// [`TrainCost::Mse`] does; only the reported figures differ.
    #[serde(rename = "RMSE")]
    #[value(name = "RMSE")]
    Rmse,
    /// GRQ's FX forecasting cost ([`neat_core::cost_fx_record`]). The creature
    /// must have five outputs, one per forecast horizon.
    #[serde(rename = "CostFX")]
    #[value(name = "CostFX")]
    CostFx,
}

impl TrainCost {
    /// The cost's name as callers spell it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mse => "MSE",
            Self::Mae => "MAE",
            Self::Rmse => "RMSE",
            Self::CostFx => "CostFX",
        }
    }

    /// Activate every packed `[inputs…, targets…]` record and return the sum of
    /// the per-record losses this cost averages.
    ///
    /// # Errors
    /// CostFX on a creature without five outputs.
    pub(crate) fn sum_batch_packed(
        self,
        network: &mut CompiledNetwork,
        packed: &[f32],
        inputs: usize,
        outputs: usize,
        forward_only: bool,
    ) -> Result<f64, String> {
        Ok(match self {
            Self::Mse | Self::Rmse => {
                mse_sum_batch_packed(network, packed, inputs, outputs, forward_only)
            }
            Self::Mae => mae_sum_batch_packed(network, packed, inputs, outputs, forward_only),
            Self::CostFx => {
                cost_fx_sum_batch_packed(network, packed, inputs, outputs, forward_only)
                    .map_err(|e| e.to_string())?
            }
        })
    }

    /// The reported error for a loss sum over `records` records (non-zero).
    pub(crate) fn finalise(self, loss_sum: f64, records: u64) -> f64 {
        let mean = loss_sum / records as f64;
        match self {
            Self::Rmse => mean.sqrt(),
            _ => mean,
        }
    }
}

impl fmt::Display for TrainCost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The costs output weights can weight.
pub const OUTPUT_WEIGHTS_COSTS: [TrainCost; 2] = [TrainCost::Mse, TrainCost::Rmse];

/// What a `train` run measures its error with: the cost, and optionally one
/// weight per output.
///
/// This is the one value every judging site takes (baseline, every candidate,
/// a partial epoch's verification and the best), so the weighted measure
/// cannot be applied in one place and missed in another.
///
/// Weights apply only to [`TrainCost::Mse`] and [`TrainCost::Rmse`]: output
/// `i`'s squared error is multiplied by `weights[i]`, then the mean is taken
/// over outputs, as [`neat_core::weighted_mse_record`] defines it. Every weight
/// `1.0` is plain MSE, and takes plain MSE's own path so the figures are
/// bit-identical to an unweighted run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TrainMeasure<'a> {
    /// The cost.
    pub cost: TrainCost,
    /// One weight per output, or `None` for the unweighted cost.
    pub output_weights: Option<&'a [f32]>,
}

impl<'a> TrainMeasure<'a> {
    /// Pair a cost with optional output weights. Check the pair against the
    /// creature with [`Self::check`] before measuring anything.
    pub const fn new(cost: TrainCost, output_weights: Option<&'a [f32]>) -> Self {
        Self {
            cost,
            output_weights,
        }
    }

    /// Refuse weights this measure cannot apply: a cost other than MSE or
    /// RMSE, or weights that are not one positive, finite weight per output.
    ///
    /// # Errors
    /// The reason, never a silent fall back to the unweighted cost.
    pub fn check(self, outputs: usize) -> Result<(), String> {
        let Some(weights) = self.output_weights else {
            return Ok(());
        };
        if !OUTPUT_WEIGHTS_COSTS.contains(&self.cost) {
            return Err(format!(
                "outputWeights apply only to cost MSE or RMSE, not {}",
                self.cost
            ));
        }
        validate_output_weights(weights, outputs).map_err(|e| e.to_string())
    }

    /// The weights that change anything: `None` when there are none or every
    /// weight is `1.0`, which is plain MSE.
    pub fn effective_weights(self) -> Option<&'a [f32]> {
        self.output_weights
            .filter(|weights| weights.iter().any(|w| *w != 1.0))
    }

    /// Whether this is plain, unweighted MSE.
    pub fn is_plain_mse(self) -> bool {
        self.cost == TrainCost::Mse && self.effective_weights().is_none()
    }

    /// One record's squared-error figure: the weighted MSE when weights are
    /// set, plain MSE otherwise. The accumulation pass reports this as its
    /// per-record diagnostic, whatever the cost.
    pub fn record_mse(self, targets: &[f32], outputs: &[f32]) -> f64 {
        match self.effective_weights() {
            Some(weights) => weighted_mse_record(targets, outputs, weights),
            None => mse_record(targets, outputs),
        }
    }

    /// [`TrainCost::sum_batch_packed`], weighted when weights are set.
    ///
    /// # Errors
    /// As [`TrainCost::sum_batch_packed`], or weights that do not fit the
    /// creature.
    pub(crate) fn sum_batch_packed(
        self,
        network: &mut CompiledNetwork,
        packed: &[f32],
        inputs: usize,
        outputs: usize,
        forward_only: bool,
    ) -> Result<f64, String> {
        match self.effective_weights() {
            Some(weights) => {
                self.check(outputs)?;
                weighted_mse_sum_batch_packed(
                    network,
                    packed,
                    inputs,
                    outputs,
                    forward_only,
                    weights,
                )
                .map_err(|e| e.to_string())
            }
            None => self
                .cost
                .sum_batch_packed(network, packed, inputs, outputs, forward_only),
        }
    }

    /// [`TrainCost::finalise`]: weights never change how the mean is reported.
    pub(crate) fn finalise(self, loss_sum: f64, records: u64) -> f64 {
        self.cost.finalise(loss_sum, records)
    }
}

impl From<TrainCost> for TrainMeasure<'static> {
    fn from(cost: TrainCost) -> Self {
        Self::new(cost, None)
    }
}

impl fmt::Display for TrainMeasure<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.output_weights {
            Some(_) => write!(f, "weighted {}", self.cost),
            None => self.cost.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_weights_always_check() {
        for cost in TrainCost::value_variants() {
            assert_eq!(TrainMeasure::from(*cost).check(3), Ok(()));
        }
    }

    #[test]
    fn weights_check_with_mse_and_rmse_only() {
        let weights = [2.0f32, 0.5];
        for cost in [TrainCost::Mse, TrainCost::Rmse] {
            assert_eq!(TrainMeasure::new(cost, Some(&weights)).check(2), Ok(()));
        }
        for cost in [TrainCost::Mae, TrainCost::CostFx] {
            let err = TrainMeasure::new(cost, Some(&weights))
                .check(2)
                .expect_err("weights with this cost must be refused");
            assert_eq!(
                err,
                format!("outputWeights apply only to cost MSE or RMSE, not {cost}")
            );
        }
    }

    #[test]
    fn weights_that_do_not_fit_the_creature_are_refused_with_cores_message() {
        let three = [1.0f32, 2.0, 3.0];
        let err = TrainMeasure::new(TrainCost::Mse, Some(&three))
            .check(2)
            .unwrap_err();
        assert!(
            err.contains("3 output weights given for a creature with 2 outputs"),
            "{err}"
        );
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let weights = [1.0f32, bad];
            let err = TrainMeasure::new(TrainCost::Mse, Some(&weights))
                .check(2)
                .unwrap_err();
            assert!(err.contains("output weight 1 is"), "{bad}: {err}");
            assert!(err.contains("positive, finite"), "{bad}: {err}");
        }
    }

    #[test]
    fn unit_weights_are_plain_mse() {
        let unit = [1.0f32, 1.0];
        let measure = TrainMeasure::new(TrainCost::Mse, Some(&unit));
        assert_eq!(measure.effective_weights(), None);
        assert!(measure.is_plain_mse());
        let targets = [0.3f32, -1.7];
        let outputs = [0.1f32, 2.9];
        assert_eq!(
            measure.record_mse(&targets, &outputs).to_bits(),
            mse_record(&targets, &outputs).to_bits()
        );
    }

    #[test]
    fn weights_weight_each_outputs_squared_error() {
        let weights = [4.0f32, 0.5];
        let measure = TrainMeasure::new(TrainCost::Mse, Some(&weights));
        assert!(!measure.is_plain_mse());
        assert_eq!(measure.effective_weights(), Some(&weights[..]));
        // (4·1² + 0.5·2²) / 2 = 3
        assert_eq!(measure.record_mse(&[1.0, 2.0], &[0.0, 0.0]), 3.0);
        assert!(!TrainMeasure::new(TrainCost::Rmse, None).is_plain_mse());
    }

    #[test]
    fn a_measure_names_its_cost_and_whether_it_is_weighted() {
        let weights = [2.0f32];
        assert_eq!(TrainMeasure::from(TrainCost::Rmse).to_string(), "RMSE");
        assert_eq!(
            TrainMeasure::new(TrainCost::Mse, Some(&weights)).to_string(),
            "weighted MSE"
        );
    }

    #[test]
    fn names_round_trip_as_callers_spell_them() {
        for (cost, name) in [
            (TrainCost::Mse, "MSE"),
            (TrainCost::Mae, "MAE"),
            (TrainCost::Rmse, "RMSE"),
            (TrainCost::CostFx, "CostFX"),
        ] {
            assert_eq!(cost.as_str(), name);
            assert_eq!(serde_json::to_string(&cost).unwrap(), format!("\"{name}\""));
            assert_eq!(
                serde_json::from_str::<TrainCost>(&format!("\"{name}\"")).unwrap(),
                cost
            );
            assert_eq!(TrainCost::from_str(name, false).unwrap(), cost);
        }
    }

    #[test]
    fn an_unknown_cost_is_refused() {
        assert!(serde_json::from_str::<TrainCost>("\"HINGE\"").is_err());
        assert!(serde_json::from_str::<TrainCost>("\"mse\"").is_err());
        assert!(TrainCost::from_str("CostFx", false).is_err());
    }

    #[test]
    fn mse_is_the_default() {
        assert_eq!(TrainCost::default(), TrainCost::Mse);
    }

    #[test]
    fn rmse_reports_the_root_of_the_mean_and_the_others_the_mean() {
        assert_eq!(TrainCost::Rmse.finalise(8.0, 2), 2.0);
        assert_eq!(TrainCost::Mse.finalise(8.0, 2), 4.0);
        assert_eq!(TrainCost::Mae.finalise(8.0, 2), 4.0);
        assert_eq!(TrainCost::CostFx.finalise(8.0, 2), 4.0);
    }
}
