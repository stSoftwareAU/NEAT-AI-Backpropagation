//! The cost a `train` run measures its error with (NEAT-AI #4241).
//!
//! Backprop's gradient is the same for every cost: blame starts from
//! `target − activation`, as in NEAT-AI's TypeScript trainer. The cost decides
//! how an epoch's candidate is *judged*: the baseline, every candidate and the
//! reported best are measured with it, and plain (non-scorer) acceptance keeps
//! a candidate only when this measure falls. That is what NEAT-AI's `costName`
//! and `customCost` did in the TypeScript loop.
//!
//! The loss maths lives in `neat-core`; this module only names the costs the
//! trainer accepts and routes each to core.

use clap::ValueEnum;
use neat_core::{
    CompiledNetwork, cost_fx_sum_batch_packed, mae_sum_batch_packed, mse_sum_batch_packed,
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

#[cfg(test)]
mod tests {
    use super::*;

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
