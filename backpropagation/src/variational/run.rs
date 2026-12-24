//! The variational epoch: stream the selection once, sample weights per
//! minibatch, take Adam steps on the posterior, and propose a mean-weight clone.

use crate::cost::{TrainCost, TrainMeasure};
use crate::deadline::Deadline;
use crate::sampling::{RecordCursor, RecordSelection};
use crate::trust_region::output_uuids;
use crate::variational::gradient::PathwiseGradient;
use crate::variational::posterior::{Adam, GaussianPosterior, standard_normal};
use crate::variational::settings::{NOISE_SALT, SUBSET_SALT, VariationalMode};
use neat_core::{
    CompiledNetwork, CreatureExport, NEURON_TYPE_CONSTANT, SquashType, SynapseType,
    TrainingDataConfig, TrainingRecord, compile_creature,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Mean learning rate as a multiple of the initial posterior scale.
pub const MEAN_STEP: f64 = 0.25;
/// Learning rate of `rho`.
pub const RHO_STEP: f64 = 0.05;
/// Smallest minibatch.
pub const MIN_MINIBATCH: u64 = 8;
/// Most optimiser steps in one epoch.
pub const MAX_STEPS_PER_EPOCH: u64 = 64;
/// Most memory the estimate of a run's posterior and optimiser state (with the
/// epoch snapshot), minibatch arrays and compiled networks may reach: 1 GiB.
pub const MEMORY_LIMIT_BYTES: u64 = 1 << 30;
/// Compiled bytes per synapse: `SynapseData` (8) and the hot weight and source
/// arrays (4 + 2), rounded up.
const NETWORK_SYNAPSE_BYTES: u64 = 16;
/// Compiled bytes per neuron, inputs included: `NeuronData` (12), activation,
/// hint and trace slots (~20) and the 32-lane MSE scratch (128), rounded up.
const NETWORK_NEURON_BYTES: u64 = 192;
/// Separates the diagnostic noise stream from the training one.
const PREDICTIVE_SALT: u64 = 0xD6E8_FEB8_6659_FD93;

/// What a non-ordinary run should do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariationalPlan {
    /// How to propose: variational, jitter or point estimate (never
    /// ordinary).
    pub mode: VariationalMode,
    /// Fraction of eligible weights to train.
    pub trainable_fraction: f64,
    /// Cap on trainable weights.
    pub max_weights: usize,
    /// Prior standard deviation.
    pub prior_scale: f64,
    /// Initial posterior standard deviation.
    pub posterior_scale: f64,
    /// KL strength.
    pub kl_strength: f64,
    /// Monte Carlo samples per minibatch (variational only).
    pub samples: u32,
    /// Whether `samples` was drawn, so the memory limit may lower it.
    pub samples_drawn: bool,
    /// Experiment seed.
    pub seed: u64,
    /// Most a weight may move from the incumbent's in one proposal.
    pub maximum_weight_adjustment_scale: f64,
    /// Hard weight magnitude limit.
    pub limit_weight_scale: f64,
    /// Only weights into output neurons.
    pub outputs_only: bool,
    /// Only weights not into output neurons.
    pub hidden_only: bool,
}

/// Which weights a run may move. The exclusion counts are disjoint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Coverage {
    /// Synapses in the creature.
    pub total_weights: usize,
    /// Synapses that could be trained.
    pub eligible_weights: usize,
    /// Synapses this run trains.
    pub trainable_weights: usize,
    /// `trainable / eligible`.
    pub coverage: f64,
    /// Whether `max_weights` cut the requested fraction.
    pub limited_by_max_weights: bool,
    /// Excluded as frozen.
    pub frozen_weights: usize,
    /// Excluded by the outputs-only / hidden-only scope.
    pub out_of_scope_weights: usize,
    /// Excluded as unsupported: `IF` condition links, and links into
    /// `Step`/`Bipolar` or constant neurons.
    pub unsupported_weights: usize,
    /// Biases, none of which are trained.
    pub biases_held: usize,
}

/// What a run consumed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunUsage {
    /// Backward passes: records × samples.
    pub gradient_passes: u64,
    /// Adam steps taken, including ones later rolled back.
    pub optimiser_steps: u64,
    /// Epochs undone for a non-finite value.
    pub non_finite_rollbacks: u64,
    /// Proposals undone because they were rejected, or left unjudged by a
    /// deadline.
    pub rejected_rollbacks: u64,
    /// Bytes of posterior and optimiser state (the epoch snapshot doubles it).
    pub posterior_bytes: u64,
    /// Estimated bytes of a training epoch: the state twice (with its
    /// snapshot), the minibatch arrays and the compiled networks held at once.
    pub estimated_peak_bytes: u64,
    /// The limit that estimate is held to.
    pub memory_limit_bytes: u64,
    /// Bytes of per-sample weights, gradients and noise held during a
    /// minibatch: samples × (2 × total weights + trainable) × 8, with one
    /// sample for a point estimate and 0 for jitter. Excludes the compiled
    /// networks, which `processPeakRssKb` covers. `maxWeights` does not bound
    /// it, as it grows with the creature's total weights.
    pub minibatch_bytes: u64,
}

/// One epoch's proposal.
#[derive(Debug, Clone)]
pub struct EpochProposal {
    /// The incumbent with the trainable weights set to the posterior means.
    pub candidate: CreatureExport,
    /// Records behind the completed optimiser steps.
    pub records: u64,
    /// Whether the deadline cut the epoch short.
    pub partial: bool,
    /// Mean sampled-weight MSE over those records (the loss at the means
    /// under a point estimate; NaN under jitter, which measures no loss).
    pub sampled_loss: f64,
    /// Total `KL(q ‖ p)` after the epoch.
    pub kl: f64,
}

/// The outcome of one epoch.
#[derive(Debug, Clone)]
pub enum VariationalEpoch {
    /// A candidate to judge; follow with [`VariationalRun::settle`].
    Proposed(Box<EpochProposal>),
    /// The deadline expired before any optimiser step.
    Expired,
    /// A non-finite value appeared; the posterior was restored.
    NonFinite,
}

/// Posterior predictive diagnostics over a record selection.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictiveReport {
    /// Records scored.
    pub records: u64,
    /// Posterior draws.
    pub samples: u32,
    /// MSE of the prediction averaged over the draws.
    pub posterior_predictive_mse: f64,
    /// MSE of the mean-weight network.
    pub mean_weight_mse: f64,
    /// Root mean variance of the outputs across draws.
    pub predictive_std: f64,
}

/// Posterior and optimiser state: what a rollback restores.
#[derive(Debug, Clone)]
struct State {
    posterior: GaussianPosterior,
    adam_mean: Adam,
    adam_rho: Adam,
}

/// The sizes the memory estimate is made from.
#[derive(Debug, Clone, Copy)]
struct Footprint {
    synapses: u64,
    /// Neurons, inputs included.
    neurons: u64,
    trainable: u64,
}

impl Footprint {
    /// One compiled network.
    fn network(self) -> u64 {
        self.synapses * NETWORK_SYNAPSE_BYTES + self.neurons * NETWORK_NEURON_BYTES
    }

    /// Posterior and optimiser state: means, rhos, prior means and two Adam
    /// moments for two vectors.
    fn state(self) -> u64 {
        self.trainable * 7 * size_of::<f64>() as u64
    }

    /// Weights, gradients and noise of `samples` networks in a minibatch.
    fn arrays(self, samples: u64) -> u64 {
        samples * (2 * self.synapses + self.trainable) * size_of::<f64>() as u64
    }

    /// A training epoch. Jitter (`samples` 0) and a point estimate each count
    /// one network.
    fn training(self, samples: u64) -> u64 {
        2 * self.state() + self.arrays(samples) + samples.max(1) * self.network()
    }

    /// A predictive report: `samples` draws and the mean-weight network.
    fn predictive(self, samples: u64) -> u64 {
        2 * self.state() + (samples + 1) * self.network()
    }
}

/// `samples`, lowered to the most that fits `limit` when it was drawn.
///
/// # Errors
/// An explicit count, or not even one sample, over the limit.
fn fit_samples(limit: u64, size: Footprint, samples: u64, drawn: bool) -> Result<u64, String> {
    let estimate = size.training(samples);
    if estimate <= limit {
        return Ok(samples);
    }
    if drawn && let Some(fits) = (1..samples).rev().find(|&s| size.training(s) <= limit) {
        return Ok(fits);
    }
    Err(format!(
        "variational: estimated memory of {estimate} bytes exceeds the limit of {limit} bytes"
    ))
}

/// The sampled networks and gradient sums of one minibatch.
struct Minibatch {
    eps: Vec<Vec<f64>>,
    weights: Vec<Vec<f64>>,
    networks: Vec<CompiledNetwork>,
    grads: Vec<Vec<f64>>,
    loss_sum: f64,
    records: u64,
}

/// Where an epoch's record stream ended.
enum Pass {
    Done {
        records: u64,
        loss: f64,
        partial: bool,
    },
    Expired,
    NonFinite,
}

/// A variational experiment over one creature.
#[derive(Debug, Clone)]
pub struct VariationalRun {
    plan: VariationalPlan,
    size: Footprint,
    trainable: Vec<usize>,
    state: State,
    snapshot: Option<State>,
    gradient: PathwiseGradient,
    coverage: Coverage,
    usage: RunUsage,
    noise_variance: Option<f64>,
    records: u64,
    step_factor: f64,
    noise: StdRng,
}

impl VariationalRun {
    /// Choose the trainable weights and start the posterior at the creature.
    ///
    /// # Errors
    /// An unusable creature, no eligible weights, or an estimate over the
    /// memory limit.
    pub fn new(creature: &CreatureExport, plan: &VariationalPlan) -> Result<Self, String> {
        Self::within(creature, plan, MEMORY_LIMIT_BYTES)
    }

    /// [`Self::new`] under a memory limit of `limit` bytes.
    pub(crate) fn within(
        creature: &CreatureExport,
        plan: &VariationalPlan,
        limit: u64,
    ) -> Result<Self, String> {
        let gradient = PathwiseGradient::new(creature)?;
        let layout = gradient.layout();
        let outputs = output_uuids(creature);
        let mut coverage = Coverage {
            total_weights: creature.synapses.len(),
            biases_held: creature.neurons.len(),
            ..Coverage::default()
        };
        let mut eligible = Vec::new();
        for (i, synapse) in creature.synapses.iter().enumerate() {
            let target = &layout.neuron_templates[layout.synapse_templates[i].to as usize];
            let squash = SquashType::from(target.squash_type);
            let into_output = outputs.contains(synapse.to_uuid.as_str());
            if synapse.is_frozen() {
                coverage.frozen_weights += 1;
            } else if (plan.outputs_only && !into_output) || (plan.hidden_only && into_output) {
                coverage.out_of_scope_weights += 1;
            } else if target.neuron_type == NEURON_TYPE_CONSTANT
                || matches!(squash, SquashType::Step | SquashType::Bipolar)
                || (squash == SquashType::If && layout.synapse_roles[i] == SynapseType::Condition)
            {
                coverage.unsupported_weights += 1;
            } else {
                eligible.push(i);
            }
        }
        coverage.eligible_weights = eligible.len();
        if eligible.is_empty() {
            return Err(format!(
                "variational: no eligible weights (frozen {}, out of scope {}, unsupported {})",
                coverage.frozen_weights,
                coverage.out_of_scope_weights,
                coverage.unsupported_weights
            ));
        }
        // The slack stops e.g. 0.1 × 30 rounding up to 4.
        let wanted = (plan.trainable_fraction * eligible.len() as f64 - 1e-9)
            .ceil()
            .max(1.0) as usize;
        let count = wanted.min(plan.max_weights.max(1)).min(eligible.len());
        coverage.limited_by_max_weights = wanted > plan.max_weights;
        coverage.trainable_weights = count;
        coverage.coverage = count as f64 / eligible.len() as f64;
        eligible.shuffle(&mut StdRng::seed_from_u64(plan.seed ^ SUBSET_SALT));
        eligible.truncate(count);
        eligible.sort_unstable();

        let samples = match plan.mode {
            VariationalMode::Jitter => 0,
            VariationalMode::PointEstimate => 1,
            _ => plan.samples.max(1) as usize,
        };
        let size = Footprint {
            synapses: coverage.total_weights as u64,
            neurons: (creature.input + creature.neurons.len()) as u64,
            trainable: count as u64,
        };
        let samples = fit_samples(
            limit,
            size,
            samples as u64,
            plan.mode == VariationalMode::Variational && plan.samples_drawn,
        )?;
        let mut plan = *plan;
        if plan.mode == VariationalMode::Variational {
            plan.samples = samples as u32;
        }

        let means = eligible
            .iter()
            .map(|&i| creature.synapses[i].weight)
            .collect();
        Ok(Self {
            state: State {
                posterior: GaussianPosterior::new(means, plan.posterior_scale, plan.prior_scale),
                adam_mean: Adam::new(count),
                adam_rho: Adam::new(count),
            },
            snapshot: None,
            usage: RunUsage {
                posterior_bytes: size.state(),
                minibatch_bytes: size.arrays(samples),
                estimated_peak_bytes: size.training(samples),
                memory_limit_bytes: limit,
                ..RunUsage::default()
            },
            noise_variance: None,
            records: 0,
            step_factor: 1.0,
            noise: StdRng::seed_from_u64(plan.seed ^ NOISE_SALT),
            trainable: eligible,
            plan,
            size,
            gradient,
            coverage,
        })
    }

    /// Which weights this run trains.
    pub fn coverage(&self) -> &Coverage {
        &self.coverage
    }

    /// Monte Carlo samples per minibatch, after the memory limit.
    pub(crate) fn samples(&self) -> u32 {
        self.plan.samples
    }

    /// Whether a predictive report of `samples` draws fits the memory limit.
    pub(crate) fn predictive_fits(&self, samples: u32) -> bool {
        self.size.predictive(u64::from(samples)) <= self.usage.memory_limit_bytes
    }

    /// What the run has consumed so far.
    pub fn usage(&self) -> &RunUsage {
        &self.usage
    }

    /// Fix `τ²` (the incumbent's baseline MSE) and `N`, returning the `τ²`
    /// used: at least `1e-12`.
    pub fn set_likelihood(&mut self, noise_variance: f64, records: u64) -> f64 {
        let used = noise_variance.max(1e-12);
        self.noise_variance = Some(used);
        self.records = records;
        used
    }

    /// Run one epoch from `incumbent`.
    ///
    /// `rate` scales both learning rates. The deadline is read once after each
    /// record is read and before it is used; an incomplete minibatch is then
    /// dropped.
    ///
    /// # Errors
    /// Unreadable data, no records, or no likelihood set.
    pub fn epoch(
        &mut self,
        incumbent: &CreatureExport,
        training_data: &Path,
        selection: RecordSelection<'_>,
        output_weights: Option<&[f32]>,
        deadline: Option<&Deadline<'_>>,
        rate: f64,
    ) -> Result<VariationalEpoch, String> {
        self.check_topology(incumbent)?;
        self.snapshot = None;
        let before = self.state.clone();
        let pass = if self.plan.mode == VariationalMode::Jitter {
            Ok(self.jitter(deadline))
        } else {
            self.train_pass(
                incumbent,
                training_data,
                selection,
                output_weights,
                deadline,
                rate,
            )
        };
        if matches!(pass, Ok(Pass::Done { .. })) {
            self.cap_means(incumbent);
        }
        match pass {
            Ok(Pass::Done {
                records,
                loss,
                partial,
            }) => {
                self.snapshot = Some(before);
                Ok(VariationalEpoch::Proposed(Box::new(EpochProposal {
                    candidate: self.with_weights(incumbent, &self.state.posterior.mean),
                    records,
                    partial,
                    sampled_loss: loss,
                    kl: self.state.posterior.kl(),
                })))
            }
            Ok(Pass::Expired) => {
                self.state = before;
                Ok(VariationalEpoch::Expired)
            }
            Ok(Pass::NonFinite) => {
                self.state = before;
                self.usage.non_finite_rollbacks += 1;
                self.step_factor *= 0.5;
                Ok(VariationalEpoch::NonFinite)
            }
            Err(error) => {
                self.state = before;
                Err(error)
            }
        }
    }

    /// Hold each mean to the ordinary trainer's weight caps: first its move
    /// from the incumbent's weight, then its magnitude.
    fn cap_means(&mut self, incumbent: &CreatureExport) {
        let step = self.plan.maximum_weight_adjustment_scale;
        let limit = self.plan.limit_weight_scale;
        for (&i, mean) in self.trainable.iter().zip(&mut self.state.posterior.mean) {
            let current = incumbent.synapses[i].weight;
            let difference = *mean - current;
            if difference.abs() > step {
                *mean = current + step.copysign(difference);
            }
            if mean.abs() > limit {
                *mean = limit.copysign(*mean);
            }
        }
    }

    /// Keep (`true`) or undo (`false`) the last proposal. The noise stream is
    /// not rewound, so the next attempt differs.
    pub fn settle(&mut self, accepted: bool) {
        let Some(before) = self.snapshot.take() else {
            return;
        };
        if !accepted {
            self.state = before;
            self.usage.rejected_rollbacks += 1;
            if self.plan.mode != VariationalMode::Jitter {
                self.step_factor *= 0.5;
            }
        }
    }

    /// Posterior predictive diagnostics for `creature` over at most
    /// `max_records` of the selection. Leaves the training state untouched.
    /// The deadline is read once per record; `None` when it expires.
    ///
    /// # Errors
    /// Unreadable data or no records.
    #[allow(clippy::too_many_arguments)]
    pub fn predictive(
        &self,
        creature: &CreatureExport,
        training_data: &Path,
        selection: RecordSelection<'_>,
        output_weights: Option<&[f32]>,
        max_records: u64,
        samples: u32,
        deadline: Option<&Deadline<'_>>,
    ) -> Result<Option<PredictiveReport>, String> {
        self.check_topology(creature)?;
        let samples = samples.max(1);
        let measure = TrainMeasure::new(TrainCost::Mse, output_weights);
        let posterior = &self.state.posterior;
        let mut rng = StdRng::seed_from_u64(self.plan.seed ^ NOISE_SALT ^ PREDICTIVE_SALT);
        let mut weights = posterior.mean.clone();
        let mut mean_network = compile(&self.with_weights(creature, &weights))?;
        let mut networks = Vec::with_capacity(samples as usize);
        for _ in 0..samples {
            let eps = draw(&mut rng, weights.len());
            posterior.sample_into(&eps, &mut weights);
            networks.push(compile(&self.with_weights(creature, &weights))?);
        }

        let outputs = creature.output;
        let config = TrainingDataConfig::new(creature.input, outputs);
        let mut cursor = RecordCursor::open(training_data, config, selection)?;
        let mut record = empty_record();
        let mut point = vec![0.0f32; outputs];
        let mut drawn = vec![vec![0.0f32; outputs]; networks.len()];
        let mut average = vec![0.0f32; outputs];
        let (mut count, mut predictive, mut mean_weight, mut variance) = (0u64, 0.0, 0.0, 0.0);
        while count < max_records && cursor.next_into(&mut record)? {
            if deadline.is_some_and(Deadline::expired) {
                return Ok(None);
            }
            mean_network.activate_into(&record.inputs, &mut point);
            for (network, out) in networks.iter_mut().zip(&mut drawn) {
                network.activate_into(&record.inputs, out);
            }
            for (i, slot) in average.iter_mut().enumerate() {
                let n = f64::from(samples);
                let mean = drawn.iter().map(|d| f64::from(d[i])).sum::<f64>() / n;
                variance += drawn
                    .iter()
                    .map(|d| (f64::from(d[i]) - mean).powi(2))
                    .sum::<f64>()
                    / n;
                *slot = mean as f32;
            }
            predictive += measure.record_mse(&record.outputs, &average);
            mean_weight += measure.record_mse(&record.outputs, &point);
            count += 1;
        }
        if count == 0 {
            return Err("no training records read".into());
        }
        let n = count as f64;
        Ok(Some(PredictiveReport {
            records: count,
            samples,
            posterior_predictive_mse: predictive / n,
            mean_weight_mse: mean_weight / n,
            predictive_std: (variance / (n * outputs as f64)).sqrt(),
        }))
    }

    fn check_topology(&self, creature: &CreatureExport) -> Result<(), String> {
        if creature.synapses.len() != self.coverage.total_weights
            || creature.neurons.len() != self.coverage.biases_held
        {
            return Err("variational: the creature's topology changed during the run".into());
        }
        Ok(())
    }

    /// `creature` with the trainable weights replaced.
    fn with_weights(&self, creature: &CreatureExport, weights: &[f64]) -> CreatureExport {
        let mut out = creature.clone();
        for (&i, &w) in self.trainable.iter().zip(weights) {
            out.synapses[i].weight = w;
        }
        out
    }

    /// Matched noise control: one jitter of the means, no gradient.
    fn jitter(&mut self, deadline: Option<&Deadline<'_>>) -> Pass {
        if deadline.is_some_and(Deadline::expired) {
            return Pass::Expired;
        }
        for mean in &mut self.state.posterior.mean {
            *mean += self.plan.posterior_scale * standard_normal(&mut self.noise);
            if !(*mean as f32).is_finite() {
                return Pass::NonFinite;
            }
        }
        Pass::Done {
            records: self.records,
            loss: f64::NAN,
            partial: false,
        }
    }

    fn train_pass(
        &mut self,
        incumbent: &CreatureExport,
        training_data: &Path,
        selection: RecordSelection<'_>,
        output_weights: Option<&[f32]>,
        deadline: Option<&Deadline<'_>>,
        rate: f64,
    ) -> Result<Pass, String> {
        let tau2 = self
            .noise_variance
            .ok_or("variational: the likelihood has not been set")?;
        let size = self
            .records
            .div_ceil(MAX_STEPS_PER_EPOCH)
            .max(MIN_MINIBATCH);
        let config = TrainingDataConfig::new(incumbent.input, incumbent.output);
        let mut cursor = RecordCursor::open(training_data, config, selection)?;
        let mut record = empty_record();
        let mut batch: Option<Minibatch> = None;
        let (mut records, mut loss_sum, mut partial) = (0u64, 0.0, false);
        loop {
            let read = cursor.next_into(&mut record)?;
            if read {
                if deadline.is_some_and(Deadline::expired) {
                    partial = true;
                    break;
                }
                let current = match &mut batch {
                    Some(current) => current,
                    None => {
                        let eps = self.batch_noise();
                        let Some(opened) = self.open_batch(incumbent, eps)? else {
                            return Ok(Pass::NonFinite);
                        };
                        batch.insert(opened)
                    }
                };
                if !self.add_record(current, &record, output_weights, tau2) {
                    return Ok(Pass::NonFinite);
                }
            }
            // A full minibatch, or the natural end's short one.
            if let Some(full) = batch.take_if(|b| !read || b.records == size) {
                if !self.apply_batch(&full, incumbent.output, rate) {
                    return Ok(Pass::NonFinite);
                }
                records += full.records;
                loss_sum += full.loss_sum;
            }
            if !read {
                break;
            }
        }
        if records == 0 {
            return if partial {
                Ok(Pass::Expired)
            } else {
                Err("no training records read".into())
            };
        }
        Ok(Pass::Done {
            records,
            loss: loss_sum / records as f64,
            partial,
        })
    }

    /// One noise vector per network of a minibatch. A point estimate is a
    /// single network at the means, and leaves the noise stream alone.
    fn batch_noise(&mut self) -> Vec<Vec<f64>> {
        let len = self.trainable.len();
        if self.plan.mode == VariationalMode::PointEstimate {
            return vec![vec![0.0; len]];
        }
        (0..self.plan.samples.max(1))
            .map(|_| draw(&mut self.noise, len))
            .collect()
    }

    /// Compile one network per noise vector. `None` for a non-finite weight.
    fn open_batch(
        &self,
        incumbent: &CreatureExport,
        eps: Vec<Vec<f64>>,
    ) -> Result<Option<Minibatch>, String> {
        let mut scratch = incumbent.clone();
        let mut sampled = vec![0.0; self.trainable.len()];
        let mut weights = Vec::with_capacity(eps.len());
        let mut networks = Vec::with_capacity(eps.len());
        for noise in &eps {
            self.state.posterior.sample_into(noise, &mut sampled);
            if sampled.iter().any(|w| !(*w as f32).is_finite()) {
                return Ok(None);
            }
            for (&i, &w) in self.trainable.iter().zip(&sampled) {
                scratch.synapses[i].weight = w;
            }
            networks.push(compile(&scratch)?);
            weights.push(scratch.synapses.iter().map(|s| s.weight).collect());
        }
        Ok(Some(Minibatch {
            grads: vec![vec![0.0; incumbent.synapses.len()]; eps.len()],
            eps,
            weights,
            networks,
            loss_sum: 0.0,
            records: 0,
        }))
    }

    /// Forward and backward one record through every sample. `false` for a
    /// non-finite loss.
    fn add_record(
        &mut self,
        batch: &mut Minibatch,
        record: &TrainingRecord,
        output_weights: Option<&[f32]>,
        tau2: f64,
    ) -> bool {
        let outputs = record.outputs.len();
        let mut adjoint = vec![0.0; outputs];
        let samples = batch.networks.len() as f64;
        for ((network, weights), grad) in batch
            .networks
            .iter_mut()
            .zip(&batch.weights)
            .zip(&mut batch.grads)
        {
            let traced = network.activate_and_trace(&record.inputs, outputs);
            let mut error = 0.0;
            for (i, slot) in adjoint.iter_mut().enumerate() {
                let v = output_weights.map_or(1.0, |w| f64::from(w[i]));
                let residual = f64::from(record.outputs[i]) - f64::from(traced[i]);
                error += v * residual * residual / outputs as f64;
                *slot = -v * residual / (outputs as f64 * tau2);
            }
            if !error.is_finite() {
                return false;
            }
            batch.loss_sum += error / samples;
            self.gradient.accumulate(network, weights, &adjoint, grad);
            self.usage.gradient_passes += 1;
        }
        batch.records += 1;
        true
    }

    /// Averages of `dJ_lik/dw` and `dJ_lik/dw · ε` over records and samples.
    fn averages(&self, batch: &Minibatch) -> (Vec<f64>, Vec<f64>) {
        let scale = 1.0 / (batch.records as f64 * batch.eps.len() as f64);
        let mut g = vec![0.0; self.trainable.len()];
        let mut g_eps = vec![0.0; self.trainable.len()];
        for (grad, eps) in batch.grads.iter().zip(&batch.eps) {
            for (k, &i) in self.trainable.iter().enumerate() {
                g[k] += grad[i] * scale;
                g_eps[k] += grad[i] * eps[k] * scale;
            }
        }
        (g, g_eps)
    }

    fn apply_batch(&mut self, batch: &Minibatch, outputs: usize, rate: f64) -> bool {
        let (g, g_eps) = self.averages(batch);
        let count = self.records.max(1) as f64 * outputs as f64;
        self.apply_step(&g, &g_eps, self.plan.kl_strength / count, rate)
    }

    /// One Adam step. `false` for a non-finite gradient or parameter. A point
    /// estimate never steps `rho`.
    fn apply_step(&mut self, g: &[f64], g_eps: &[f64], kl_weight: f64, rate: f64) -> bool {
        let fit_scale = self.plan.mode != VariationalMode::PointEstimate;
        let state = &mut self.state;
        let (d_mean, d_rho) = state.posterior.gradient(g, g_eps, kl_weight);
        if d_mean.iter().chain(&d_rho).any(|d| !d.is_finite()) {
            return false;
        }
        let factor = self.step_factor * rate;
        state.adam_mean.step(
            &mut state.posterior.mean,
            &d_mean,
            MEAN_STEP * self.plan.posterior_scale * factor,
        );
        if fit_scale {
            state
                .adam_rho
                .step(&mut state.posterior.rho, &d_rho, RHO_STEP * factor);
            state.posterior.floor_scales();
        }
        self.usage.optimiser_steps += 1;
        state.posterior.mean.iter().all(|m| (*m as f32).is_finite())
            && state.posterior.rho.iter().all(|r| r.is_finite())
    }
}

fn compile(creature: &CreatureExport) -> Result<CompiledNetwork, String> {
    compile_creature(creature).map_err(|e| e.to_string())
}

fn draw(rng: &mut StdRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| standard_normal(rng)).collect()
}

fn empty_record() -> TrainingRecord {
    TrainingRecord {
        inputs: Vec::new(),
        outputs: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_core::parse_creature_json;
    use std::cell::Cell;
    use tempfile::{TempDir, tempdir};

    const LINEAR: &str = r#"{"input":1,"output":1,"forwardOnly":true,
      "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
      "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":0.5}]}"#;

    /// One frozen, one condition, one into STEP, and trainable links.
    const MIXED: &str = r#"{"input":2,"output":1,"forwardOnly":true,
      "neurons":[
        {"type":"hidden","uuid":"h1","bias":0.1,"squash":"TANH"},
        {"type":"hidden","uuid":"s1","bias":0.0,"squash":"STEP"},
        {"type":"output","uuid":"o1","bias":0.2,"squash":"IF"}],
      "synapses":[
        {"fromUUID":"input-0","toUUID":"h1","weight":0.3},
        {"fromUUID":"input-1","toUUID":"h1","weight":0.4,"frozen":true},
        {"fromUUID":"input-0","toUUID":"s1","weight":0.6},
        {"fromUUID":"input-0","toUUID":"o1","weight":1.0,"type":"condition"},
        {"fromUUID":"h1","toUUID":"o1","weight":0.7,"type":"positive"},
        {"fromUUID":"input-1","toUUID":"o1","weight":-0.2,"type":"negative"}]}"#;

    fn creature(json: &str) -> CreatureExport {
        parse_creature_json(json).unwrap()
    }

    fn plan() -> VariationalPlan {
        VariationalPlan {
            mode: VariationalMode::Variational,
            trainable_fraction: 1.0,
            max_weights: 1000,
            prior_scale: 1.0,
            posterior_scale: 0.02,
            kl_strength: 0.1,
            samples: 2,
            samples_drawn: false,
            seed: 11,
            maximum_weight_adjustment_scale: 10.0,
            limit_weight_scale: 100_000.0,
            outputs_only: false,
            hidden_only: false,
        }
    }

    fn corpus(rows: &[Vec<f32>]) -> TempDir {
        let dir = tempdir().unwrap();
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(dir.path().join("0.bin"), bytes).unwrap();
        dir
    }

    fn line(n: u16) -> TempDir {
        let rows: Vec<_> = (0..n)
            .map(|i| {
                let x = f32::from(i % 4) - 1.5;
                vec![x, 2.0 * x]
            })
            .collect();
        corpus(&rows)
    }

    fn epoch(
        run: &mut VariationalRun,
        creature: &CreatureExport,
        dir: &TempDir,
        deadline: Option<&Deadline<'_>>,
    ) -> VariationalEpoch {
        run.epoch(
            creature,
            dir.path(),
            RecordSelection::Prefix(None),
            None,
            deadline,
            1.0,
        )
        .unwrap()
    }

    fn proposed(outcome: VariationalEpoch) -> EpochProposal {
        match outcome {
            VariationalEpoch::Proposed(p) => *p,
            other => panic!("expected a proposal, got {other:?}"),
        }
    }

    #[test]
    fn the_linear_estimator_matches_the_hand_formula_and_the_objective() {
        let parent = creature(LINEAR);
        let mut run = VariationalRun::new(&parent, &plan()).unwrap();
        run.state.posterior.mean[0] = 0.75;
        let rows = [(1.0, 2.0), (-0.5, -1.0), (2.0, 3.0)];
        let (tau2, lambda, eps) = (0.5, 0.1, 0.8);
        let mut batch = run.open_batch(&parent, vec![vec![eps]]).unwrap().unwrap();
        for (x, y) in rows {
            let record = TrainingRecord {
                inputs: vec![x],
                outputs: vec![y],
            };
            assert!(run.add_record(&mut batch, &record, None, tau2));
        }
        let (g, g_eps) = run.averages(&batch);
        let q = run.state.posterior.clone();
        let kl_weight = lambda / 3.0;
        let (d_mean, d_rho) = q.gradient(&g, &g_eps, kl_weight);

        let w = 0.75 + q.scale(0) * eps;
        let hand = rows
            .iter()
            .map(|&(x, y)| -(f64::from(y) - w * f64::from(x)) * f64::from(x) / tau2)
            .sum::<f64>()
            / 3.0;
        assert!((g[0] - hand).abs() < 1e-5, "{} vs {hand}", g[0]);
        assert!((g_eps[0] - hand * eps).abs() < 1e-5);

        let objective = |mean: f64, rho: f64| {
            let mut p = q.clone();
            (p.mean[0], p.rho[0]) = (mean, rho);
            let w = mean + p.scale(0) * eps;
            let error: f64 = rows
                .iter()
                .map(|&(x, y)| (f64::from(y) - w * f64::from(x)).powi(2))
                .sum();
            error / 3.0 / (2.0 * tau2) + kl_weight * p.kl()
        };
        let (m, r, h) = (q.mean[0], q.rho[0], 1e-6);
        let numeric_mean = (objective(m + h, r) - objective(m - h, r)) / (2.0 * h);
        let numeric_rho = (objective(m, r + h) - objective(m, r - h)) / (2.0 * h);
        assert!((d_mean[0] - numeric_mean).abs() < 1e-5);
        assert!((d_rho[0] - numeric_rho).abs() < 1e-5);
    }

    #[test]
    fn optimising_recovers_the_conjugate_posterior() {
        let mut run = VariationalRun::new(&creature(LINEAR), &plan()).unwrap();
        let xs: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
        let ys: [f64; 4] = [-2.9, -1.2, 0.8, 3.1];
        let tau2 = 0.5;
        let n = 4.0;
        let xx = xs.iter().map(|x| x * x).sum::<f64>();
        let xy = xs.iter().zip(&ys).map(|(x, y)| x * y).sum::<f64>();
        let precision = 1.0 + xx / tau2; // Prior N(0.5, 1).
        let mean = (0.5 + xy / tau2) / precision;
        let scale = precision.sqrt().recip();
        run.plan.posterior_scale = 0.5;
        for step in 0..6000 {
            let q = &run.state.posterior;
            // Exact expectations of `g` and `g·ε` (Stein).
            let g = (xx * q.mean[0] - xy) / (n * tau2);
            let g_eps = q.scale(0) * xx / (n * tau2);
            let rate = 1.0 / (1.0 + f64::from(step) / 100.0);
            assert!(run.apply_step(&[g], &[g_eps], 1.0 / n, rate));
        }
        let q = &run.state.posterior;
        assert!((q.mean[0] - mean).abs() < 0.01, "{} vs {mean}", q.mean[0]);
        assert!(
            (q.scale(0) - scale).abs() < 0.01,
            "{} vs {scale}",
            q.scale(0)
        );
    }

    #[test]
    fn a_zero_variance_posterior_predicts_like_its_means() {
        let parent = creature(LINEAR);
        let dir = line(8);
        let report = |scale: f64| {
            let p = VariationalPlan {
                posterior_scale: scale,
                ..plan()
            };
            VariationalRun::new(&parent, &p)
                .unwrap()
                .predictive(
                    &parent,
                    dir.path(),
                    RecordSelection::Prefix(None),
                    None,
                    6,
                    16,
                    None,
                )
                .unwrap()
                .unwrap()
        };
        let tight = report(1e-9);
        assert_eq!((tight.records, tight.samples), (6, 16));
        assert!((tight.posterior_predictive_mse - tight.mean_weight_mse).abs() < 1e-6);
        assert!(tight.predictive_std < 1e-6);
        assert!(report(0.5).predictive_std > 0.1);
    }

    #[test]
    fn only_eligible_weights_move_and_the_rest_are_counted() {
        let parent = creature(MIXED);
        let dir = corpus(&[
            vec![1.0, 0.5, 2.0],
            vec![-1.0, 0.5, 1.0],
            vec![0.5, -1.0, -1.0],
        ]);
        let mut run = VariationalRun::new(&parent, &plan()).unwrap();
        let c = run.coverage().clone();
        assert_eq!(
            (c.total_weights, c.eligible_weights, c.trainable_weights),
            (6, 3, 3)
        );
        assert_eq!((c.frozen_weights, c.unsupported_weights), (1, 2));
        assert_eq!(c.biases_held, 3);
        run.set_likelihood(1.0, 3);
        let p = proposed(epoch(&mut run, &parent, &dir, None));
        assert_eq!((p.records, p.partial), (3, false));
        for (i, (a, b)) in parent
            .synapses
            .iter()
            .zip(&p.candidate.synapses)
            .enumerate()
        {
            let moved = a.weight.to_bits() != b.weight.to_bits();
            assert_eq!(moved, [0, 4, 5].contains(&i), "synapse {i}");
        }
        assert_eq!(parent.neurons, p.candidate.neurons);
        assert_eq!(run.usage().gradient_passes, 6);
        assert_eq!(run.usage().optimiser_steps, 1);

        let scoped = VariationalPlan {
            outputs_only: true,
            ..plan()
        };
        let c = VariationalRun::new(&parent, &scoped)
            .unwrap()
            .coverage()
            .clone();
        assert_eq!((c.out_of_scope_weights, c.eligible_weights), (2, 2));
        assert_eq!((c.frozen_weights, c.unsupported_weights), (1, 1));
        let none = VariationalPlan {
            outputs_only: true,
            hidden_only: true,
            ..plan()
        };
        let err = VariationalRun::new(&parent, &none).unwrap_err();
        assert!(err.contains("no eligible weights"), "{err}");
    }

    #[test]
    fn max_weights_caps_the_trainable_subset() {
        let capped = VariationalPlan {
            max_weights: 2,
            ..plan()
        };
        let run = VariationalRun::new(&creature(MIXED), &capped).unwrap();
        let c = run.coverage();
        assert_eq!(c.trainable_weights, 2);
        assert!(c.limited_by_max_weights);
        assert!((c.coverage - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(run.usage().posterior_bytes, 112);
    }

    fn predictive(
        run: &VariationalRun,
        parent: &CreatureExport,
        dir: &TempDir,
    ) -> PredictiveReport {
        let selection = RecordSelection::Prefix(None);
        run.predictive(parent, dir.path(), selection, None, 64, 16, None)
            .unwrap()
            .unwrap()
    }

    fn started(mode: VariationalMode, records: u64) -> VariationalRun {
        let p = VariationalPlan { mode, ..plan() };
        let mut run = VariationalRun::new(&creature(LINEAR), &p).unwrap();
        run.set_likelihood(1.0, records);
        run
    }

    #[test]
    fn a_non_finite_epoch_restores_the_posterior_and_halves_the_step() {
        let parent = creature(LINEAR);
        // One minibatch, so one Adam step, whose size is the rate's.
        let dir = line(8);
        let mut run = started(VariationalMode::PointEstimate, 8);
        let before = predictive(&run, &parent, &dir);
        let outcome = run
            .epoch(
                &parent,
                dir.path(),
                RecordSelection::Prefix(None),
                None,
                None,
                f64::INFINITY,
            )
            .unwrap();
        assert!(
            matches!(outcome, VariationalEpoch::NonFinite),
            "{outcome:?}"
        );
        assert_eq!(predictive(&run, &parent, &dir), before);
        assert_eq!(run.usage().non_finite_rollbacks, 1);

        // Variational too: the report depends on the means and on `rho`.
        let mut sampled = started(VariationalMode::Variational, 8);
        let start = predictive(&sampled, &parent, &dir);
        let selection = RecordSelection::Prefix(None);
        let outcome = sampled
            .epoch(&parent, dir.path(), selection, None, None, f64::INFINITY)
            .unwrap();
        assert!(matches!(outcome, VariationalEpoch::NonFinite));
        assert_eq!(predictive(&sampled, &parent, &dir), start);

        let moved = |run: &mut VariationalRun| {
            proposed(epoch(run, &parent, &dir, None)).candidate.synapses[0].weight - 0.5
        };
        let full = moved(&mut started(VariationalMode::PointEstimate, 8));
        let halved = moved(&mut run);
        assert!(full.abs() > 1e-3, "{full}");
        assert!((halved / full - 0.5).abs() < 1e-9, "{halved} vs {full}");
    }

    #[test]
    fn settle_restores_a_rejected_epoch_and_keeps_an_accepted_one() {
        let parent = creature(LINEAR);
        let dir = line(16);
        for mode in [
            VariationalMode::Variational,
            VariationalMode::Jitter,
            VariationalMode::PointEstimate,
        ] {
            let mut run = started(mode, 16);
            let start = predictive(&run, &parent, &dir);
            let first = proposed(epoch(&mut run, &parent, &dir, None));
            assert_eq!(first.records, 16);
            run.settle(false);
            assert_eq!(predictive(&run, &parent, &dir), start, "{mode}");
            assert_eq!(run.usage().rejected_rollbacks, 1);
            let second = proposed(epoch(&mut run, &parent, &dir, None));
            assert_ne!(
                second.candidate.synapses[0].weight,
                first.candidate.synapses[0].weight
            );
            run.settle(true);
            let mut network = compile(&second.candidate).unwrap();
            let (mse, _) =
                crate::mse::compute_mse(&second.candidate, &mut network, dir.path(), None).unwrap();
            let kept = predictive(&run, &parent, &dir).mean_weight_mse;
            assert!((kept - mse).abs() < 1e-9, "{mode}: {kept} vs {mse}");
            assert!((start.mean_weight_mse - mse).abs() > 1e-6, "{mode}");
        }
    }

    #[test]
    fn a_point_estimate_ignores_the_noise_seed_and_holds_the_scales() {
        let parent = creature(LINEAR);
        let dir = line(16);
        let run_with = |mode, seed| {
            let p = VariationalPlan {
                mode,
                seed,
                ..plan()
            };
            let mut run = VariationalRun::new(&parent, &p).unwrap();
            run.set_likelihood(1.0, 16);
            let proposal = proposed(epoch(&mut run, &parent, &dir, None));
            (proposal, run)
        };
        let weight = |p: &EpochProposal| p.candidate.synapses[0].weight;
        let (first, run) = run_with(VariationalMode::PointEstimate, 11);
        let (second, _) = run_with(VariationalMode::PointEstimate, 12);
        assert_eq!(weight(&first).to_bits(), weight(&second).to_bits());
        assert_ne!(
            weight(&first).to_bits(),
            parent.synapses[0].weight.to_bits()
        );
        assert_ne!(
            weight(&run_with(VariationalMode::Variational, 11).0),
            weight(&run_with(VariationalMode::Variational, 12).0)
        );
        // One network per minibatch.
        assert_eq!(run.usage().gradient_passes, 16);
        assert_eq!(run.usage().optimiser_steps, 2);
        // The KL at the new mean with the initial scale, 0.02.
        let kl = crate::variational::posterior::gaussian_kl(weight(&first), 0.02, 0.5, 1.0);
        assert!((first.kl - kl).abs() < 1e-12, "{} vs {kl}", first.kl);
    }

    #[test]
    fn the_deadline_expires_or_truncates_an_epoch() {
        let parent = creature(LINEAR);
        let dir = line(16);
        let mut run = started(VariationalMode::Variational, 16);
        let start = predictive(&run, &parent, &dir);
        let expired = Deadline::with_clock(1, || 1);
        let outcome = epoch(&mut run, &parent, &dir, Some(&expired));
        assert!(matches!(outcome, VariationalEpoch::Expired));
        assert_eq!(predictive(&run, &parent, &dir), start);

        let reads = Cell::new(0u64);
        let later = Deadline::with_clock(11, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        // The 11th record expires: one full minibatch of 8 is kept.
        let p = proposed(epoch(&mut run, &parent, &dir, Some(&later)));
        assert_eq!((p.records, p.partial), (8, true));
        assert_eq!(run.usage().optimiser_steps, 1);
    }

    #[test]
    fn the_output_weights_shape_the_update() {
        // One trainable weight feeding two outputs through frozen links.
        let parent = creature(
            r#"{"input":1,"output":2,"forwardOnly":true,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o2","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":0.5},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0,"frozen":true},
                {"fromUUID":"h1","toUUID":"o2","weight":1.0,"frozen":true}]}"#,
        );
        // Residuals +2 and -1 at x = 1: unweighted the weight should rise,
        // weighted [1, 3] it should fall.
        let dir = corpus(&vec![vec![1.0, 2.5, -0.5]; 8]);
        for mode in [VariationalMode::Variational, VariationalMode::PointEstimate] {
            let step = |weights: Option<&[f32]>| {
                let p = VariationalPlan {
                    mode,
                    posterior_scale: 1e-6,
                    ..plan()
                };
                let mut run = VariationalRun::new(&parent, &p).unwrap();
                run.set_likelihood(1.0, 8);
                let selection = RecordSelection::Prefix(None);
                let outcome = run
                    .epoch(&parent, dir.path(), selection, weights, None, 1.0)
                    .unwrap();
                proposed(outcome).candidate.synapses[0].weight - 0.5
            };
            assert!(step(None) > 0.0, "{mode}");
            assert!(step(Some(&[1.0, 3.0])) < 0.0, "{mode}");
        }

        // Weighted [1, 2] the residuals cancel exactly.
        let p = VariationalPlan {
            mode: VariationalMode::PointEstimate,
            ..plan()
        };
        let mut run = VariationalRun::new(&parent, &p).unwrap();
        run.set_likelihood(1.0, 8);
        let selection = RecordSelection::Prefix(None);
        let outcome = run
            .epoch(&parent, dir.path(), selection, Some(&[1.0, 2.0]), None, 1.0)
            .unwrap();
        assert_eq!(proposed(outcome).candidate.synapses[0].weight, 0.5);
    }

    /// 4 synapses, 2 inputs and 2 neurons, all 4 weights trained.
    const SMALL: Footprint = Footprint {
        synapses: 4,
        neurons: 4,
        trainable: 4,
    };

    #[test]
    fn the_memory_estimate_is_the_documented_sum() {
        // 2 x (4 x 56) + 4 x (8 + 4) x 8 + 4 x (4 x 16 + 4 x 192).
        assert_eq!(SMALL.training(4), 448 + 384 + 3328);
        // Jitter: the state and one network.
        assert_eq!(SMALL.training(0), 448 + 832);
        assert_eq!(SMALL.predictive(16), 448 + 17 * 832);
    }

    #[test]
    fn drawn_samples_are_lowered_and_explicit_ones_refused() {
        let four = SMALL.training(4);
        assert_eq!(fit_samples(four, SMALL, 4, false), Ok(4));
        assert_eq!(fit_samples(four - 1, SMALL, 4, true), Ok(3));
        let limit = four - 1;
        assert_eq!(
            fit_samples(limit, SMALL, 4, false),
            Err(format!(
                "variational: estimated memory of {four} bytes exceeds the limit of {limit} bytes"
            ))
        );
        let none = SMALL.training(1) - 1;
        let err = fit_samples(none, SMALL, 4, true).unwrap_err();
        assert!(err.contains(&format!("limit of {none} bytes")), "{err}");
    }

    #[test]
    fn a_run_applies_its_memory_limit() {
        let parent = creature(LINEAR);
        // 1 synapse, 1 input, 1 neuron: state 112, 24 + 400 per sample.
        let drawn = VariationalPlan {
            samples: 4,
            samples_drawn: true,
            ..plan()
        };
        let run = VariationalRun::within(&parent, &drawn, 112 + 2 * 424).unwrap();
        assert_eq!(run.samples(), 2);
        assert_eq!(run.usage().estimated_peak_bytes, 960);
        assert_eq!(run.usage().memory_limit_bytes, 960);
        // Two draws and the mean network need 112 + 3 x 400.
        assert!(!run.predictive_fits(2));
        assert!(run.predictive_fits(1));
        let explicit = VariationalPlan {
            samples_drawn: false,
            ..drawn
        };
        // One network of 400, two of them at 24 more each: 112 + 4 x 424.
        assert_eq!(
            VariationalRun::within(&parent, &explicit, 960).err(),
            Some(
                "variational: estimated memory of 1808 bytes exceeds the limit of 960 bytes".into()
            )
        );
        let run = VariationalRun::new(&parent, &explicit).unwrap();
        assert_eq!(run.usage().memory_limit_bytes, 1 << 30);
    }

    #[test]
    fn the_sampled_loss_is_divided_by_the_output_count() {
        let parent = creature(
            r#"{"input":1,"output":2,"forwardOnly":true,
              "neurons":[
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o2","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"o1","weight":0.5},
                {"fromUUID":"input-0","toUUID":"o2","weight":0.5}]}"#,
        );
        // Residuals 2 and -1 at x = 1, weighted [1, 3]: (4 + 3) / 2.
        let dir = corpus(&vec![vec![1.0, 2.5, -0.5]; 8]);
        let p = VariationalPlan {
            mode: VariationalMode::PointEstimate,
            ..plan()
        };
        let mut run = VariationalRun::new(&parent, &p).unwrap();
        run.set_likelihood(1.0, 8);
        let selection = RecordSelection::Prefix(None);
        let outcome = run
            .epoch(&parent, dir.path(), selection, Some(&[1.0, 3.0]), None, 1.0)
            .unwrap();
        assert!((proposed(outcome).sampled_loss - 3.5).abs() < 1e-12);
    }
}
