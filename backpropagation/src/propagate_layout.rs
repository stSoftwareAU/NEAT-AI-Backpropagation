//! Build [`PropagateInput`] from a [`CreatureExport`] and fold reverse-topo
//! backprop into an export-indexed [`LearningSignal`].
//!
//! The reverse-topological loop itself lives in neat-core
//! ([`neat_core::propagate_topological_loop_with_roles`]), which also trains the
//! aggregate squashes (`IF` / `MINIMUM` / `MAXIMUM` / `MEAN`) through the links
//! that carried each record's activation (neat-core #929). This module is the
//! creature/training-data bridge (issue #2).

use crate::backprop::{BackpropConfig, LearningSignal};
use crate::cost::{TrainCost, TrainMeasure};
use crate::deadline::Deadline;
use crate::sampling::{RecordCursor, RecordSelection};
use neat_core::{
    CompiledNetwork, CreatureExport, NEURON_TYPE_CONSTANT, NEURON_TYPE_HIDDEN, NEURON_TYPE_INPUT,
    NEURON_TYPE_OUTPUT, NeuronInput, PropagateInput, PropagateOutcome, SquashType, StandardOutcome,
    SynapseInput, SynapseType, TrainingDataConfig, TrainingRecord, apply_get_range,
    parse_squash_name, parse_synapse_type, propagate_topological_loop_with_roles,
};
use rand::Rng;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

/// Topology caches reused across training records for one creature.
#[derive(Debug, Clone)]
pub struct PropagateLayout {
    /// Virtual inputs + export neurons.
    pub neuron_count: usize,
    /// `creature.input`.
    pub input_count: usize,
    /// `creature.output`.
    pub output_count: usize,
    /// Squash / type / range templates (activations filled per record).
    pub neuron_templates: Vec<NeuronTemplate>,
    /// Synapses in export order.
    pub synapse_templates: Vec<SynapseTemplate>,
    /// Inward adjacency starts (per propagate neuron index).
    pub inward_starts: Vec<u32>,
    /// Inward adjacency counts.
    pub inward_counts: Vec<u32>,
    /// Flat inward synapse indices (export synapse ids).
    pub inward_synapse_indices: Vec<u32>,
    /// Reverse topological order (non-input indices, outputs first for forward-only).
    pub reverse_topo_order: Vec<u32>,
    /// UUID → propagate neuron index.
    pub uuid_to_prop: HashMap<String, usize>,
    /// One role per export synapse, in export order: neat-core selects each
    /// aggregate's carrying links from these per record.
    pub synapse_roles: Vec<SynapseType>,
}

/// Static per-neuron fields (activation filled per record).
#[derive(Debug, Clone)]
pub struct NeuronTemplate {
    /// The creature's own squash discriminant. neat-core presents an aggregate
    /// squash as `IDENTITY` over its carrying links itself.
    pub squash_type: u8,
    /// Neuron category code.
    pub neuron_type: u8,
    /// Bias snapshot from the creature (inputs use 0).
    pub bias: f64,
    /// Range low for target clamping.
    pub range_low: f32,
    /// Range high for target clamping.
    pub range_high: f32,
}

/// Static per-synapse fields (weights filled per record from creature).
#[derive(Debug, Clone)]
pub struct SynapseTemplate {
    /// Source propagate index.
    pub from: u32,
    /// Destination propagate index.
    pub to: u32,
    /// Export weight.
    pub weight: f64,
}

/// Sparse selection flags for one accumulate pass.
#[derive(Debug, Clone)]
pub struct SparseSelection {
    /// Neurons that accumulate weight/bias updates (`updateNeeded`).
    pub update_needed: HashSet<usize>,
    /// Neurons that participate in error distribution (`propagateNeeded`).
    pub propagate_needed: HashSet<usize>,
}

impl PropagateLayout {
    /// Build layout caches from a creature export.
    pub fn from_creature(creature: &CreatureExport) -> Result<Self, String> {
        let input_count = creature.input;
        let output_count = creature.output;
        let neuron_count = input_count + creature.neurons.len();

        let mut uuid_to_prop: HashMap<String, usize> = HashMap::new();
        for i in 0..input_count {
            uuid_to_prop.insert(format!("input-{i}"), i);
        }
        for (i, n) in creature.neurons.iter().enumerate() {
            uuid_to_prop.insert(n.uuid.clone(), input_count + i);
        }

        let mut neuron_templates = Vec::with_capacity(neuron_count);
        for i in 0..input_count {
            let _ = i;
            let (lo, hi) = apply_get_range(SquashType::Identity);
            neuron_templates.push(NeuronTemplate {
                squash_type: SquashType::Identity as u8,
                neuron_type: NEURON_TYPE_INPUT,
                bias: 0.0,
                range_low: lo,
                range_high: hi,
            });
        }
        for n in &creature.neurons {
            let squash = match n.squash.as_deref() {
                None => SquashType::Identity,
                Some(name) => parse_squash_name(name).map_err(|e| e.to_string())?,
            };
            let (lo, hi) = apply_get_range(squash);
            let neuron_type = match n.neuron_type.as_str() {
                "output" => NEURON_TYPE_OUTPUT,
                "constant" => NEURON_TYPE_CONSTANT,
                _ => NEURON_TYPE_HIDDEN,
            };
            neuron_templates.push(NeuronTemplate {
                squash_type: squash as u8,
                neuron_type,
                bias: n.bias,
                range_low: lo,
                range_high: hi,
            });
        }

        let mut synapse_templates = Vec::with_capacity(creature.synapses.len());
        let mut synapse_roles = Vec::with_capacity(creature.synapses.len());
        for s in &creature.synapses {
            let from = *uuid_to_prop
                .get(&s.from_uuid)
                .ok_or_else(|| format!("unknown synapse from {}", s.from_uuid))?;
            let to = *uuid_to_prop
                .get(&s.to_uuid)
                .ok_or_else(|| format!("unknown synapse to {}", s.to_uuid))?;
            synapse_templates.push(SynapseTemplate {
                from: from as u32,
                to: to as u32,
                weight: s.weight,
            });
            synapse_roles.push(parse_synapse_type(s.synapse_type.as_deref()));
        }

        let mut inward_lists: Vec<Vec<u32>> = vec![Vec::new(); neuron_count];
        for (syn_idx, syn) in synapse_templates.iter().enumerate() {
            inward_lists[syn.to as usize].push(syn_idx as u32);
        }
        let mut inward_starts = Vec::with_capacity(neuron_count);
        let mut inward_counts = Vec::with_capacity(neuron_count);
        let mut inward_synapse_indices = Vec::new();
        for list in &inward_lists {
            inward_starts.push(inward_synapse_indices.len() as u32);
            inward_counts.push(list.len() as u32);
            inward_synapse_indices.extend_from_slice(list);
        }

        // Forward-only creatures keep export order ≈ activation order; reverse
        // non-input indices so outputs (at the end) are visited first.
        let reverse_topo_order: Vec<u32> = (input_count..neuron_count)
            .rev()
            .map(|i| i as u32)
            .collect();

        Ok(Self {
            neuron_count,
            input_count,
            output_count,
            neuron_templates,
            synapse_templates,
            inward_starts,
            inward_counts,
            inward_synapse_indices,
            reverse_topo_order,
            uuid_to_prop,
            synapse_roles,
        })
    }
}

/// Select sparse neurons with injectable RNG (TS `SparseConfig` / `chooseNeurons`).
///
/// When `sparse_ratio >= 1.0`, every hidden/output neuron is selected.
pub fn select_sparse(
    creature: &CreatureExport,
    layout: &PropagateLayout,
    config: &BackpropConfig,
    rng: &mut impl Rng,
) -> SparseSelection {
    let eligible: Vec<usize> = creature
        .neurons
        .iter()
        .enumerate()
        .filter(|(_, n)| n.neuron_type == "hidden" || n.neuron_type == "output")
        .map(|(i, _)| layout.input_count + i)
        .collect();

    let mut update_needed = HashSet::new();
    if config.sparse_ratio >= 1.0 - f64::EPSILON || eligible.is_empty() {
        update_needed.extend(eligible.iter().copied());
    } else {
        let target = ((eligible.len() as f64) * config.sparse_ratio.clamp(0.0, 1.0))
            .ceil()
            .max(1.0) as usize;
        let mut pool = eligible.clone();
        // Fisher–Yates with injected RNG.
        for i in (1..pool.len()).rev() {
            let j = rng.random_range(0..=i);
            pool.swap(i, j);
        }
        update_needed.extend(pool.into_iter().take(target));
    }

    // Paths-to-output: BFS forward from selected neurons along outgoing edges.
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    for syn in &layout.synapse_templates {
        outgoing
            .entry(syn.from as usize)
            .or_default()
            .push(syn.to as usize);
    }
    let mut propagate_needed = update_needed.clone();
    let mut queue: VecDeque<usize> = update_needed.iter().copied().collect();
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = outgoing.get(&cur) {
            for &n in nexts {
                if propagate_needed.insert(n) {
                    queue.push_back(n);
                }
            }
        }
    }

    SparseSelection {
        update_needed,
        propagate_needed,
    }
}

/// Per-neuron trace state gathered while accumulating (issue #78).
///
/// These are the NEAT-AI `NeuronState` fields that are *not* part of the
/// learning proposal — activation range, hint value and the raw bias / error
/// mass — so [`crate::trace`] can serialise a `CreatureTrace` without the
/// learning accumulators having to carry debugging state.
#[derive(Debug, Clone, Default)]
pub struct NeuronTraceStats {
    /// Records whose forward pass activated this neuron.
    pub records: u64,
    /// Sum of the per-record `totalBias` deltas.
    pub total_bias: f64,
    /// Sum of the per-record absolute error deltas.
    pub total_error_absolute: f64,
    /// Sum of the per-record activations.
    pub total_activation: f64,
    /// Largest activation seen (`0.0` when no record activated the neuron).
    pub maximum_activation: f64,
    /// Smallest activation seen (`0.0` when no record activated the neuron).
    pub minimum_activation: f64,
    /// Hint value of the last record.
    pub hint_value: f64,
}

impl NeuronTraceStats {
    /// Fold one record's activation and hint value into the range statistics.
    fn observe_activation(&mut self, activation: f64, hint_value: f64) {
        if self.records == 0 {
            self.maximum_activation = activation;
            self.minimum_activation = activation;
        } else {
            self.maximum_activation = self.maximum_activation.max(activation);
            self.minimum_activation = self.minimum_activation.min(activation);
        }
        self.records += 1;
        self.total_activation += activation;
        self.hint_value = hint_value;
    }

    /// Fold one record's standard backprop outcome into the mass statistics.
    fn accumulate_standard(&mut self, outcome: &StandardOutcome) {
        self.total_bias += f64::from(outcome.total_bias_delta);
        self.total_error_absolute += f64::from(outcome.total_error_absolute_delta);
    }
}

/// Result of one analyse-without-apply pass over training records.
#[derive(Debug, Clone)]
pub struct AccumulateReport {
    /// Per-neuron / per-synapse learning accumulators.
    pub learning: LearningSignal,
    /// Per-neuron trace state, indexed by `CreatureExport.neurons` position.
    pub neuron_traces: Vec<NeuronTraceStats>,
    /// Mean squared error of the forward pass (same records as learning).
    pub mse: f64,
    /// Number of records consumed.
    pub records: u64,
}

/// The `expected` values that make core's propagate loop seed weighted blame.
///
/// Core seeds output `i`'s blame as `expected_i − activation_i` and uses
/// `expected` for nothing else, so handing it
/// `activation_i + w_i · (target_i − activation_i)` seeds
/// `w_i · (target_i − activation_i)`: the gradient of the weighted MSE
/// ([`neat_core::weighted_mse_record`]), up to the constant factor every
/// output shares. A weight of exactly `1.0`, and `None`, pass the target
/// through untouched, so an unweighted output trains bit for bit as before.
///
/// `activations` are the output activations core will see for this record,
/// one per target; `weights`, when set, one per target.
pub fn weighted_expected(
    targets: &[f32],
    activations: &[f32],
    weights: Option<&[f32]>,
) -> Vec<f32> {
    let Some(weights) = weights else {
        return targets.to_vec();
    };
    targets
        .iter()
        .zip(activations)
        .zip(weights)
        .map(|((&target, &activation), &weight)| {
            if weight == 1.0 {
                target
            } else {
                activation + weight * (target - activation)
            }
        })
        .collect()
}

/// Outcome of [`accumulate_creature_learning_until`].
#[derive(Debug, Clone)]
pub enum Accumulation {
    /// Every selected record was read and accumulated.
    Complete(AccumulateReport),
    /// The deadline expired after at least one record. The report's `learning`,
    /// `mse` and `records` describe only those records.
    Partial(AccumulateReport),
    /// The deadline expired before any record, so there is no learning and no
    /// measurement.
    Expired,
}

/// Accumulate a full-creature [`LearningSignal`] over training records.
///
/// Analyse-without-apply: the creature and network weights are not mutated.
pub fn accumulate_creature_learning(
    creature: &CreatureExport,
    network: &mut CompiledNetwork,
    training_data: &Path,
    config: &BackpropConfig,
    max_records: Option<u64>,
    rng: &mut impl Rng,
) -> Result<LearningSignal, String> {
    Ok(accumulate_creature_learning_report(
        creature,
        network,
        training_data,
        config,
        max_records,
        rng,
    )?
    .learning)
}

/// Like [`accumulate_creature_learning`], plus forward-pass MSE and record count.
///
/// The per-record MSE reduction is [`neat_core::mse_record`] — this crate holds
/// no loss arithmetic of its own (issue #33). The record loop stays because the
/// same traced forward pass feeds the propagate step below it.
pub fn accumulate_creature_learning_report(
    creature: &CreatureExport,
    network: &mut CompiledNetwork,
    training_data: &Path,
    config: &BackpropConfig,
    max_records: Option<u64>,
    rng: &mut impl Rng,
) -> Result<AccumulateReport, String> {
    accumulate_creature_learning_selected(
        creature,
        network,
        training_data,
        config,
        RecordSelection::Prefix(max_records),
        rng,
    )
}

/// [`accumulate_creature_learning_report`] over an explicit [`RecordSelection`].
///
/// Passing the same selection here and to [`crate::mse::compute_mse_selected`]
/// is what keeps an epoch's accumulate and eval passes on the identical record
/// set, so an accept / rollback decision compares like with like (issue #77).
pub fn accumulate_creature_learning_selected(
    creature: &CreatureExport,
    network: &mut CompiledNetwork,
    training_data: &Path,
    config: &BackpropConfig,
    selection: RecordSelection<'_>,
    rng: &mut impl Rng,
) -> Result<AccumulateReport, String> {
    match accumulate_creature_learning_until(
        creature,
        network,
        training_data,
        config,
        selection,
        rng,
        None,
        None,
    )? {
        Accumulation::Complete(report) => Ok(report),
        Accumulation::Partial(_) | Accumulation::Expired => {
            Err("accumulate: deadline expired although no deadline was set".into())
        }
    }
}

/// [`accumulate_creature_learning_selected`] that checks a deadline between
/// records.
///
/// The clock is read after each record is read and before it is used. When the
/// deadline has expired, that record is discarded and the pass stops: the
/// result is [`Accumulation::Partial`] if at least one record was accumulated,
/// otherwise [`Accumulation::Expired`]. A selection that is drained is never an
/// expiry, so it is [`Accumulation::Complete`]. With `deadline` `None` no clock
/// is read.
///
/// `output_weights`, when set, weights each output's blame (see
/// [`weighted_expected`]) and the per-record MSE diagnostic
/// ([`neat_core::weighted_mse_record`]), so the gradient descends the same
/// weighted MSE the run is judged by. `None`, or every weight `1.0`, is the
/// unweighted pass, bit for bit. The weights must already have been checked
/// against the creature ([`TrainMeasure::check`]).
///
/// # Errors
/// `"no training records read"` when the selection yields no record and the
/// deadline did not interrupt the pass.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_creature_learning_until(
    creature: &CreatureExport,
    network: &mut CompiledNetwork,
    training_data: &Path,
    config: &BackpropConfig,
    selection: RecordSelection<'_>,
    rng: &mut impl Rng,
    deadline: Option<&Deadline<'_>>,
    output_weights: Option<&[f32]>,
) -> Result<Accumulation, String> {
    // The cost is irrelevant here: only the per-record squared error and the
    // blame are weighted.
    let measure = TrainMeasure::new(TrainCost::Mse, output_weights);
    let weights = measure.effective_weights();
    let layout = PropagateLayout::from_creature(creature)?;
    let sparse = select_sparse(creature, &layout, config, rng);
    let mut learning = LearningSignal::new(creature.neurons.len(), creature.synapses.len());
    let mut neuron_traces = vec![NeuronTraceStats::default(); creature.neurons.len()];

    let td_cfg = TrainingDataConfig::new(creature.input, creature.output);
    let mut cursor = RecordCursor::open(training_data, td_cfg, selection)?;
    // Reused across records — refilled in place, so the loop allocates once.
    let mut record = TrainingRecord {
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    let mut count = 0u64;
    let mut mse_sum = 0.0f64;

    let mut interrupted = false;
    while cursor.next_into(&mut record)? {
        if deadline.is_some_and(Deadline::expired) {
            interrupted = true;
            break;
        }
        let traced = network.activate_and_trace(&record.inputs, creature.output);
        // `traced` leads with `creature.output` activations, then activations,
        // hint values and aggregate trace data — only the leading slice is the
        // prediction. `record_mse` divides by that slice's length, so a
        // zero-output creature contributes core's documented `0.0` rather than
        // needing the old `max(1)` guard.
        mse_sum += measure.record_mse(&record.outputs, &traced[..creature.output]);
        count += 1;

        let mut neurons: Vec<NeuronInput> = Vec::with_capacity(layout.neuron_count);
        for (prop_idx, tmpl) in layout.neuron_templates.iter().enumerate() {
            let activation = network.activations().get(prop_idx).copied().unwrap_or(0.0);
            let hint = if prop_idx < layout.input_count {
                activation
            } else {
                let rel = prop_idx - layout.input_count;
                network
                    .hint_values()
                    .get(rel)
                    .copied()
                    .unwrap_or(activation)
            };
            // Trace state is the debugging half of the pass (issue #78): the
            // activation range every gene saw, kept whether or not a trace
            // store is configured so `train` never has to accumulate twice.
            if prop_idx >= layout.input_count
                && let Some(stats) = neuron_traces.get_mut(prop_idx - layout.input_count)
            {
                stats.observe_activation(f64::from(activation), f64::from(hint));
            }
            neurons.push(NeuronInput {
                squash_type: tmpl.squash_type,
                neuron_type: tmpl.neuron_type,
                propagate_needed: sparse.propagate_needed.contains(&prop_idx),
                update_needed: sparse.update_needed.contains(&prop_idx),
                hint_value: hint,
                range_low: tmpl.range_low,
                range_high: tmpl.range_high,
                adjusted_activation: activation,
                adjusted_bias: tmpl.bias as f32,
            });
        }

        let synapses: Vec<SynapseInput> = layout
            .synapse_templates
            .iter()
            .map(|s| SynapseInput {
                from: s.from,
                to: s.to,
                original_weight: s.weight as f32,
                adjusted_weight: s.weight as f32,
                is_self_loop: s.from == s.to,
            })
            .collect();

        // Core seeds each output's blame from exactly the activation it is
        // handed here: the last `output_count` neurons.
        let output_activations: Vec<f32> = neurons
            [neurons.len().saturating_sub(layout.output_count)..]
            .iter()
            .map(|n| n.adjusted_activation)
            .collect();
        let expected = weighted_expected(&record.outputs, &output_activations, weights);
        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &layout.inward_starts,
            inward_counts: &layout.inward_counts,
            inward_synapse_indices: &layout.inward_synapse_indices,
            reverse_topo_order: &layout.reverse_topo_order,
            expected: &expected,
            input_count: layout.input_count as u32,
            output_count: layout.output_count as u32,
            plank_constant: config.plank_constant as f32,
            normalise_gradients: config.normalise_gradients,
        };

        let (output, _) = propagate_topological_loop_with_roles(&input, &layout.synapse_roles)
            .map_err(|e| format!("backprop refused training record {count}: {e}"))?;
        learning.accumulate_propagate_output(&output, layout.input_count);
        for (prop_idx, outcome) in output.neurons.iter().enumerate().skip(layout.input_count) {
            if let PropagateOutcome::Standard(standard) = outcome
                && let Some(stats) = neuron_traces.get_mut(prop_idx - layout.input_count)
            {
                stats.accumulate_standard(standard);
            }
        }
    }

    if count == 0 {
        if interrupted {
            return Ok(Accumulation::Expired);
        }
        return Err("no training records read".into());
    }
    let report = AccumulateReport {
        learning,
        neuron_traces,
        mse: mse_sum / count as f64,
        records: count,
    };
    Ok(if interrupted {
        Accumulation::Partial(report)
    } else {
        Accumulation::Complete(report)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backprop::{apply_learnings, calculate_learning_rate};
    use neat_core::{compile_creature, parse_creature_json};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::cell::Cell;
    use std::io::Write;
    use tempfile::tempdir;

    const TINY_CHAIN: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Two hidden branches (`h1` value 1, `h2` value 2) feeding an aggregate
    /// output. `{SQUASH}` is substituted per test.
    const AGGREGATE_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"{SQUASH}"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0},
        {"fromUUID":"h2","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Condition / positive / negative branches feeding an `IF` output.
    const IF_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"cond","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"pos","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"neg","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IF"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"cond","weight":1.0},
        {"fromUUID":"input-0","toUUID":"pos","weight":2.0},
        {"fromUUID":"input-0","toUUID":"neg","weight":3.0},
        {"fromUUID":"cond","toUUID":"o1","weight":1.0,"type":"condition"},
        {"fromUUID":"pos","toUUID":"o1","weight":1.0,"type":"positive"},
        {"fromUUID":"neg","toUUID":"o1","weight":1.0,"type":"negative"}
      ]
    }"#;

    fn write_records(dir: &Path, pairs: &[(f32, f32)]) {
        let mut f = std::fs::File::create(dir.join("0.bin")).unwrap();
        for &(x, y) in pairs {
            f.write_all(&x.to_le_bytes()).unwrap();
            f.write_all(&y.to_le_bytes()).unwrap();
        }
    }

    /// Accumulate one record of learning for `json` against `input → target`.
    fn learn_one(json: &str, input: f32, target: f32) -> (CreatureExport, LearningSignal) {
        let dir = tempdir().unwrap();
        write_records(dir.path(), &[(input, target)]);
        let creature = parse_creature_json(json).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(7);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        (creature, learning)
    }

    fn bias_count(creature: &CreatureExport, learning: &LearningSignal, uuid: &str) -> f64 {
        let idx = creature
            .neurons
            .iter()
            .position(|n| n.uuid == uuid)
            .expect("neuron");
        learning.biases[idx].count
    }

    fn weight_count(creature: &CreatureExport, learning: &LearningSignal, from: &str) -> f64 {
        let idx = creature
            .synapses
            .iter()
            .position(|s| s.from_uuid == from && s.to_uuid == "o1")
            .expect("synapse");
        learning.weights[idx].count
    }

    /// Every aggregate kind around standard neurons, two inputs, records that
    /// flip the `IF` branch and the `MINIMUM` / `MAXIMUM` winners.
    const MIXED_AGGREGATES: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 2,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"c","bias":0.05,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"p","bias":-0.1,"squash":"TANH"},
        {"type":"hidden","uuid":"n","bias":0.2,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"iff","bias":0.0,"squash":"IF"},
        {"type":"hidden","uuid":"mn","bias":0.15,"squash":"MINIMUM"},
        {"type":"hidden","uuid":"mx","bias":-0.05,"squash":"MAXIMUM"},
        {"type":"hidden","uuid":"me","bias":0.0,"squash":"MEAN"},
        {"type":"output","uuid":"o1","bias":0.1,"squash":"TANH"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"input-1","toUUID":"p","weight":0.7},
        {"fromUUID":"input-0","toUUID":"p","weight":0.2},
        {"fromUUID":"input-1","toUUID":"n","weight":-1.3},
        {"fromUUID":"c","toUUID":"iff","weight":1.1,"type":"condition"},
        {"fromUUID":"p","toUUID":"iff","weight":0.8,"type":"positive"},
        {"fromUUID":"n","toUUID":"iff","weight":0.6,"type":"negative"},
        {"fromUUID":"input-1","toUUID":"iff","weight":0.35},
        {"fromUUID":"p","toUUID":"mn","weight":1.2},
        {"fromUUID":"n","toUUID":"mn","weight":0.9},
        {"fromUUID":"input-0","toUUID":"mn","weight":0.5},
        {"fromUUID":"p","toUUID":"mx","weight":-0.7},
        {"fromUUID":"n","toUUID":"mx","weight":0.45},
        {"fromUUID":"c","toUUID":"mx","weight":0.25},
        {"fromUUID":"iff","toUUID":"me","weight":0.6},
        {"fromUUID":"mn","toUUID":"me","weight":-0.8},
        {"fromUUID":"me","toUUID":"o1","weight":0.9},
        {"fromUUID":"mx","toUUID":"o1","weight":-0.4},
        {"fromUUID":"c","toUUID":"o1","weight":0.3}
      ]
    }"#;

    /// The learning signal `MIXED_AGGREGATES` accumulated over its six records
    /// with the pre-#929 trainer (aggregates linearised in this crate before
    /// the loop), printed with `{:?}`. Moving the selection into neat-core
    /// must not change it: every count and flag matches exactly, and every
    /// number within float rounding (see [`assert_debug_close`]).
    const MIXED_AGGREGATES_SIGNAL: &str = "LearningSignal { biases: [BiasSignal { count: 6.0, total_adjusted_bias: -13.571812763810158, no_change: false }, BiasSignal { count: 5.0, total_adjusted_bias: -1.1187030673027039, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 0.09490969777107239, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.618896558880806, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 1.46538907289505, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.8053874485194683, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -2.4605325367301702, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.0725177600979805, no_change: false }], weights: [WeightSignal { count: 6.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.8000000268220901, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -10.216597318649292, total_negative_adjusted_value: -2.0552157908678055 }, WeightSignal { count: 5.0, total_positive_activation: 2.5, total_negative_activation: 1.199999988079071, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: 1.362530767917633, total_negative_adjusted_value: -0.8360134810209274 }, WeightSignal { count: 5.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.600000023841858, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -0.014098882675170898, total_negative_adjusted_value: -0.30652058124542236 }, WeightSignal { count: 6.0, total_positive_activation: 3.600000023841858, total_negative_activation: 1.199999988079071, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -3.7275190353393555, total_negative_adjusted_value: -0.49757125973701477 }, WeightSignal { count: 0.0, total_positive_activation: 0.0, total_negative_activation: 0.0, count_positive: 0.0, count_negative: 0.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 1.2959522306919098, total_negative_activation: 0.5716699957847595, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 0.8259871900081635, total_negative_adjusted_value: -0.45721134543418884 }, WeightSignal { count: 3.0, total_positive_activation: 0.5900000333786011, total_negative_activation: 1.6799998879432678, count_positive: 1.0, count_negative: 2.0, total_positive_adjusted_value: 0.35970988869667053, total_negative_adjusted_value: -0.8158911168575287 }, WeightSignal { count: 3.0, total_positive_activation: 2.0, total_negative_activation: 0.8999999761581421, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 0.09362562000751495, total_negative_adjusted_value: -0.3146909773349762 }, WeightSignal { count: 2.0, total_positive_activation: 0.0, total_negative_activation: 0.9769912958145142, count_positive: 0.0, count_negative: 2.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -1.1764130890369415 }, WeightSignal { count: 3.0, total_positive_activation: 0.0, total_negative_activation: 3.4299997687339783, count_positive: 0.0, count_negative: 3.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -2.5179302096366882 }, WeightSignal { count: 1.0, total_positive_activation: 0.0, total_negative_activation: 1.0, count_positive: 0.0, count_negative: 1.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -0.4996568560600281 }, WeightSignal { count: 2.0, total_positive_activation: 0.049958374351263046, total_negative_activation: 0.40532130002975464, count_positive: 1.0, count_negative: 1.0, total_positive_adjusted_value: -0.03292738273739815, total_negative_adjusted_value: 0.269900381565094 }, WeightSignal { count: 1.0, total_positive_activation: 1.3700000047683716, total_negative_activation: 0.0, count_positive: 1.0, count_negative: 0.0, total_positive_adjusted_value: -0.3136894106864929, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 3.0999999046325684, total_negative_activation: 0.15000000596046448, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 1.4162710309028625, total_negative_adjusted_value: -0.2421880066394806 }, WeightSignal { count: 6.0, total_positive_activation: 2.0907617807388306, total_negative_activation: 1.7803359925746918, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: 0.767593652009964, total_negative_adjusted_value: -0.9526760876178741 }, WeightSignal { count: 6.0, total_positive_activation: 0.0, total_negative_activation: 3.8593893349170685, count_positive: 0.0, count_negative: 6.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 2.6352002322673798 }, WeightSignal { count: 6.0, total_positive_activation: 1.6541826650500298, total_negative_activation: 0.017299175262451172, count_positive: 5.0, count_negative: 1.0, total_positive_adjusted_value: 0.7471332028508186, total_negative_adjusted_value: -0.015222295187413692 }, WeightSignal { count: 6.0, total_positive_activation: 1.4752248227596283, total_negative_activation: 0.17247086763381958, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -0.46899281442165375, total_negative_adjusted_value: 0.15004616230726242 }, WeightSignal { count: 6.0, total_positive_activation: 3.549999922513962, total_negative_activation: 1.6500000059604645, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -3.7895047664642334, total_negative_adjusted_value: -0.3259391039609909 }] }";

    #[test]
    fn aggregates_train_exactly_as_they_did_when_linearised_in_this_crate() {
        let dir = tempdir().unwrap();
        let records: [([f32; 2], f32); 6] = [
            ([1.0, 0.5], 0.3),
            ([-1.0, 0.5], -0.2),
            ([0.4, -0.9], 0.6),
            ([-0.6, -0.3], 0.1),
            ([2.0, 1.5], -0.5),
            ([-0.2, 1.1], 0.8),
        ];
        let mut f = std::fs::File::create(dir.path().join("0.bin")).unwrap();
        for (inputs, output) in records {
            for x in inputs {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
            f.write_all(&output.to_le_bytes()).unwrap();
        }
        drop(f);
        let creature = parse_creature_json(MIXED_AGGREGATES).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &BackpropConfig::default(),
            Some(6),
            &mut rng,
        )
        .unwrap();
        let printed = format!("{learning:?}");
        assert_debug_close(&printed, MIXED_AGGREGATES_SIGNAL);
    }

    /// Split a `{:?}` dump into its text with every number replaced by `#`,
    /// and the numbers in order.
    fn split_numbers(dump: &str) -> (String, Vec<f64>) {
        let mut skeleton = String::new();
        let mut numbers = Vec::new();
        let mut chars = dump.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let starts_number = c.is_ascii_digit()
                || (c == '-' && chars.peek().is_some_and(|(_, n)| n.is_ascii_digit()));
            if !starts_number {
                skeleton.push(c);
                continue;
            }
            let mut end = start + c.len_utf8();
            while let Some(&(i, n)) = chars.peek() {
                if !(n.is_ascii_digit() || matches!(n, '.' | 'e' | 'E' | '-' | '+')) {
                    break;
                }
                end = i + n.len_utf8();
                chars.next();
            }
            numbers.push(dump[start..end].parse().expect("a number in the dump"));
            skeleton.push('#');
        }
        (skeleton, numbers)
    }

    /// The two `{:?}` dumps have the same shape and the same numbers within
    /// float rounding.
    ///
    /// The signal runs through TANH, whose `f32` result can differ in its
    /// last bit between platforms' maths libraries, so a bit-exact golden
    /// passes on one machine and fails on another. A real change to how
    /// aggregates are trained moves these sums far more than 1e-5.
    fn assert_debug_close(actual: &str, expected: &str) {
        let (actual_shape, actual_numbers) = split_numbers(actual);
        let (expected_shape, expected_numbers) = split_numbers(expected);
        assert_eq!(actual_shape, expected_shape, "the dumps differ in shape");
        assert_eq!(actual_numbers.len(), expected_numbers.len());
        for (index, (a, e)) in actual_numbers.iter().zip(&expected_numbers).enumerate() {
            let tolerance = 1e-6 + 1e-5 * a.abs().max(e.abs());
            assert!(
                (a - e).abs() <= tolerance,
                "number {index} differs: {a} vs {e}\nactual: {actual}"
            );
        }
    }

    #[test]
    fn assert_debug_close_tells_rounding_from_a_real_change() {
        let golden = "S { count: 6.0, total: -13.571812763810158, flag: false }";
        assert_debug_close(
            "S { count: 6.0, total: -13.571820393204689, flag: false }",
            golden,
        );
        for changed in [
            "S { count: 6.0, total: -13.58, flag: false }",
            "S { count: 5.0, total: -13.571812763810158, flag: false }",
            "S { count: 6.0, total: -13.571812763810158, flag: true }",
            "S { count: 6.0, total: 1e-3, flag: false }",
        ] {
            let caught = std::panic::catch_unwind(|| assert_debug_close(changed, golden));
            assert!(caught.is_err(), "{changed} passed as rounding");
        }
    }

    #[test]
    fn minimum_output_propagates_blame_to_the_winning_branch() {
        // o1 = min(h1=1, h2=2) = 1; target 2 ⇒ error 1 routed through h1.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MINIMUM"), 1.0, 2.0);
        assert!(
            bias_count(&creature, &learning, "o1") > 0.0,
            "aggregate output must accumulate a bias signal"
        );
        assert!(
            bias_count(&creature, &learning, "h1") > 0.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(
            bias_count(&creature, &learning, "h2"),
            0.0,
            "the losing branch must not receive blame"
        );
        assert!(weight_count(&creature, &learning, "h1") > 0.0);
        assert_eq!(weight_count(&creature, &learning, "h2"), 0.0);
    }

    #[test]
    fn maximum_output_propagates_blame_to_the_winning_branch() {
        // o1 = max(h1=1, h2=2) = 2; target 3 ⇒ error 1 routed through h2.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MAXIMUM"), 1.0, 3.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "h2") > 0.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn if_output_propagates_blame_to_the_taken_branch_only() {
        // cond = 1 > 0 ⇒ positive branch (pos=2) is taken; target 4 ⇒ error 2.
        let (creature, learning) = learn_one(IF_OUTPUT, 1.0, 4.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "pos") > 0.0,
            "the taken branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "neg"), 0.0);
        assert_eq!(
            bias_count(&creature, &learning, "cond"),
            0.0,
            "condition links gate the branch, they do not carry its error"
        );
    }

    #[test]
    fn if_output_propagates_blame_to_the_negative_branch_when_the_condition_is_not_positive() {
        // input -1 ⇒ cond = -1, so the negative branch (neg = -3) is taken;
        // target 0 ⇒ error 3.
        let (creature, learning) = learn_one(IF_OUTPUT, -1.0, 0.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "neg") > 0.0,
            "the taken negative branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "pos"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "cond"), 0.0);
        assert!(weight_count(&creature, &learning, "neg") > 0.0);
        assert_eq!(weight_count(&creature, &learning, "pos"), 0.0);
    }

    #[test]
    fn an_aggregate_fed_by_an_aggregate_routes_blame_down_the_winning_path() {
        // h1 = 1 and h2 = 2 feed both a MINIMUM (m = 1) and a MAXIMUM (x = 2);
        // o1 = max(m, x) = 2 picks the MAXIMUM, which picks h2. Only that path
        // may train.
        const NESTED: &str = r#"{
          "semanticVersion": "4.0.0",
          "forwardOnly": true,
          "input": 1,
          "output": 1,
          "neurons": [
            {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"m","bias":0.0,"squash":"MINIMUM"},
            {"type":"hidden","uuid":"x","bias":0.0,"squash":"MAXIMUM"},
            {"type":"output","uuid":"o1","bias":0.0,"squash":"MAXIMUM"}
          ],
          "synapses": [
            {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
            {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
            {"fromUUID":"h1","toUUID":"m","weight":1.0},
            {"fromUUID":"h2","toUUID":"m","weight":1.0},
            {"fromUUID":"h1","toUUID":"x","weight":1.0},
            {"fromUUID":"h2","toUUID":"x","weight":1.0},
            {"fromUUID":"m","toUUID":"o1","weight":1.0},
            {"fromUUID":"x","toUUID":"o1","weight":1.0}
          ]
        }"#;
        let (creature, learning) = learn_one(NESTED, 1.0, 3.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(bias_count(&creature, &learning, "x") > 0.0);
        assert!(bias_count(&creature, &learning, "h2") > 0.0);
        assert_eq!(bias_count(&creature, &learning, "m"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn mean_output_propagates_blame_to_every_branch() {
        // o1 = mean(h1=1, h2=2) = 1.5; target 3 ⇒ both branches carry blame.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MEAN"), 1.0, 3.0);
        assert!(
            bias_count(&creature, &learning, "o1") > 0.0,
            "MEAN output must accumulate a bias signal"
        );
        assert!(bias_count(&creature, &learning, "h1") > 0.0);
        assert!(bias_count(&creature, &learning, "h2") > 0.0);
        assert!(weight_count(&creature, &learning, "h1") > 0.0);
        assert!(weight_count(&creature, &learning, "h2") > 0.0);
    }

    #[test]
    fn hidden_neuron_receives_propagated_blame() {
        let dir = tempdir().unwrap();
        // activation path: input=1 → h1=1 → o1=1; target=2 ⇒ error at output.
        write_records(dir.path(), &[(1.0, 2.0)]);
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(1);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        // export index 0 = h1, 1 = o1
        assert!(
            learning.biases[0].count > 0.0,
            "hidden must receive propagated bias signal"
        );
        assert!(
            learning.biases[1].count > 0.0,
            "output must accumulate bias signal"
        );
        assert!(learning.weights.iter().any(|w| w.count > 0.0));
    }

    #[test]
    fn sparse_ratio_one_selects_all_eligible() {
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(2);
        let sparse = select_sparse(&creature, &layout, &cfg, &mut rng);
        assert!(sparse.update_needed.contains(&1)); // h1
        assert!(sparse.update_needed.contains(&2)); // o1
        assert!(!sparse.update_needed.contains(&0)); // input
    }

    #[test]
    fn apply_from_accumulated_signal_moves_output_bias() {
        let dir = tempdir().unwrap();
        write_records(dir.path(), &[(1.0, 2.0)]);
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(3);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        let lr = calculate_learning_rate(&cfg, 0, None);
        let applied = apply_learnings(&creature, &learning, &cfg, lr);
        assert_ne!(applied.neurons[1].bias, creature.neurons[1].bias);
    }

    /// Six records `(i, i + 1)` for the deadline tests.
    fn six_record_dir() -> tempfile::TempDir {
        let dir = tempdir().unwrap();
        let pairs: Vec<(f32, f32)> = (1..=6).map(|i| (i as f32, i as f32 + 1.0)).collect();
        write_records(dir.path(), &pairs);
        dir
    }

    #[test]
    fn expiry_on_the_first_check_yields_expired() {
        let dir = six_record_dir();
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(1, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = accumulate_creature_learning_until(
            &creature,
            &mut network,
            dir.path(),
            &BackpropConfig::default(),
            RecordSelection::Prefix(None),
            &mut rng,
            Some(&deadline),
            None,
        )
        .unwrap();
        assert!(matches!(outcome, Accumulation::Expired), "{outcome:?}");
        assert_eq!(reads.get(), 1);
    }

    #[test]
    fn expiry_on_the_fourth_check_keeps_the_first_three_records() {
        let dir = six_record_dir();
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let cfg = BackpropConfig::default();
        let mut network = compile_creature(&creature).unwrap();
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(4, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = accumulate_creature_learning_until(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            RecordSelection::Prefix(None),
            &mut rng,
            Some(&deadline),
            None,
        )
        .unwrap();
        assert_eq!(reads.get(), 4, "one check per record until expiry");
        let Accumulation::Partial(report) = outcome else {
            panic!("expected Partial, got {outcome:?}");
        };
        assert_eq!(report.records, 3);

        let mut reference_network = compile_creature(&creature).unwrap();
        let mut reference_rng = StdRng::seed_from_u64(7);
        let reference = accumulate_creature_learning(
            &creature,
            &mut reference_network,
            dir.path(),
            &cfg,
            Some(3),
            &mut reference_rng,
        )
        .unwrap();
        assert_eq!(
            format!("{:?}", report.learning),
            format!("{reference:?}"),
            "partial learning must equal the three-record capped pass"
        );
    }

    #[test]
    fn a_never_expiring_deadline_completes_like_the_selected_pass() {
        let dir = six_record_dir();
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let cfg = BackpropConfig::default();
        let mut network = compile_creature(&creature).unwrap();
        let never = Deadline::with_clock(u64::MAX, || 0);
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = accumulate_creature_learning_until(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            RecordSelection::Prefix(None),
            &mut rng,
            Some(&never),
            None,
        )
        .unwrap();
        let Accumulation::Complete(report) = outcome else {
            panic!("expected Complete, got {outcome:?}");
        };

        let mut reference_network = compile_creature(&creature).unwrap();
        let mut reference_rng = StdRng::seed_from_u64(7);
        let reference = accumulate_creature_learning_selected(
            &creature,
            &mut reference_network,
            dir.path(),
            &cfg,
            RecordSelection::Prefix(None),
            &mut reference_rng,
        )
        .unwrap();
        assert_eq!(report.records, reference.records);
        assert_eq!(report.mse, reference.mse);
        assert_eq!(
            format!("{:?}", report.learning),
            format!("{:?}", reference.learning)
        );
    }

    /// A drained selection is never an expiry: the clock is not read after the
    /// last record, so a deadline that would expire later still completes.
    #[test]
    fn a_drained_selection_is_complete_even_after_the_deadline_passes() {
        let dir = six_record_dir();
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let reads = Cell::new(0u64);
        let deadline = Deadline::with_clock(7, || {
            reads.set(reads.get() + 1);
            reads.get()
        });
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = accumulate_creature_learning_until(
            &creature,
            &mut network,
            dir.path(),
            &BackpropConfig::default(),
            RecordSelection::Prefix(None),
            &mut rng,
            Some(&deadline),
            None,
        )
        .unwrap();
        assert_eq!(reads.get(), 6);
        let Accumulation::Complete(report) = outcome else {
            panic!("expected Complete, got {outcome:?}");
        };
        assert_eq!(report.records, 6);
    }

    /// Weighted blame: core seeds `expected − activation`, so the helper's
    /// `expected` must leave exactly `w · (target − activation)` behind.
    #[test]
    fn weighted_expected_seeds_weighted_blame() {
        let targets = [2.0f32, -1.0, 0.25];
        let activations = [0.5f32, 1.0, 0.25];
        let weights = [4.0f32, 0.5, 3.0];
        let expected = weighted_expected(&targets, &activations, Some(&weights));
        for i in 0..3 {
            let blame = expected[i] - activations[i];
            let want = weights[i] * (targets[i] - activations[i]);
            assert!(
                (blame - want).abs() <= 1e-6,
                "output {i}: blame {blame}, want {want}"
            );
        }
    }

    #[test]
    fn unit_or_absent_weights_leave_expected_as_the_targets() {
        let targets = [1.0e8f32, -3.7, 0.1];
        let activations = [0.1f32, 2.2, -5.0];
        assert_eq!(weighted_expected(&targets, &activations, None), targets);
        assert_eq!(
            weighted_expected(&targets, &activations, Some(&[1.0, 1.0, 1.0])),
            targets,
            "a unit weight must pass the target through bit for bit"
        );
        // Only the weighted output moves.
        let expected = weighted_expected(&targets, &activations, Some(&[1.0, 2.0, 1.0]));
        assert_eq!(expected[0], targets[0]);
        assert_eq!(expected[2], targets[2]);
        assert_ne!(expected[1], targets[1]);
    }

    /// Two IDENTITY outputs fed straight from two inputs.
    const TWO_OUTPUTS: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 2,
      "output": 2,
      "neurons": [
        {"type":"output","uuid":"o0","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"o0","weight":1.0},
        {"fromUUID":"input-1","toUUID":"o1","weight":1.0}
      ]
    }"#;

    fn accumulate_two_outputs(weights: Option<&[f32]>) -> AccumulateReport {
        let dir = tempdir().unwrap();
        let mut file = std::fs::File::create(dir.path().join("0.bin")).unwrap();
        // inputs (1, 2), targets (3, 1): errors 2 and −1.
        for value in [1.0f32, 2.0, 3.0, 1.0] {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        drop(file);
        let creature = parse_creature_json(TWO_OUTPUTS).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = accumulate_creature_learning_until(
            &creature,
            &mut network,
            dir.path(),
            &BackpropConfig::default(),
            RecordSelection::Prefix(None),
            &mut rng,
            None,
            weights,
        )
        .unwrap();
        let Accumulation::Complete(report) = outcome else {
            panic!("expected Complete, got {outcome:?}");
        };
        report
    }

    #[test]
    fn unit_weights_accumulate_exactly_as_no_weights() {
        let plain = accumulate_two_outputs(None);
        let unit = accumulate_two_outputs(Some(&[1.0, 1.0]));
        assert_eq!(plain.mse.to_bits(), unit.mse.to_bits());
        assert_eq!(
            format!("{:?}", plain.learning),
            format!("{:?}", unit.learning)
        );
    }

    #[test]
    fn weights_scale_the_blame_and_the_reported_error() {
        let plain = accumulate_two_outputs(None);
        let weighted = accumulate_two_outputs(Some(&[3.0, 1.0]));
        // (2² + 1²) / 2 unweighted; (3·2² + 1²) / 2 weighted.
        assert_eq!(plain.mse, 2.5);
        assert_eq!(weighted.mse, 6.5);
        // Output 0's bias blame triples; output 1's is untouched.
        let o0_plain = plain.learning.biases[0].total_adjusted_bias;
        let o0_weighted = weighted.learning.biases[0].total_adjusted_bias;
        assert!(
            (o0_weighted - 3.0 * o0_plain).abs() < 1e-6 * o0_plain.abs().max(1.0),
            "o0 bias blame {o0_weighted} is not 3 × {o0_plain}"
        );
        assert_eq!(
            format!("{:?}", plain.learning.biases[1]),
            format!("{:?}", weighted.learning.biases[1])
        );
    }
}
