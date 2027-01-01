//! Fold reverse-topological backprop over the training data into an
//! export-indexed [`LearningSignal`].
//!
//! The topology caches, sparse selection and per-record propagation come from
//! [`neat_core::propagate_layout`]. This module adds the training-data scan,
//! the deadline, output weights and the trace state.

use crate::backprop::{BackpropConfig, LearningSignal};
use crate::cost::{TrainCost, TrainMeasure};
use crate::deadline::Deadline;
use crate::sampling::{RecordCursor, RecordSelection};
use neat_core::propagate_layout::{PropagateLayout, select_sparse};
use neat_core::{
    CompiledNetwork, CreatureExport, PropagateOutcome, StandardOutcome, TrainingDataConfig,
    TrainingRecord,
};
use rand::{Rng, RngExt};
use std::path::Path;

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
    let sparse = select_sparse(creature, &layout, config, |i| rng.random_range(0..=i));
    let synapses = layout.synapse_inputs();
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

        let neurons = layout.neuron_inputs(&sparse, network);
        // Trace state is the debugging half of the pass (issue #78): the
        // activation range every gene saw, kept whether or not a trace
        // store is configured so `train` never has to accumulate twice.
        for (stats, neuron) in neuron_traces.iter_mut().zip(&neurons[layout.input_count..]) {
            stats.observe_activation(
                f64::from(neuron.adjusted_activation),
                f64::from(neuron.hint_value),
            );
        }

        // Core seeds each output's blame from exactly the activation it is
        // handed here: the last `output_count` neurons.
        let output_activations: Vec<f32> = neurons
            [neurons.len().saturating_sub(layout.output_count)..]
            .iter()
            .map(|n| n.adjusted_activation)
            .collect();
        let expected = weighted_expected(&record.outputs, &output_activations, weights);
        let output = layout
            .propagate(&neurons, &synapses, &expected, config)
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

    fn write_records(dir: &Path, pairs: &[(f32, f32)]) {
        let mut f = std::fs::File::create(dir.join("0.bin")).unwrap();
        for &(x, y) in pairs {
            f.write_all(&x.to_le_bytes()).unwrap();
            f.write_all(&y.to_le_bytes()).unwrap();
        }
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
