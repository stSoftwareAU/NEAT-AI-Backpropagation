//! Experimental standalone backpropagation trainer for production NEAT-AI creatures.
//!
//! The reverse-topological loop lives in `neat-core`. This crate ports the
//! Lamarck / TypeScript configuration and apply surface, then adds a
//! `trainDir`-style epoch loop and a production parity dump.

#![warn(missing_docs)]

pub mod acceptance;
pub mod backprop;
pub mod blocks;
pub mod blockwise;
pub mod compare;
pub mod cost;
pub mod creature_io;
pub mod deadline;
pub mod ffi;
pub mod gene_facets;
pub mod gradient_check;
pub mod ladder;
pub mod mse;
pub mod propagate_layout;
pub mod sampling;
pub mod scorer;
pub mod sweep;
pub mod tags;
pub mod targets;
pub mod trace;
pub mod train;
pub mod trust_region;
pub mod validate;

pub use backprop::{
    ApplyDeltaCounts, ApplyOptions, BackpropConfig, BiasSignal, FLOAT_ABS_TOL, FLOAT_REL_TOL,
    LearningRateStrategy, LearningSignal, WeightSignal, apply_learnings, apply_learnings_with,
    calculate_learning_rate, count_apply_deltas, nearly_equal,
};
pub use blocks::{
    BlockGraph, BlockPlan, BlockPlanOutcome, BlockStrategy, GeneBlock, ProposalMagnitudes,
    plan_blocks, proposal_magnitudes,
};
pub use blockwise::{
    BlockCandidateRecord, BlockSynapseRef, BlocksRequest, BlocksSummary, run_blocks,
};
pub use compare::{
    CompareDiffReport, CompareDump, NeuronCompare, SynapseCompare, build_compare_dump,
    diff_compare_dumps,
};
pub use cost::{OUTPUT_WEIGHTS_COSTS, TrainCost, TrainMeasure};
pub use creature_io::{
    FORWARD_ONLY_REQUIRED, ObservationWidth, check_observation_width, load_forward_only_creature,
    parse_forward_only_creature,
};
pub use deadline::{Deadline, TimeoutPhase, system_epoch_ms};
pub use ffi::{
    AbiAcceptanceMode, AbiLearningRateStrategy, NEAT_BACKPROP_ABI_VERSION,
    NEAT_BACKPROP_ERR_INVALID_ARGUMENT, NEAT_BACKPROP_ERR_PANIC, NEAT_BACKPROP_ERR_TRAIN_FAILED,
    NEAT_BACKPROP_OK, NeatBackpropBuffer, TrainAbiRequest, TrainAbiResponse,
    neat_backprop_abi_version, neat_backprop_buffer_free, neat_backprop_train,
    neat_backprop_version, train_from_json,
};
pub use gene_facets::{
    CreatureTopology, FacetRow, FacetStats, GeneAttributes, aggregate_facets, attributes_for,
    rank_facets,
};
pub use gradient_check::{
    ClassStats, CreatureFingerprint, GRADIENT_CHECK_SCHEMA, GeneClass, GeneProbeRow,
    GradientCheckRequest, GradientCheckSummary, run_gradient_check, summary_text,
};
pub use ladder::{
    DEFAULT_STEP_SCALE_LADDER, DEFAULT_STEP_SCALE_LADDER_CSV, parse_step_scale_ladder,
    validate_step_scale_ladder,
};
pub use mse::{
    ErrorMeasure, compute_error_selected, compute_mse, compute_mse_first, compute_mse_selected,
    compute_mse_until,
};
pub use propagate_layout::{
    AccumulateReport, Accumulation, NeuronTraceStats, PropagateLayout,
    accumulate_creature_learning, accumulate_creature_learning_report,
    accumulate_creature_learning_selected, accumulate_creature_learning_until, weighted_expected,
};
pub use sampling::{
    FileSample, RecordCursor, RecordSample, RecordSelection, plan_record_sample,
    select_file_sample_indexes,
};
pub use scorer::{ScoreResult, score_creature, score_creatures};
pub use sweep::{SweepRequest, SweepRow, SweepSummary, run_sweep};
pub use targets::{
    ArmSample, ArmThroughput, EvidenceTargets, RankedTarget, SelectedTarget, SelectionComparison,
    TargetFeatures, TargetPlan, TargetSelection, TargetSelector, TargetSource, TargetStrategy,
    UniformRandomTargets, compare_arms, rank_targets, select_targets,
};
pub use trace::{NeuronTraceState, SynapseTraceState, build_creature_trace, write_creature_trace};
pub use train::{
    AcceptReason, AcceptanceMode, BEST_TRACE_FILE, DEFAULT_MIN_SCORE_IMPROVEMENT,
    DEFAULT_STEP_SCALE, FAILED_TRACE_DIR, ScorerAcceptance, TrainCandidateRecord, TrainCreature,
    TrainEpochRecord, TrainJournalHeader, TrainRequest, TrainResult, TrainStatus,
    TrainTimedOutRecord, resolve_acceptance, run_train, run_train_until,
};
pub use trust_region::{
    TrustRegion, TrustRegionApply, UpdateNorms, UpdateStats, apply_within_trust_region,
    measure_update,
};
pub use validate::TrainedTopology;
