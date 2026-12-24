//! Experimental standalone backpropagation trainer for production NEAT-AI creatures.
//!
//! The reverse-topological loop lives in `neat-core`. This crate ports the
//! Lamarck / TypeScript configuration and apply surface, then adds a
//! `trainDir`-style epoch loop.

#![warn(missing_docs)]

pub mod acceptance;
pub mod backprop;
pub mod cost;
pub mod creature_io;
pub mod deadline;
pub mod ffi;
pub mod ladder;
pub mod mse;
pub mod propagate_layout;
pub mod sampling;
pub mod scorer;
pub mod tags;
pub mod trace;
pub mod train;
pub mod trust_region;
pub mod validate;
pub mod variational;

pub use backprop::{
    ApplyDeltaCounts, ApplyOptions, BackpropConfig, BiasSignal, FLOAT_ABS_TOL, FLOAT_REL_TOL,
    LearningRateStrategy, LearningSignal, WeightSignal, apply_learnings, apply_learnings_with,
    calculate_learning_rate, count_apply_deltas, nearly_equal,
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
    NEAT_BACKPROP_OK, NEAT_BACKPROP_VARIATIONAL_CAPABILITY_VERSION, NeatBackpropBuffer,
    TrainAbiRequest, TrainAbiResponse, neat_backprop_abi_version, neat_backprop_buffer_free,
    neat_backprop_train, neat_backprop_version, train_from_json,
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
pub use trace::{NeuronTraceState, SynapseTraceState, build_creature_trace, write_creature_trace};
pub use train::{
    AcceptReason, AcceptanceMode, BEST_TRACE_FILE, DEFAULT_MIN_SCORE_IMPROVEMENT,
    DEFAULT_STEP_SCALE, FAILED_TRACE_DIR, HELD_OUT_PREDICTIVE_RECORDS, PREDICTIVE_RECORDS,
    PREDICTIVE_SAMPLES, ScorerAcceptance, TrainCandidateRecord, TrainCreature, TrainEpochRecord,
    TrainJournalHeader, TrainNonFiniteRecord, TrainRequest, TrainResult, TrainStatus,
    TrainTimedOutRecord, resolve_acceptance, run_train, run_train_until,
};
pub use trust_region::{
    TrustRegion, TrustRegionApply, UpdateNorms, UpdateStats, apply_within_trust_region,
    measure_update,
};
pub use validate::TrainedTopology;
pub use variational::{
    ResolvedSettings, VARIATIONAL_RECORD_FILE, VariationalMode, VariationalOptions,
    VariationalRunRecord, resolve_settings,
};
