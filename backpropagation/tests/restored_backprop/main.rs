//! Back-propagation tests moved from NEAT-AI (NEAT-AI #4241, step 2 of the
//! two-step move).
//!
//! Step 1 (NEAT-AI #4275) restored the tests deleted with the TypeScript
//! trainer and ran them against this trainer through NEAT-AI's `trainDir`.
//! Step 2 moves them here, the logic's home: one module per NEAT-AI test file,
//! each naming the file and test it ports. Every change from the NEAT-AI
//! version, and every test not moved, is stated with its reason in the module
//! that would hold it. The NEAT-AI copies stay until this lands.
//!
//! The modules under "internals" port tests that drove TypeScript functions
//! NEAT-AI no longer has (`accumulateBias`, `calculateBias`, `adjustedBias`,
//! `calculateWeight`, `propagate` counts). They now call the Rust code that
//! does each job: neat-core's accumulate step, this crate's
//! `BiasSignal` / `WeightSignal` proposals and `accumulate_creature_learning`.

mod common;

mod backprop_convergence;
mod bias_convergence;
mod complex;
mod constants;
mod leaky_relu_safe_zone_elastic;
mod learning_rate_scheduling;
mod near_zero_weight_clamping;
mod near_zero_weight_gradient_propagation;
mod no_change_when_correct;
mod pi;
mod saturated_arc_tan_diverts_to_direct_path;
mod saturation_recursion_avoidance;
mod step;
mod tiny_weight_recursion_avoidance;
mod topological_backpropagation;
mod zero_weight_recovery;

// internals
mod accumulation_counts;
mod generation;
mod generational_dampening;
mod internals;
mod single_learning_rate_application;
