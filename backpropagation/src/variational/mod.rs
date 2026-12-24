//! Experimental Bayes by Backprop (Blundell et al., 2015) over synapse weights
//! (issue #248).
//!
//! A diagonal Gaussian posterior is fitted over a bounded subset of an
//! incumbent creature's weights using exact pathwise gradients. The exported
//! clone carries the posterior means; biases and topology are never touched.
//! The ordinary deterministic trainer remains the control.

pub mod gradient;
pub mod posterior;
pub mod record;
pub mod run;
pub mod settings;

pub use gradient::{PathwiseGradient, exact_derivative};
pub use posterior::{GaussianPosterior, gaussian_kl};
pub use record::{
    CorpusIdentity, EXPERIMENT_NAME, EXPERIMENT_VERSION, FinishArgs, HeldOutReport, RunBudget,
    RunOutcome, RunStart, RunStatus, VARIATIONAL_RECORD_FILE, VARIATIONAL_TAG,
    VariationalEpochRecord, VariationalRunRecord, corpus_identity, fingerprint,
    process_peak_rss_kb,
};
pub use run::{
    Coverage, EpochProposal, PredictiveReport, RunUsage, VariationalEpoch, VariationalPlan,
    VariationalRun,
};
pub use settings::{
    ResolvedSettings, SeedSource, Setting, SettingSource, VariationalMode, VariationalOptions,
    resolve_settings,
};
