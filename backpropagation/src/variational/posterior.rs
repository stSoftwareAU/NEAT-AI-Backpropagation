//! Diagonal Gaussian posterior over the trainable weights, and its objective.
//!
//! For a selection of `N` records with `O` outputs, the error of record `r` is
//! `e_r = (1/O) Σ_i v_i (y_i − f_i)²` (`v` the output weights, else 1), under
//! the Gaussian likelihood `y_i ~ N(f_i, τ²/v_i)` with `τ²` fixed at the
//! incumbent's baseline MSE on the selection (floored at `1e-12`).
//!
//! The full free energy is `F = λ·KL(q‖p) + E_q[Σ_r O·e_r/(2τ²)]` and the run
//! minimises `J = F/(N·O) = E_q[mean_r e_r/(2τ²)] + λ·KL/(N·O)`. A minibatch
//! replaces `mean_r` with the minibatch mean and keeps the KL weight, so it is
//! unbiased.
//!
//! With `w = μ + σε`, `σ = softplus(ρ)` and `g = dJ_lik/dw` averaged over the
//! samples: `dJ/dμ = g + λ/(NO)·(μ−m)/s_p²` and
//! `dJ/dρ = sigmoid(ρ)·(g·ε + λ/(NO)·(σ/s_p² − 1/σ))`.
//!
//! The prior is `N(m_i, s_p²)`, centred on the incumbent's weight at the start
//! of the run, so the KL measures departure from the parent.

use rand::{Rng, RngExt};

/// Smallest posterior standard deviation.
pub(crate) const MIN_SCALE: f64 = 1e-12;

/// `ln(1 + eˣ)`, stable for large `|x|`.
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The `x` with `softplus(x) == y`, for `y > 0`.
pub fn inverse_softplus(y: f64) -> f64 {
    y + (-(-y).exp_m1()).ln()
}

/// `1 / (1 + e⁻ˣ)`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One standard normal draw (Box–Muller).
pub fn standard_normal(rng: &mut impl Rng) -> f64 {
    // `1 − u` lies in (0, 1], so the logarithm is finite.
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// `KL(N(mean, scale²) ‖ N(prior_mean, prior_scale²))`.
pub fn gaussian_kl(mean: f64, scale: f64, prior_mean: f64, prior_scale: f64) -> f64 {
    let ratio = scale / prior_scale;
    let shift = (mean - prior_mean) / prior_scale;
    -ratio.ln() + 0.5 * (ratio * ratio + shift * shift) - 0.5
}

/// A factorised Gaussian `q(w) = N(mean, softplus(rho)²)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianPosterior {
    /// Posterior means.
    pub mean: Vec<f64>,
    /// Unconstrained scale parameters.
    pub rho: Vec<f64>,
    /// Prior means: the starting weights.
    pub prior_mean: Vec<f64>,
    /// Prior standard deviation.
    pub prior_scale: f64,
}

impl GaussianPosterior {
    /// A posterior at `means` with every scale `posterior_scale`.
    pub fn new(means: Vec<f64>, posterior_scale: f64, prior_scale: f64) -> Self {
        let rho = inverse_softplus(posterior_scale.max(MIN_SCALE));
        Self {
            rho: vec![rho; means.len()],
            prior_mean: means.clone(),
            mean: means,
            prior_scale,
        }
    }

    /// Standard deviation of weight `i`.
    pub fn scale(&self, i: usize) -> f64 {
        softplus(self.rho[i])
    }

    /// Total `KL(q ‖ p)`.
    pub fn kl(&self) -> f64 {
        (0..self.mean.len())
            .map(|i| {
                gaussian_kl(
                    self.mean[i],
                    self.scale(i),
                    self.prior_mean[i],
                    self.prior_scale,
                )
            })
            .sum()
    }

    /// Write `mean + σ·eps` into `out`.
    pub fn sample_into(&self, eps: &[f64], out: &mut [f64]) {
        for (i, (w, e)) in out.iter_mut().zip(eps).enumerate() {
            *w = self.mean[i] + self.scale(i) * e;
        }
    }

    /// Keep every scale at or above the floor.
    pub(crate) fn floor_scales(&mut self) {
        let floor = inverse_softplus(MIN_SCALE);
        for rho in &mut self.rho {
            // A NaN stays NaN, so the caller still sees it.
            if *rho < floor {
                *rho = floor;
            }
        }
    }

    /// Turn the likelihood gradients into `(dJ/dμ, dJ/dρ)`.
    ///
    /// `g` is `dJ_lik/dw` averaged over the samples, `g_eps` the average of
    /// `dJ_lik/dw · ε`, and `kl_weight` is `λ/(N·O)`.
    pub fn gradient(&self, g: &[f64], g_eps: &[f64], kl_weight: f64) -> (Vec<f64>, Vec<f64>) {
        let variance = self.prior_scale * self.prior_scale;
        (0..self.mean.len())
            .map(|i| {
                let sigma = self.scale(i);
                let d_mean = g[i] + kl_weight * (self.mean[i] - self.prior_mean[i]) / variance;
                let d_rho = sigmoid(self.rho[i])
                    * (g_eps[i] + kl_weight * (sigma / variance - 1.0 / sigma));
                (d_mean, d_rho)
            })
            .unzip()
    }
}

/// Bias-corrected Adam (β 0.9/0.999, ε 1e-8).
#[derive(Debug, Clone)]
pub(crate) struct Adam {
    first: Vec<f64>,
    second: Vec<f64>,
    steps: i32,
}

impl Adam {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            first: vec![0.0; len],
            second: vec![0.0; len],
            steps: 0,
        }
    }

    pub(crate) fn step(&mut self, params: &mut [f64], grad: &[f64], rate: f64) {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        self.steps = self.steps.saturating_add(1);
        let c1 = 1.0 - BETA1.powi(self.steps);
        let c2 = 1.0 - BETA2.powi(self.steps);
        for (i, (p, &g)) in params.iter_mut().zip(grad).enumerate() {
            self.first[i] = BETA1 * self.first[i] + (1.0 - BETA1) * g;
            self.second[i] = BETA2 * self.second[i] + (1.0 - BETA2) * g * g;
            *p -= rate * (self.first[i] / c1) / ((self.second[i] / c2).sqrt() + 1e-8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_inverts_across_the_range() {
        for y in [1e-12, 0.005, 1.0, 50.0, 1000.0] {
            assert!((softplus(inverse_softplus(y)) - y).abs() <= 1e-9 * y, "{y}");
        }
        assert_eq!(softplus(800.0), 800.0);
        assert!(softplus(-800.0) >= 0.0);
    }

    #[test]
    fn kl_has_its_literal_values() {
        assert_eq!(gaussian_kl(0.3, 0.7, 0.3, 0.7), 0.0);
        assert!((gaussian_kl(1.0, 1.0, 0.0, 1.0) - 0.5).abs() < 1e-12);
        let expected = -(2f64.ln()) + 1.5;
        assert!((gaussian_kl(0.0, 2.0, 0.0, 1.0) - expected).abs() < 1e-12);
    }

    #[test]
    fn the_kl_gradient_matches_finite_differences() {
        let mut q = GaussianPosterior::new(vec![0.4], 0.3, 0.5);
        q.mean[0] = 0.9;
        let (d_mean, d_rho) = q.gradient(&[0.0], &[0.0], 1.0);
        let h = 1e-6;
        let kl_at = |mean: f64, rho: f64| {
            let mut p = q.clone();
            p.mean[0] = mean;
            p.rho[0] = rho;
            p.kl()
        };
        let (m, r) = (q.mean[0], q.rho[0]);
        assert!(((kl_at(m + h, r) - kl_at(m - h, r)) / (2.0 * h) - d_mean[0]).abs() < 1e-6);
        assert!(((kl_at(m, r + h) - kl_at(m, r - h)) / (2.0 * h) - d_rho[0]).abs() < 1e-6);
    }

    #[test]
    fn normal_draws_have_zero_mean_and_unit_variance() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let n = 20_000;
        let draws: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
        let mean = draws.iter().sum::<f64>() / f64::from(n);
        let variance = draws.iter().map(|d| d * d).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.03 && (variance - 1.0).abs() < 0.05);
    }
}
