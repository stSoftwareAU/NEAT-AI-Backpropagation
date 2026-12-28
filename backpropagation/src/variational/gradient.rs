//! Exact pathwise gradient `dLoss/dw` of one record through a compiled network.
//!
//! neat-core's `propagate_topological_loop_with_roles` proposes target values
//! rather than `dLoss/dw`, so it is not valid for the reparameterisation
//! estimator. The forward pass is still core's `activate_and_trace`, and
//! core's `apply_derivative` is reused wherever it is the true derivative of
//! that forward function.
//!
//! `IF` and `Step`/`Bipolar` are discontinuous: the pathwise estimator omits
//! the boundary term, so it is an approximation there. Condition links and
//! links into `Step`/`Bipolar` targets are excluded from training.

use neat_core::propagate_layout::PropagateLayout;
use neat_core::{
    CompiledNetwork, CreatureExport, NEURON_TYPE_CONSTANT, SquashType, SynapseType,
    apply_derivative, apply_squash,
};

/// True derivative of `apply_limit_range(squash, apply_squash(squash, x))`.
///
/// `hint` is the pre-squash value `x` and `activation` the range-limited
/// output. Returns `0` wherever the output is clamped. For the aggregate
/// squashes this is the derivative with respect to the selected sum.
pub fn exact_derivative(squash: SquashType, hint: f32, activation: f32) -> f64 {
    if !hint.is_finite() || apply_squash(squash, hint) != activation {
        return 0.0;
    }
    let x = f64::from(hint);
    let core = || f64::from(apply_derivative(squash, hint));
    match squash {
        SquashType::Step | SquashType::Bipolar => 0.0,
        SquashType::Minimum | SquashType::Maximum | SquashType::If => 1.0,
        // The forward cap on the pre-activation.
        SquashType::Selu if x > 709.0 => 0.0,
        SquashType::Softsign if x.abs() / (1.0 + x.abs()) >= 0.99 => 0.0,
        // Core's formula is not the derivative of `x * tanh(softplus(x))`.
        SquashType::Mish => {
            let t = f64::from(hint.exp().ln_1p()).tanh();
            t + x * (1.0 - t * t) / (1.0 + (-x).exp())
        }
        // Core caps its slope; the forward clamps the output instead.
        SquashType::Tan => {
            let t = x.tan();
            if t.is_finite() && t.abs() < 1000.0 {
                1.0 + t * t
            } else {
                0.0
            }
        }
        // Flat once the output clamp binds.
        SquashType::Square if x * x >= 1e6 => 0.0,
        SquashType::Cube if (x * x * x).abs() >= 1e6 => 0.0,
        // Core returns a pseudo gradient for the legacy `1/(1+|x|)`.
        SquashType::StdInverse => {
            if x.abs() < 1e-10 {
                0.0
            } else {
                -1.0 / (x * x)
            }
        }
        // Core caps at 50.
        SquashType::Exponential => {
            if x < 36.0 {
                x.exp()
            } else {
                0.0
            }
        }
        // Core floors at 1e-6.
        SquashType::LogSigmoid => {
            if x <= -709.0 {
                0.0
            } else {
                1.0 / (1.0 + x.exp())
            }
        }
        _ => core(),
    }
}

/// Reverse-mode gradient over one creature's topology.
#[derive(Debug, Clone)]
pub struct PathwiseGradient {
    layout: PropagateLayout,
    adjoint: Vec<f64>,
}

impl PathwiseGradient {
    /// Build for a forward-only creature.
    ///
    /// # Errors
    /// An unknown squash or neuron, or a link that does not run forwards.
    pub fn new(creature: &CreatureExport) -> Result<Self, String> {
        let layout = PropagateLayout::from_creature(creature)?;
        if layout.synapse_templates.iter().any(|s| s.from >= s.to) {
            return Err("variational: only forward-only creatures are supported".into());
        }
        let adjoint = vec![0.0; layout.neuron_count];
        Ok(Self { layout, adjoint })
    }

    /// The topology caches.
    pub fn layout(&self) -> &PropagateLayout {
        &self.layout
    }

    /// Add this record's `dL/dw` for every synapse into `grad`.
    ///
    /// Call straight after `network.activate_and_trace`. `weights` are the
    /// sampled weights `network` was compiled from, `output_adjoint` is
    /// `dL/df` per output, and `grad` is in export synapse order.
    pub fn accumulate(
        &mut self,
        network: &CompiledNetwork,
        weights: &[f64],
        output_adjoint: &[f64],
        grad: &mut [f64],
    ) {
        let layout = &self.layout;
        let adjoint = &mut self.adjoint;
        let inputs = layout.input_count;
        let activations = network.activations();
        adjoint.fill(0.0);
        let first_output = layout.neuron_count - output_adjoint.len();
        adjoint[first_output..].copy_from_slice(output_adjoint);

        for j in (inputs..layout.neuron_count).rev() {
            let a = adjoint[j];
            if a == 0.0 || layout.neuron_templates[j].neuron_type == NEURON_TYPE_CONSTANT {
                continue;
            }
            let squash = SquashType::from(layout.neuron_templates[j].squash_type);
            let start = layout.inward_starts[j] as usize;
            let links =
                &layout.inward_synapse_indices[start..start + layout.inward_counts[j] as usize];
            let source = |s: usize| activations[layout.synapse_templates[s].from as usize];
            // The forward pass works in f32, so route selection does too.
            let product = |s: usize| source(s) * weights[s] as f32;
            let bias = network.neurons()[j - inputs].bias;
            let activation = activations[j];
            let mut link = |s: usize, delta: f64, adjoint: &mut [f64]| {
                let from = layout.synapse_templates[s].from as usize;
                grad[s] += delta * f64::from(source(s));
                adjoint[from] += delta * f64::from(weights[s] as f32);
            };
            match squash {
                SquashType::Minimum | SquashType::Maximum => {
                    let minimum = squash == SquashType::Minimum;
                    let mut best = if minimum {
                        f32::INFINITY
                    } else {
                        f32::NEG_INFINITY
                    };
                    let mut winner = None;
                    for &s in links {
                        let value = product(s as usize);
                        if (minimum && value < best) || (!minimum && value > best) {
                            best = value;
                            winner = Some(s as usize);
                        }
                    }
                    if let Some(s) = winner
                        && best + bias == activation
                    {
                        link(s, a, adjoint);
                    }
                }
                SquashType::If => {
                    let role = |s: u32| layout.synapse_roles[s as usize];
                    let condition: f32 = links
                        .iter()
                        .filter(|&&s| role(s) == SynapseType::Condition)
                        .map(|&s| product(s as usize))
                        .fold(0.0, |sum, v| sum + v);
                    for &s in links {
                        let taken = match role(s) {
                            SynapseType::Condition => false,
                            SynapseType::Negative => condition <= 0.0 || condition.is_nan(),
                            SynapseType::Positive | SynapseType::Standard => condition > 0.0,
                        };
                        if taken {
                            link(s as usize, a, adjoint);
                        }
                    }
                }
                _ => {
                    let hint = network.hint_values()[j - inputs];
                    let delta = a * exact_derivative(squash, hint, activation);
                    if delta != 0.0 {
                        for &s in links {
                            link(s as usize, delta, adjoint);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_core::{apply_limit_range, compile_creature, parse_creature_json};

    fn forward(squash: SquashType, x: f32) -> f32 {
        apply_limit_range(squash, apply_squash(squash, x))
    }

    fn assert_matches_difference(squash: SquashType, x: f32) {
        let h = 1e-2f32;
        let numeric = f64::from(forward(squash, x + h) - forward(squash, x - h))
            / f64::from((x + h) - (x - h));
        let exact = exact_derivative(squash, x, forward(squash, x));
        assert!(
            (numeric - exact).abs() <= 3e-3 + 1e-2 * exact.abs(),
            "{squash:?} at {x}: exact {exact}, numeric {numeric}"
        );
    }

    #[test]
    fn every_non_aggregate_squash_matches_central_differences() {
        for code in 0u8..=31 {
            let squash = SquashType::from(code);
            assert!(!squash.is_aggregate());
            for x in [-4.3f32, -2.3, -0.7, -0.2, 0.35, 0.8, 1.4, 2.6, 4.2, 7.3] {
                assert_matches_difference(squash, x);
            }
        }
    }

    #[test]
    fn clamped_outputs_have_the_flat_derivative() {
        for (squash, x) in [
            (SquashType::Square, 2000.0),
            (SquashType::Cube, -200.0),
            (SquashType::Exponential, 40.0),
            (SquashType::Softplus, 150.0),
            (SquashType::Softsign, 200.0),
            (SquashType::Swish, -1.278),
            (SquashType::Tan, 1.5705),
        ] {
            assert_eq!(
                exact_derivative(squash, x, forward(squash, x)),
                0.0,
                "{squash:?}"
            );
        }
    }

    /// Compare the reverse pass with central differences on every weight.
    fn check_network(json: &str, input: &[f32]) -> Vec<f64> {
        let creature = parse_creature_json(json).unwrap();
        let weights: Vec<f64> = creature.synapses.iter().map(|s| s.weight).collect();
        let output_adjoint: Vec<f64> = (0..creature.output).map(|i| 1.0 - 0.4 * i as f64).collect();
        let loss = |w: &[f64]| -> f64 {
            let mut c = creature.clone();
            for (s, &w) in c.synapses.iter_mut().zip(w) {
                s.weight = w;
            }
            let out = compile_creature(&c)
                .unwrap()
                .activate_and_trace(input, c.output);
            out.iter()
                .zip(&output_adjoint)
                .map(|(&f, &a)| a * f64::from(f))
                .sum()
        };
        let mut gradient = PathwiseGradient::new(&creature).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        network.activate_and_trace(input, creature.output);
        let mut grad = vec![0.0; weights.len()];
        gradient.accumulate(&network, &weights, &output_adjoint, &mut grad);
        for i in 0..weights.len() {
            let (mut up, mut down) = (weights.clone(), weights.clone());
            up[i] += 1e-2;
            down[i] -= 1e-2;
            let numeric = (loss(&up) - loss(&down)) / 2e-2;
            assert!(
                (numeric - grad[i]).abs() < 1e-3,
                "weight {i}: exact {}, numeric {numeric}",
                grad[i]
            );
        }
        grad
    }

    #[test]
    fn a_smooth_net_with_a_skip_link_matches_differences() {
        let grad = check_network(
            r#"{"input":2,"output":2,"forwardOnly":true,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"TANH"},
                {"type":"hidden","uuid":"h2","bias":-0.2,"squash":"LOGISTIC"},
                {"type":"output","uuid":"o1","bias":0.05,"squash":"TANH"},
                {"type":"output","uuid":"o2","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":0.7},
                {"fromUUID":"input-1","toUUID":"h1","weight":-0.4},
                {"fromUUID":"h1","toUUID":"h2","weight":0.9},
                {"fromUUID":"h2","toUUID":"o1","weight":1.1},
                {"fromUUID":"input-0","toUUID":"o1","weight":0.3},
                {"fromUUID":"h1","toUUID":"o2","weight":-0.8},
                {"fromUUID":"o1","toUUID":"o2","weight":0.5}]}"#,
            &[0.6, -0.9],
        );
        assert!(grad.iter().all(|g| g.abs() > 1e-3), "{grad:?}");
    }

    #[test]
    fn min_and_max_route_to_the_winning_link() {
        let grad = check_network(
            r#"{"input":2,"output":2,"forwardOnly":true,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"TANH"},
                {"type":"output","uuid":"o1","bias":0.2,"squash":"MINIMUM"},
                {"type":"output","uuid":"o2","bias":-0.1,"squash":"MAXIMUM"}],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":0.8},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0},
                {"fromUUID":"input-1","toUUID":"o1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o2","weight":1.0},
                {"fromUUID":"input-1","toUUID":"o2","weight":1.0}]}"#,
            &[1.0, -0.5],
        );
        // h1 > 0 > input-1: MINIMUM takes input-1, MAXIMUM takes h1.
        assert_eq!((grad[1], grad[4]), (0.0, 0.0));
        assert!(grad[2] != 0.0 && grad[3] != 0.0 && grad[0] != 0.0);
    }

    #[test]
    fn if_routes_to_the_taken_branch() {
        let json = r#"{"input":3,"output":1,"forwardOnly":true,
          "neurons":[{"type":"output","uuid":"o1","bias":0.1,"squash":"IF"}],
          "synapses":[
            {"fromUUID":"input-0","toUUID":"o1","weight":1.0,"type":"condition"},
            {"fromUUID":"input-1","toUUID":"o1","weight":0.7,"type":"positive"},
            {"fromUUID":"input-2","toUUID":"o1","weight":0.4,"type":"negative"}]}"#;
        let taken = check_network(json, &[1.0, 2.0, 3.0]);
        assert_eq!((taken[0], taken[2]), (0.0, 0.0));
        assert!(taken[1] != 0.0);
        let other = check_network(json, &[-1.0, 2.0, 3.0]);
        assert_eq!((other[0], other[1]), (0.0, 0.0));
        assert!(other[2] != 0.0);
    }
}
