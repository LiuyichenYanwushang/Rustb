//! Two-time contractions for supplied one-particle propagators (ℏ = 1).

use super::{C, SpinVertex, bubble, check_blocks, check_tensor, invalid};
use crate::Result;
use ndarray::Array2;

/// One pair at `(t,t′)`, in the receiving/source vertex bases. Both arrays
/// have shape `(3,3)` and units eV². The noise is a **force** covariance,
/// before any division by local moments or gyromagnetic factors.
#[derive(Clone, Debug)]
pub struct TimeKernel {
    /// Ordered-pair retarded exchange; the cross force is `2 J * θ`.
    pub retarded: Array2<f64>,
    /// Connected symmetrized covariance `⟨{δF_i(t),δF_j(t′)}⟩/2`.
    pub noise: Array2<f64>,
}

/// Evaluate the two-time LKAG bubble, not a transient Dyson solver.
/// Pass `delay = t - t′` (eV⁻¹), the vertices at `t` and `t′`, and the
/// **forward** `G^>_ij(t,t′)` and `G^<_ij(t,t′)` blocks. Both reverse blocks
/// are minus the adjoints. With `B = Tr[V_i G^>_ij V_j G^<_ij†]` the two
/// contour products are `-B` and `-B*`. Hence `J^R = θ(delay) Im B`,
/// `noise = -Re B`. We take `θ(0)=1/2`. The noise is not causal; it can
/// be nonzero even for negative delay. No equal-site contact term is added.
pub fn time_kernel(
    delay: f64,
    i: &SpinVertex,
    j: &SpinVertex,
    greater: &Array2<C>,
    lesser: &Array2<C>,
) -> Result<TimeKernel> {
    if !delay.is_finite() {
        return Err(invalid("delay", "expected a finite time difference"));
    }
    check_blocks(i, j, greater, lesser)?;
    let b = bubble(i, j, greater, lesser);
    let theta = if delay > 0. {
        1.
    } else if delay < 0. {
        0.
    } else {
        0.5
    };
    let retarded = b.mapv(|z| theta * z.im);
    let noise = b.mapv(|z| -z.re);
    check_tensor(&retarded)?;
    check_tensor(&noise)?;
    Ok(TimeKernel { retarded, noise })
}

/// Raw time moments `M_p = ∫ dτ τ^p J^R(t,t-τ)`, not fitted LLG parameters.
/// The cross force through second order is `2 M_0 θ - 2 M_1 θ̇ + M_2 θ̈`.
#[derive(Clone, Debug)]
pub struct ExchangeMoments {
    /// `M_0` (eV): instantaneous, adiabatic exchange.
    pub exchange: Array2<f64>,
    /// `M_1` (dimensionless): first moment for nonlocal damping.
    pub first: Array2<f64>,
    /// `M_2` (eV⁻¹): second moment for spin inertia, without `1/2!`.
    pub second: Array2<f64>,
}

/// Integrate a finite memory window by trapezoids on possibly nonuniform
/// delays in eV⁻¹. Use a fixed observation time and increasing delays from
/// zero. Check convergence in spacing and window; conversion to a Gilbert
/// coefficient depends on the spin lengths and equation-of-motion convention.
pub fn exchange_moments(delays: &[f64], samples: &[TimeKernel]) -> Result<ExchangeMoments> {
    if delays.len() != samples.len()
        || delays.len() < 2
        || delays[0] != 0.
        || delays.iter().any(|x| !x.is_finite())
        || delays.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid(
            "delays",
            "need matching samples and at least two increasing finite delays starting at zero",
        ));
    }
    let mut exchange = Array2::zeros((3, 3));
    let mut first = Array2::zeros((3, 3));
    let mut second = Array2::zeros((3, 3));
    for (index, (&tau, sample)) in delays.iter().zip(samples).enumerate() {
        check_tensor(&sample.retarded)?;
        let prev = delays[index.saturating_sub(1)];
        let next = delays[(index + 1).min(delays.len() - 1)];
        let weight = 0.5 * (next - prev);
        exchange.scaled_add(weight, &sample.retarded);
        first.scaled_add(weight * tau, &sample.retarded);
        second.scaled_add(weight * tau * tau, &sample.retarded);
    }
    for t in [&exchange, &first, &second] {
        check_tensor(t)?;
    }
    Ok(ExchangeMoments {
        exchange,
        first,
        second,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keldysh::{KeldyshGreen, exchange_integrand};
    use ndarray::array;

    #[test]
    fn reversed_time_adjoint_noise_and_causality() -> Result<()> {
        let v = SpinVertex::splitting(&array![[C::new(2., 0.)]])?;
        let g = Array2::<C>::eye(2) * C::new(0.3, -0.7);
        let l = Array2::<C>::eye(2) * C::new(-0.2, 0.4);
        // Tr σ_x G^> σ_x G^<† = 2(0.3 - 0.7i)(-0.2 - 0.4i).
        for (tau, expected) in [(-1., 0.), (0., 0.02), (1., 0.04)] {
            let t = time_kernel(tau, &v, &v, &g, &l)?;
            assert!((t.noise[[0, 0]] - 0.68).abs() < 1e-14);
            assert!((t.retarded[[0, 0]] - expected).abs() < 1e-14);
        }
        let values = time_kernel(1., &v, &v, &g, &l)?;
        let r = KeldyshGreen {
            retarded: &g - &l,
            lesser: l.clone(),
        };
        let from_retarded = exchange_integrand(&v, &v, &r)?;
        assert!(
            (&values.retarded - from_retarded)
                .iter()
                .all(|x| x.abs() < 1e-14)
        );
        assert!(time_kernel(f64::NAN, &v, &v, &g, &l).is_err());
        assert!(time_kernel(1., &v, &v, &g, &Array2::zeros((1, 2))).is_err());
        Ok(())
    }

    #[test]
    fn nonuniform_raw_moments_keep_taylor_factors_separate() -> Result<()> {
        let samples = [0., 2., 4.].map(|s| TimeKernel {
            retarded: Array2::from_elem((3, 3), s),
            noise: Array2::zeros((3, 3)),
        });
        let moments = exchange_moments(&[0., 1., 3.], &samples)?;
        assert_eq!(moments.exchange[[0, 1]], 7.);
        assert_eq!(moments.first[[0, 1]], 15.);
        assert_eq!(moments.second[[0, 1]], 39.);
        assert!(exchange_moments(&[0., 1., 1.], &samples).is_err());
        assert!(exchange_moments(&[0., 1.], &samples).is_err());
        Ok(())
    }
}
