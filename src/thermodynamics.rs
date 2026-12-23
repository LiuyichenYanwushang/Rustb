//! Electronic occupations and thermal energy scales.
//!
//! Response functions and self-consistent solvers use the same occupation
//! convention through [`Occupation`].  Temperatures are expressed in kelvin;
//! Hamiltonian energies and smearing widths are expressed in electronvolts.
//!
//! # Examples
//!
//! ```rust
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! // Exact zero temperature: a step function with no scalar derivative.
//! let zero = Occupation::ZeroTemperature;
//! assert_eq!(zero.energy_width()?, 0.0);
//! assert_eq!(zero.value(-0.1, 0.0)?, 1.0);
//! assert_eq!(zero.value(0.1, 0.0)?, 0.0);
//! assert!(zero.minus_derivative(0.0, 0.0).is_err());
//!
//! // Physical temperature in kelvin; energies are eV.
//! let fermi = Occupation::FermiDirac { temperature_kelvin: 300.0 };
//! assert!((fermi.value(0.0, 0.0)? - 0.5).abs() < 1e-12);
//! assert!(fermi.minus_derivative(0.0, 0.0)? > 0.0);
//!
//! // A direct energy width for metallic smearing at nominal zero temperature.
//! let smear = Occupation::FermiSmearing { width: 0.05 };
//! assert!(smear.value(0.05, 0.0)? < 0.5);
//! assert_eq!(smear.energy_width()?, 0.05);
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};

/// Boltzmann constant in electronvolts per kelvin.
pub const BOLTZMANN_CONSTANT_EV_PER_K: f64 = 8.617_333_262_145e-5;

/// Electronic occupation used in Brillouin-zone integrations.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Occupation {
    /// Exact zero-temperature step function.
    #[default]
    ZeroTemperature,

    /// Physical Fermi-Dirac distribution at a temperature in kelvin.
    FermiDirac {
        /// Temperature in kelvin. Must be finite and strictly positive.
        temperature_kelvin: f64,
    },

    /// Fermi-function smearing specified directly as an energy width.
    ///
    /// This is useful for metallic calculations whose physical temperature is
    /// zero but whose Brillouin-zone integration needs a smooth occupation.
    FermiSmearing {
        /// Smearing energy in electronvolts. Must be finite and positive.
        width: f64,
    },
}

impl Occupation {
    /// Validate the thermodynamic parameters.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::ZeroTemperature => Ok(()),
            Self::FermiDirac { temperature_kelvin } => {
                validate_positive("temperature_kelvin", temperature_kelvin)
            }
            Self::FermiSmearing { width } => validate_positive("width", width),
        }
    }

    /// Thermal energy width in electronvolts.
    ///
    /// Zero is returned for [`Occupation::ZeroTemperature`].
    pub fn energy_width(self) -> Result<f64> {
        self.validate()?;
        Ok(match self {
            Self::ZeroTemperature => 0.0,
            Self::FermiDirac { temperature_kelvin } => {
                temperature_kelvin * BOLTZMANN_CONSTANT_EV_PER_K
            }
            Self::FermiSmearing { width } => width,
        })
    }

    /// Occupation of a state with energy `energy` at chemical potential `mu`.
    pub fn value(self, energy: f64, mu: f64) -> Result<f64> {
        validate_finite("energy", energy)?;
        validate_finite("chemical_potential", mu)?;
        Ok(fermi_from_width(energy, mu, self.energy_width()?))
    }

    /// The positive Fermi window `-df/dE`.
    ///
    /// Both thermal tails are evaluated from `t = exp(-|x|)` without forming
    /// `1 - f`, so the exponentially small negative- and positive-side tails
    /// retain relative accuracy instead of cancelling to zero. The value stays
    /// positive with the same width scaling as the occupation.
    ///
    /// An exact zero-temperature derivative is a Dirac delta and cannot be
    /// represented as a scalar. Energy-cut algorithms handle that limit
    /// explicitly; direct sums should use [`Occupation::FermiSmearing`].
    pub fn minus_derivative(self, energy: f64, mu: f64) -> Result<f64> {
        validate_finite("energy", energy)?;
        validate_finite("chemical_potential", mu)?;
        let width = self.energy_width()?;
        if width == 0.0 {
            return Err(TbError::InvalidThermodynamicParameter {
                parameter: "occupation",
                message: "the zero-temperature derivative is a Dirac delta; use an energy-cut integration or finite smearing".into(),
            });
        }
        Ok(fermi_derivative_from_width(energy, mu, width))
    }

    /// Second energy derivative `d²f/dE²` of the occupation.
    ///
    /// For a smooth occupation of energy width `w` and
    /// `x = (energy - mu) / w`, the Fermi function
    /// `f = 1 / (1 + exp(x))` satisfies
    ///
    /// ```math
    /// \frac{\partial^2 f}{\partial E^2}
    /// =\frac{f(1-f)(1-2f)}{w^2}.
    /// ```
    ///
    /// The implementation evaluates the algebraically equivalent form
    ///
    /// ```math
    /// \frac{\partial^2 f}{\partial E^2}
    /// =\frac{\operatorname{sgn}(x)\,t(1-t)}{w^2(1+t)^3},
    /// \qquad t=e^{-|x|},
    /// ```
    ///
    /// which preserves both exponentially small thermal tails instead of
    /// losing them to a `1 - f` cancellation. The derivative is negative
    /// below `mu`, positive above `mu`, zero at `energy == mu`, and odd in
    /// `energy - mu`.
    ///
    /// As for [`Occupation::minus_derivative`], an exact zero-temperature
    /// occupation has a derivative of a Dirac delta and cannot be represented
    /// as a scalar; use an energy-cut integration or finite smearing.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use Rustb::*;
    ///
    /// # fn main() -> Result<()> {
    /// let occupation = Occupation::FermiSmearing { width: 0.1 };
    /// assert!(occupation.second_derivative(0.1, 0.0)? > 0.0);
    /// assert!(occupation.second_derivative(-0.1, 0.0)? < 0.0);
    /// assert_eq!(occupation.second_derivative(0.0, 0.0)?, 0.0);
    /// assert!(Occupation::ZeroTemperature.second_derivative(0.0, 0.0).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn second_derivative(self, energy: f64, mu: f64) -> Result<f64> {
        validate_finite("energy", energy)?;
        validate_finite("chemical_potential", mu)?;
        let width = self.energy_width()?;
        if width == 0.0 {
            return Err(TbError::InvalidThermodynamicParameter {
                parameter: "occupation",
                message: "the zero-temperature second derivative is a derivative of a Dirac delta; use an energy-cut integration or finite smearing".into(),
            });
        }
        Ok(fermi_second_derivative_from_width(energy, mu, width))
    }

    pub(crate) fn value_unchecked(self, energy: f64, mu: f64) -> f64 {
        let width = match self {
            Self::ZeroTemperature => 0.0,
            Self::FermiDirac { temperature_kelvin } => {
                temperature_kelvin * BOLTZMANN_CONSTANT_EV_PER_K
            }
            Self::FermiSmearing { width } => width,
        };
        fermi_from_width(energy, mu, width)
    }
}

/// Numerically stable Fermi function parameterized by an energy width.
#[inline]
pub(crate) fn fermi_from_width(energy: f64, mu: f64, width: f64) -> f64 {
    if width == 0.0 {
        return if energy < mu {
            1.0
        } else if energy > mu {
            0.0
        } else {
            0.5
        };
    }
    let x = (energy - mu) / width;
    if x > 50.0 {
        0.0
    } else if x < -50.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Numerically stable positive Fermi window `-df/dE`.
///
/// With `t = exp(-|x|)` and `x = (energy - mu) / width`, the window is
/// `t / ((1 + t)^2 width)` on both sides of `mu`; this avoids the `1 - f`
/// cancellation that erases the negative-side tail.
#[inline]
pub(crate) fn fermi_derivative_from_width(energy: f64, mu: f64, width: f64) -> f64 {
    debug_assert!(width > 0.0);
    let x = (energy - mu) / width;
    let tail = (-x.abs()).exp();
    let denominator = 1.0 + tail;
    tail / (denominator * denominator) / width
}

/// Numerically stable second energy derivative `d²f/dE²`.
///
/// Uses `t = exp(-|x|)` to keep both tails of the Fermi function free of
/// overflow and of the cancellation in `1 - f`.
#[inline]
pub(crate) fn fermi_second_derivative_from_width(energy: f64, mu: f64, width: f64) -> f64 {
    debug_assert!(width > 0.0);
    let x = (energy - mu) / width;
    let abs_x = x.abs();
    let tail = (-abs_x).exp();
    let one_minus_tail = -(-abs_x).exp_m1();
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let odd_part = sign * tail * one_minus_tail / (1.0 + tail).powi(3);
    odd_part / width / width
}

fn validate_positive(parameter: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(TbError::InvalidThermodynamicParameter {
            parameter,
            message: "must be finite and strictly positive".into(),
        });
    }
    Ok(())
}

fn validate_finite(parameter: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(TbError::InvalidThermodynamicParameter {
            parameter,
            message: "must be finite".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_temperature_is_a_step() {
        let occupation = Occupation::ZeroTemperature;
        assert_eq!(occupation.value(-1.0, 0.0).unwrap(), 1.0);
        assert_eq!(occupation.value(0.0, 0.0).unwrap(), 0.5);
        assert_eq!(occupation.value(1.0, 0.0).unwrap(), 0.0);
    }

    #[test]
    fn thermal_and_smearing_widths_are_equivalent() {
        let temperature = 300.0;
        let thermal = Occupation::FermiDirac {
            temperature_kelvin: temperature,
        };
        let smeared = Occupation::FermiSmearing {
            width: temperature * BOLTZMANN_CONSTANT_EV_PER_K,
        };
        let a = thermal.value(0.02, 0.0).unwrap();
        let b = smeared.value(0.02, 0.0).unwrap();
        assert!((a - b).abs() < 1e-14);
    }

    #[test]
    fn zero_temperature_derivative_requires_energy_cut() {
        assert!(
            Occupation::ZeroTemperature
                .minus_derivative(0.0, 0.0)
                .is_err()
        );
    }

    #[test]
    fn zero_temperature_second_derivative_requires_energy_cut() {
        assert!(
            Occupation::ZeroTemperature
                .second_derivative(0.0, 0.0)
                .is_err()
        );
    }

    #[test]
    fn second_derivative_rejects_nonfinite_inputs() {
        let occupation = Occupation::FermiSmearing { width: 0.1 };
        assert!(occupation.second_derivative(f64::NAN, 0.0).is_err());
        assert!(occupation.second_derivative(f64::INFINITY, 0.0).is_err());
        assert!(
            occupation
                .second_derivative(0.0, f64::NEG_INFINITY)
                .is_err()
        );
        assert!(
            Occupation::FermiDirac {
                temperature_kelvin: f64::NAN,
            }
            .second_derivative(0.0, 0.0)
            .is_err()
        );
        assert!(
            Occupation::FermiSmearing { width: 0.0 }
                .second_derivative(0.0, 0.0)
                .is_err()
        );
        assert!(
            Occupation::FermiSmearing {
                width: f64::INFINITY,
            }
            .second_derivative(0.0, 0.0)
            .is_err()
        );
    }

    #[test]
    fn second_derivative_matches_central_difference() {
        let occupation = Occupation::FermiSmearing { width: 0.1 };
        let mu = 0.25;
        let step = 1e-4;
        for offset in [-0.3, -0.1, 0.0, 0.1, 0.3] {
            let energy = mu + offset;
            let second = occupation.second_derivative(energy, mu).unwrap();
            let upper = occupation.value(energy + step, mu).unwrap();
            let center = occupation.value(energy, mu).unwrap();
            let lower = occupation.value(energy - step, mu).unwrap();
            let finite_difference = (upper - 2.0 * center + lower) / (step * step);
            assert!(
                (second - finite_difference).abs() < 1e-4,
                "energy {energy}: analytic {second}, finite difference {finite_difference}"
            );
        }
    }

    #[test]
    fn second_derivative_is_odd_about_mu() {
        let occupation = Occupation::FermiSmearing { width: 0.05 };
        let mu = 0.375;
        for offset in [0.01, 0.05, 0.2, 0.5] {
            let above = occupation.second_derivative(mu + offset, mu).unwrap();
            let below = occupation.second_derivative(mu - offset, mu).unwrap();
            assert!(above > 0.0);
            assert!(below < 0.0);
            let scale = above.abs().max(1.0);
            assert!(
                (above + below).abs() <= 1e-10 * scale,
                "offset {offset}: above {above}, below {below}"
            );
        }
        assert_eq!(occupation.second_derivative(mu, mu).unwrap(), 0.0);
    }

    #[test]
    fn second_derivative_preserves_thermal_tails() {
        let width = 0.1;
        let occupation = Occupation::FermiSmearing { width };
        let offset = 40.0 * width;
        let above = occupation.second_derivative(offset, 0.0).unwrap();
        let below = occupation.second_derivative(-offset, 0.0).unwrap();
        let expected = (-40.0_f64).exp() / (width * width);
        assert!(above > 0.0 && below < 0.0);
        assert!(above != 0.0 && below != 0.0);
        assert!((above - expected).abs() <= 1e-12 * expected);
        assert!((below + expected).abs() <= 1e-12 * expected);
    }

    #[test]
    fn minus_derivative_preserves_both_thermal_tails() {
        let width = 0.1;
        let occupation = Occupation::FermiSmearing { width };
        assert!((occupation.minus_derivative(0.0, 0.0).unwrap() - 0.25 / width).abs() < 1e-15);
        for tail_scale in [40.0, 60.0] {
            let offset = tail_scale * width;
            let above = occupation.minus_derivative(offset, 0.0).unwrap();
            let below = occupation.minus_derivative(-offset, 0.0).unwrap();
            let expected = (-tail_scale).exp() / width;
            assert!(above > 0.0 && below > 0.0);
            assert!(above != 0.0 && below != 0.0);
            assert!((above - expected).abs() <= 1e-12 * expected);
            assert!((below - expected).abs() <= 1e-12 * expected);
        }
    }
}
