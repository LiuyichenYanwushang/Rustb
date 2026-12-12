//! Frozen-field Keldysh–LKAG exchange, in eV with ℏ = 1.
//!
//! Prepare the static or full Sambe Hamiltonians once with [`Model::keldysh`]
//! or [`Driven::keldysh`]. [`Keldysh::exchange`] keeps the two torque directions
//! independent. It does **not** turn a nonconservative response into a Hermitian
//! magnon Hamiltonian. For an externally computed two-time evolution see
//! [`time_kernel`].
//!
//! For local Hermitian vertices `V_i^a = ∂H/∂e_i^a` the convention is
//! `H_spin = -Σ_(i≠j) e_iᵀ J_ij e_j` (ordered pairs). The retarded coefficient
//! is `i/2 Tr[V_i G^R_ij V_j G^<_ji + V_i G^<_ij V_j G^A_ji]`.
//! Using `G^<_ji = -G^<_ij†` and `G^A_ji = G^R_ij†` reduces this to
//! `Im Tr[V_i G^R_ij V_j G^<_ij†]`. Both equal-energy and reversed-time
//! contractions have these adjoint identities. With `V^x = σ_x Δ/2` the
//! trace includes both spin orders with the prefactor `i/8`, not `i/4`.
//!
//! Rustb uses `exp(+inΩt)` photon basis functions. Thus sector `n` has
//! diagonal shift `+nW` and samples the reservoir at **`E - nW`**, where
//! `W = ℏΩ`. This is the relabeling `n = -m` of a negative-exponent basis.
//! Integrate over **one** zone and trace all retained photon indices, without
//! dividing by the number of sectors or folding the reservoir energies.
//!
//! ```
//! use Rustb::prelude::*;
//! use ndarray::array;
//! let mut h = Model::<true,1>::new(array![[2.]], array![[0.], [0.5]], None)?;
//! h.set_onsite(&array![0.8, 0.8], SpinDirection::Z)?;
//! h.set_hop(-0.2, 0, 1, &array![0], None)?;
//! let solver = h.keldysh(&KMesh::new([1])?)?;
//! let bath = KeldyshBath::Fermi {
//!     gamma_ev: 0.06, mu_ev: 0., occupation: Occupation::ZeroTemperature,
//! };
//! let bonds = [ExchangeBond { i: 0, j: 1, r: [0] }];
//! let edges = EnergyGrid::new(-6., 6., 2401)?;
//! let result = solver.exchange(&bonds, &edges, &bath)?;
//! assert!(result[0].forward[[0,0]] < 0.);
//! # Ok::<(), TbError>(())
//! ```

use crate::error::check_array_size;
use crate::{
    CollinearModel, Driven, Floquet, FloquetTruncation, Gauge, KMesh, Model, RMatrixData, Result,
    TbError,
};
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::TAU;

mod bath;
mod time;
mod vertices;
pub use bath::KeldyshBath;
pub use time::{ExchangeMoments, TimeKernel, exchange_moments, time_kernel};
pub use vertices::SpinVertex;

/// A pair `(i,0) ← (j,R)`. Indices are zero-based atom indices, or physical
/// orbital indices for a model with no atoms. A self-pair at `R=0` is not a
/// cross response and would require a separate on-site contact term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExchangeBond<const DIM: usize> {
    pub i: usize,
    pub j: usize,
    pub r: [isize; DIM],
}

/// Directed cross-response tensors in eV. Rows label the receiving vertex,
/// columns the source. In a collinear +z reference the scalar LKAG response is
/// `forward[[0,0]]`. For antiparallel axes the default signed local splitting
/// gives the **rotation curvature**: divide by the relative alignment sign
/// before comparing with [`crate::Magnon::from_model`]. The longitudinal
/// component of a Cartesian vertex is not a third independent spin rotation.
#[derive(Clone, Debug)]
pub struct BondExchange<const DIM: usize> {
    pub bond: ExchangeBond<DIM>,
    /// `J_ij(R)`.
    pub forward: Array2<f64>,
    /// `J_ji(-R)` in reversed site order, not transposed.
    pub reverse: Array2<f64>,
}

impl<const DIM: usize> BondExchange<DIM> {
    /// Reciprocal part `(J_ij(R) + J_ji(-R)ᵀ)/2`, including any reciprocal DMI.
    pub fn reciprocal(&self) -> Array2<f64> {
        0.5 * &self.forward + 0.5 * &self.reverse.t()
    }

    /// Nonreciprocal part `(J_ij(R) - J_ji(-R)ᵀ)/2`, distinct from DMI.
    pub fn nonreciprocal(&self) -> Array2<f64> {
        0.5 * &self.forward - 0.5 * &self.reverse.t()
    }
}

/// Retarded and lesser Green functions, with `G^< = i⟨c†c⟩`.
/// At a mesh point the matrices are in lattice gauge, in the model's
/// `(spin, photon, orbital)` order. A real-space cross block may be rectangular.
#[derive(Clone, Debug)]
pub struct KeldyshGreen {
    pub retarded: Array2<C>,
    pub lesser: Array2<C>,
}

struct Site {
    indices: Vec<usize>,
    vertex: Option<SpinVertex>,
}

/// A prepared lattice-gauge Hamiltonian on a uniform k-mesh. Holds one dense
/// matrix per k, not an energy-by-k data cube. No chemical potential is
/// subtracted from the supplied Hamiltonian.
pub struct Keldysh<const DIM: usize> {
    shape: [usize; DIM],
    hams: Array3<C>,
    norb: usize,
    sectors: usize,
    photon_ev: Option<f64>,
    sites: Vec<Site>,
}

fn invalid(parameter: &'static str, message: impl Into<String>) -> TbError {
    TbError::InvalidResponseParameter {
        parameter,
        message: message.into(),
    }
}

fn finite(a: ArrayView2<'_, C>, name: &'static str) -> Result<()> {
    if a.iter().any(|z| !z.is_finite()) {
        return Err(invalid(name, "nonfinite matrix element"));
    }
    Ok(())
}

// The one-block contraction needs exact adjoints, and a roundoff-sized
// imaginary diagonal must not act as gain when Γ is small. Reject material
// mismatches before using a Hermitian representative of each accepted input.
fn hermitian(a: ndarray::ArrayViewMut2<'_, C>, name: &'static str) -> Result<()> {
    if a.nrows() == 0 || a.nrows() != a.ncols() {
        return Err(invalid(name, "expected a nonempty square matrix"));
    }
    finite(a.view(), name)?;
    let scale = a
        .iter()
        .fold(0_f64, |s, z| s.max(z.re.abs()).max(z.im.abs()));
    for ((i, j), &x) in a.indexed_iter() {
        if j <= i && (x - a[[j, i]].conj()).norm() > 1e-12 * scale {
            return Err(invalid(
                name,
                format!("matrix is not Hermitian at ({i},{j})"),
            ));
        }
    }
    restore_adjoint(a);
    Ok(())
}

// Only for validated adjoint pairs. A Fourier sum or a spin difference
// can vanish even when the individual terms have nonzero roundoff.
fn restore_adjoint(mut a: ndarray::ArrayViewMut2<'_, C>) {
    for i in 0..a.nrows() {
        a[[i, i]].im = 0.;
        for j in 0..i {
            let x = a[[i, j]];
            let y = a[[j, i]].conj();
            if x != y {
                let mean = 0.5 * x + 0.5 * y;
                a[[i, j]] = mean;
                a[[j, i]] = mean.conj();
            }
        }
    }
}

/// Energy-resolved `J_ij` before multiplication by `dE/(2π)`. Supply the
/// *same* directed block of both Green functions. This entry point also
/// accepts externally computed lesser functions and general self-energies.
pub fn exchange_integrand(i: &SpinVertex, j: &SpinVertex, g: &KeldyshGreen) -> Result<Array2<f64>> {
    check_blocks(i, j, &g.retarded, &g.lesser)?;
    let tensor = bubble(i, j, &g.retarded, &g.lesser).mapv(|z| z.im);
    check_tensor(&tensor)?;
    Ok(tensor)
}

fn check_blocks(i: &SpinVertex, j: &SpinVertex, a: &Array2<C>, b: &Array2<C>) -> Result<()> {
    let shape = (i.components[0].nrows(), j.components[0].nrows());
    if a.dim() != shape || b.dim() != shape {
        return Err(invalid(
            "green",
            format!("expected two blocks of shape {shape:?}"),
        ));
    }
    finite(a.view(), "green")?;
    finite(b.view(), "green")
}

fn check_tensor(tensor: &Array2<f64>) -> Result<()> {
    if tensor.dim() != (3, 3) || tensor.iter().any(|x| !x.is_finite()) {
        return Err(invalid("exchange", "expected a finite 3×3 tensor"));
    }
    Ok(())
}

// All nine traces from six products. The adjoint here is NOT a reverse
// retarded propagator: J_ji is evaluated with an independent block.
fn bubble(i: &SpinVertex, j: &SpinVertex, a: &Array2<C>, b: &Array2<C>) -> Array2<C> {
    let left = i.components.each_ref().map(|v| v.dot(a));
    let right = j.components.each_ref().map(|v| b.dot(v));
    Array2::from_shape_fn((3, 3), |(x, y)| {
        left[x]
            .iter()
            .zip(right[y].iter())
            .map(|(l, r)| *l * r.conj())
            .sum()
    })
}

impl<const DIM: usize, R: RMatrixData> Model<true, DIM, R> {
    /// Prepare stationary Keldysh exchange. In a spin-conserving reference
    /// the default vertices come from each atom's signed on-site `H↑ - H↓`.
    /// For spin mixing, supply the intended rigid local fields explicitly
    /// with [`Keldysh::set_vertex`]; an SOC term need not rotate with the spin.
    pub fn keldysh(&self, mesh: &KMesh<DIM>) -> Result<Keldysh<DIM>> {
        Keldysh::prepare(self, mesh, None)
    }
}

impl<const DIM: usize, R: RMatrixData> Driven<'_, Model<true, DIM, R>> {
    /// Prepare the full photon-space Dyson problem, not a van Vleck model.
    /// The automatic frozen vertices carry the Peierls phase between their
    /// own two state centres. The position coupling itself is not rotated.
    pub fn keldysh(&self, mesh: &KMesh<DIM>, trunc: &FloquetTruncation) -> Result<Keldysh<DIM>> {
        Keldysh::prepare(self.model, mesh, Some((self.drive, trunc)))
    }
}

impl<const DIM: usize, R: RMatrixData> CollinearModel<DIM, R> {
    /// Stationary exchange using both channels in a common Wannier gauge.
    pub fn keldysh(&self, mesh: &KMesh<DIM>) -> Result<Keldysh<DIM>> {
        self.to_spinful()?.keldysh(mesh)
    }
}

impl<const DIM: usize, R: RMatrixData> Driven<'_, CollinearModel<DIM, R>> {
    /// Combine both channels (including their individual centres) before
    /// building the Sambe problem. Corresponding orbital gauges are required.
    pub fn keldysh(&self, mesh: &KMesh<DIM>, trunc: &FloquetTruncation) -> Result<Keldysh<DIM>> {
        self.model
            .to_spinful()?
            .driven(self.drive)
            .keldysh(mesh, trunc)
    }
}

// A coarse mesh can hide an unpaired or non-Hermitian hopping. Check before
// applying the field, including for models whose Sambe builder pairs blocks.
fn validate_hoppings<const DIM: usize, R: RMatrixData>(
    model: &Model<true, DIM, R>,
) -> Result<usize> {
    let mut rows = std::collections::BTreeMap::new();
    for (p, r) in model.hamR.outer_iter().enumerate() {
        let vector: [isize; DIM] = std::array::from_fn(|a| r[a]);
        if vector.contains(&isize::MIN) || rows.insert(vector, p).is_some() {
            return Err(invalid("hamR", "translations must be unique and negatable"));
        }
    }
    for (r, &p) in &rows {
        let q =
            *rows
                .get(&r.map(|x| -x))
                .ok_or_else(|| TbError::MissingHermitianConjugateHopping {
                    r: model.hamR.row(p).to_owned(),
                })?;
        if p <= q {
            model.floquet_hopping_pair_exact(p, Some(q))?;
        }
    }
    rows.get(&[0; DIM])
        .copied()
        .ok_or_else(|| invalid("hamR", "missing on-site block"))
}

impl<const DIM: usize> Keldysh<DIM> {
    fn prepare<R: RMatrixData>(
        model: &Model<true, DIM, R>,
        mesh: &KMesh<DIM>,
        field: Option<(&crate::FloquetDrive, &FloquetTruncation)>,
    ) -> Result<Self> {
        model.validate()?;
        let origin = validate_hoppings(model)?;
        let norb = model.norb();
        let sectors = match field {
            Some((_, t)) => t.n_sector()?,
            None => 1,
        };
        check_array_size::<C>(&[mesh.nrows(), model.nsta(), sectors, model.nsta(), sectors])?;
        // lax's LU wrapper checks length with an i32 rows × columns product.
        let dim = model.nsta() * sectors;
        if i32::try_from(dim * dim).is_err() {
            return Err(invalid(
                "basis",
                "Dyson matrix exceeds the LU backend's i32 element count",
            ));
        }
        let mut hams = match field {
            Some((drive, trunc)) => model
                .driven(drive)
                .sambe(trunc)?
                .hamiltonian(crate::on(mesh), Gauge::Lattice)?,
            None => model.hamiltonian(crate::on(mesh), Gauge::Lattice)?,
        };
        for h in hams.outer_iter_mut() {
            // The real-space input was checked pairwise, and hamiltonian()
            // already checked every Fourier sum for nonfinite entries.
            restore_adjoint(h);
        }

        let collinear = model
            .ham
            .indexed_iter()
            .all(|((_, a, b), &v)| a / norb == b / norb || v == C::default());
        let groups: Vec<Vec<usize>> = if model.atoms.is_empty() {
            (0..norb).map(|a| vec![a]).collect()
        } else {
            model
                .atoms
                .iter()
                .map(|atom| atom.orbitals().iter().map(|o| o.index()).collect())
                .collect()
        };
        let mut sites = Vec::with_capacity(groups.len());
        for orbs in groups {
            let n = orbs.len();
            let indices = (0..2 * sectors)
                .flat_map(|s| orbs.iter().map(move |&o| s * norb + o))
                .collect();
            let vertex = if collinear && n != 0 {
                let mut delta = Array2::from_shape_fn((n, n), |(a, b)| {
                    model.ham[[origin, orbs[a], orbs[b]]]
                        - model.ham[[origin, norb + orbs[a], norb + orbs[b]]]
                });
                finite(delta.view(), "delta")?;
                restore_adjoint(delta.view_mut());
                let bare = SpinVertex::splitting(&delta)?;
                Some(if let Some((drive, trunc)) = field {
                    let centre = |s: usize| model.orb.row(s / n * norb + orbs[s % n]);
                    bare.sambe_links(drive, trunc, |i, j| {
                        crate::floquet::link_displacement_cartesian(
                            &model.lat,
                            centre(i),
                            centre(j),
                            model.hamR.row(origin),
                        )
                    })?
                } else {
                    bare
                })
            } else {
                None
            };
            sites.push(Site { indices, vertex });
        }
        Ok(Self {
            shape: *mesh.shape(),
            hams,
            norb,
            sectors,
            photon_ev: field.map(|(d, _)| d.omega0_ev),
            sites,
        })
    }

    /// Replace one site's three local derivatives in the **working basis**.
    /// Order is `(spin, photon, orbital within atom)`; omit the photon axis
    /// for a static problem. Use [`SpinVertex::sambe`] for bare local operators
    /// or [`SpinVertex::new`] for explicit periodic, possibly off-diagonal blocks.
    pub fn set_vertex(&mut self, site: usize, vertex: SpinVertex) -> Result<()> {
        let target = self
            .sites
            .get_mut(site)
            .ok_or_else(|| invalid("site", "invalid site index"))?;
        if vertex.components[0].nrows() != target.indices.len() {
            return Err(invalid(
                "vertex",
                format!("site {site} requires {} states", target.indices.len()),
            ));
        }
        target.vertex = Some(vertex);
        Ok(())
    }

    /// The on-site derivatives in the working basis.
    pub fn vertex(&self, site: usize) -> Result<&SpinVertex> {
        let s = self
            .sites
            .get(site)
            .ok_or_else(|| invalid("site", format!("invalid site index {site}")))?;
        if s.indices.is_empty() {
            return Err(invalid("site", format!("site {site} has no orbitals")));
        }
        s.vertex.as_ref().ok_or_else(|| {
            invalid(
                "vertex",
                format!("spin mixing: supply set_vertex for site {site}"),
            )
        })
    }

    /// Solve the Dyson equations at one mesh row and real energy in eV.
    /// In a driven calculation use the first zone `[-W/2, W/2)`.
    pub fn green(
        &self,
        k_index: usize,
        energy_ev: f64,
        bath: &KeldyshBath<'_>,
    ) -> Result<KeldyshGreen> {
        if k_index >= self.hams.len_of(Axis(0)) {
            return Err(invalid("k_index", "out of range"));
        }
        self.check_energy(energy_ev)?;
        bath.prepare(energy_ev, self.norb, self.sectors, self.photon_ev)?
            .green(self.hams.index_axis(Axis(0), k_index))
    }

    fn check_energy(&self, e: f64) -> Result<()> {
        if !e.is_finite()
            || self
                .photon_ev
                .is_some_and(|w| crate::floquet::fold_quasienergy(e, w) != e)
        {
            return Err(invalid(
                "energy_ev",
                "expected a finite energy in the integration zone",
            ));
        }
        Ok(())
    }

    /// Integrate all requested bonds in input order, sharing each Dyson solve.
    /// `edges` are strictly increasing bin **edges** (an [`EnergyGrid`](crate::EnergyGrid)
    /// or a nonuniform array); evaluate at the midpoint of each bin. A static
    /// window must resolve the linewidth and include the occupied tails. A
    /// Floquet window must run exactly from `-W/2` to `+W/2`; check convergence
    /// in photon cutoff as well. Real-space sampling requires `2|R_d| < N_d`.
    ///
    /// The Fourier transform of each Green function precedes multiplication.
    /// Parallelism is over energy ranges, serial with reference Netlib. Use a
    /// single BLAS thread per worker and pure, thread-safe filling functions.
    pub fn exchange(
        &self,
        bonds: &[ExchangeBond<DIM>],
        edges: &Array1<f64>,
        bath: &KeldyshBath<'_>,
    ) -> Result<Vec<BondExchange<DIM>>> {
        if bonds.is_empty() {
            return Err(invalid("bonds", "at least one exchange bond is required"));
        }
        if edges.len() < 2 || edges.iter().any(|e| !e.is_finite()) {
            return Err(invalid("edges", "need at least two finite energy edges"));
        }
        if let Some(w) = self.photon_ev {
            let half = 0.5 * w;
            if 2. * half != w
                || (edges[0] + half).abs() > 8. * f64::EPSILON * w
                || (edges[edges.len() - 1] - half).abs() > 8. * f64::EPSILON * w
            {
                return Err(invalid(
                    "edges",
                    "Floquet exchange needs exactly one zone [-W/2,W/2]",
                ));
            }
        }
        let n = edges.len() - 1;
        for p in 0..n {
            let width = edges[p + 1] - edges[p];
            let mid = edges[p] + 0.5 * width;
            if !width.is_finite() || width / TAU <= 0. || !(edges[p] < mid && mid < edges[p + 1]) {
                return Err(invalid(
                    "edges",
                    "each increasing bin must have a representable midpoint and weight",
                ));
            }
            self.check_energy(mid)?;
        }
        let nk = self.hams.len_of(Axis(0));
        check_array_size::<C>(&[bonds.len(), nk])?;
        let mut pairs = Vec::with_capacity(bonds.len());
        for &bond in bonds {
            if bond.i == bond.j && bond.r == [0; DIM] {
                return Err(invalid(
                    "bond",
                    "on-site self-response is not a cross exchange",
                ));
            }
            let vi = self.vertex(bond.i)?;
            let vj = self.vertex(bond.j)?;
            let phases = bond.phases(self.shape, nk)?;
            pairs.push(Pair {
                i: &self.sites[bond.i].indices,
                j: &self.sites[bond.j].indices,
                vi,
                vj,
                phases,
            });
        }
        let integrate = |range: std::ops::Range<usize>| -> Result<Vec<BondExchange<DIM>>> {
            let mut result: Vec<_> = bonds
                .iter()
                .map(|&bond| BondExchange {
                    bond,
                    forward: Array2::zeros((3, 3)),
                    reverse: Array2::zeros((3, 3)),
                })
                .collect();
            let mut buffers: Vec<_> = pairs
                .iter()
                .map(|p| {
                    (
                        KeldyshGreen::zeros(p.i.len(), p.j.len()),
                        KeldyshGreen::zeros(p.j.len(), p.i.len()),
                    )
                })
                .collect();
            for bin in range {
                let width = edges[bin + 1] - edges[bin];
                let energy = edges[bin] + 0.5 * width;
                let injection = bath.prepare(energy, self.norb, self.sectors, self.photon_ev)?;
                for (ij, ji) in &mut buffers {
                    ij.clear();
                    ji.clear();
                }
                for (k, h) in self.hams.outer_iter().enumerate() {
                    let g = injection.green(h)?;
                    for (p, (ij, ji)) in pairs.iter().zip(&mut buffers) {
                        ij.add_block(&g, p.i, p.j, p.phases[k]);
                        ji.add_block(&g, p.j, p.i, p.phases[k].conj());
                    }
                }
                for ((p, (ij, ji)), out) in pairs.iter().zip(&buffers).zip(&mut result) {
                    out.forward
                        .scaled_add(width / TAU, &exchange_integrand(p.vi, p.vj, ij)?);
                    out.reverse
                        .scaled_add(width / TAU, &exchange_integrand(p.vj, p.vi, ji)?);
                }
            }
            Ok(result)
        };
        let workers = if crate::query::PARALLEL_LINALG {
            rayon::current_num_threads().min(n)
        } else {
            1
        };
        let mut result = if workers == 1 {
            integrate(0..n)?
        } else {
            let chunk = n.div_ceil(workers);
            let ranges: Vec<_> = (0..n)
                .step_by(chunk)
                .map(|start| start..n.min(start + chunk))
                .collect();
            let partials: Vec<_> = ranges.into_par_iter().map(integrate).collect();
            let mut result = Vec::new();
            for part in partials {
                let part = part?;
                if result.is_empty() {
                    result = part;
                } else {
                    for (sum, add) in result.iter_mut().zip(part) {
                        sum.forward += &add.forward;
                        sum.reverse += &add.reverse;
                    }
                }
            }
            result
        };
        for out in &mut result {
            check_tensor(&out.forward)?;
            check_tensor(&out.reverse)?;
        }
        Ok(result)
    }
}

struct Pair<'a> {
    i: &'a [usize],
    j: &'a [usize],
    vi: &'a SpinVertex,
    vj: &'a SpinVertex,
    phases: Vec<C>,
}

impl<const DIM: usize> ExchangeBond<DIM> {
    // Each reciprocal point contributes once to each real-space propagator.
    // Reduce integer phases before conversion; the last mesh axis is fastest.
    fn phases(self, shape: [usize; DIM], nk: usize) -> Result<Vec<C>> {
        if self
            .r
            .iter()
            .zip(shape)
            .any(|(r, n)| r.unsigned_abs() > (n - 1) / 2)
        {
            return Err(invalid(
                "bond.r",
                "translation outside the unaliased mesh box (2|R| < N required)",
            ));
        }
        Ok((0..nk)
            .map(|mut k| {
                let mut dot = 0.;
                for d in (0..DIM).rev() {
                    let n = shape[d];
                    let phase = ((k % n) as i128 * self.r[d] as i128) % n as i128;
                    dot += phase as f64 / n as f64;
                    k /= n;
                }
                C::from_polar(1. / nk as f64, -TAU * dot)
            })
            .collect())
    }
}

impl KeldyshGreen {
    fn zeros(n: usize, m: usize) -> Self {
        Self {
            retarded: Array2::zeros((n, m)),
            lesser: Array2::zeros((n, m)),
        }
    }
    fn clear(&mut self) {
        self.retarded.fill(C::default());
        self.lesser.fill(C::default());
    }
    fn add_block(&mut self, g: &Self, rows: &[usize], cols: &[usize], phase: C) {
        for (i, &r) in rows.iter().enumerate() {
            for (j, &c) in cols.iter().enumerate() {
                self.retarded[[i, j]] += phase * g.retarded[[r, c]];
                self.lesser[[i, j]] += phase * g.lesser[[r, c]];
            }
        }
    }
}
