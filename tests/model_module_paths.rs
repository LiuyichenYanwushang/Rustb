use Rustb::model::utils;
use Rustb::prelude::*;
use Rustb::{find_R, remove_col, remove_row};
use ndarray::array;

#[test]
fn model_utilities_are_available_by_module_and_at_root() {
    let values = array![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
    for (find, drop_col, drop_row) in [
        (find_R, remove_col, remove_row),
        (utils::find_R, utils::remove_col, utils::remove_row),
    ] {
        assert_eq!(find(&values, &array![4, 5, 6]), Some(1));
        assert_eq!(find(&values, &array![0, 0, 0]), None);
        assert_eq!(drop_col(values.clone(), 1), array![[1, 3], [4, 6], [7, 9]]);
        assert_eq!(drop_row(values.clone(), 1), array![[1, 2, 3], [7, 8, 9]]);
    }
}

#[test]
fn prelude_covers_the_model_to_observable_workflow() -> Result<()> {
    let mut model = Model::<true, 2>::new(array![[1., 0.], [0., 1.]], array![[0., 0.]], None)?;
    model.set_onsite(&array![1.], Some(SpinDirection::Z))?;
    let path = model.kpath(&array![[0., 0.], [0.5, 0.], [0.5, 0.5]], 11)?;
    let bands = model.energies(on(&path).parallel())?;
    let states = model.eigenpairs(at(&path.row(0)))?;
    assert_eq!(states.energies, bands.row(0));
    let spin = model.spin(SpinDirection::Z)?;
    let expectation = states.expectation(&spin)?;
    assert!(expectation[0].re < 0. && expectation[1].re > 0.);
    let mesh = KMesh::new([7, 5])?;
    let grid = EnergyGrid::new(-3., 3., 101)?;
    let (energies, density) = model.dos(&mesh, &grid, 0.1)?;
    assert_eq!(&energies, grid.values());
    assert!(density.iter().all(|&x| x.is_finite() && x >= 0.));
    Ok(())
}
