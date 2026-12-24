import numpy as np
import pytest
from scipy.constants import epsilon_0 as eps0
from scipy.constants import mu_0 as mu0

import meow as mw

X_UNIFORM = np.linspace(-1.5, 1.5, 71)
Y_UNIFORM = np.linspace(-1.2, 1.4, 71)
X_GRADED = np.concatenate(
    [np.linspace(-1.5, -0.6, 8), np.linspace(-0.5, 0.5, 51), np.linspace(0.6, 1.5, 11)]
)
Y_GRADED = np.concatenate(
    [np.linspace(-1.2, -0.3, 8), np.linspace(-0.2, 0.4, 41), np.linspace(0.5, 1.4, 11)]
)

FIELDS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _cross_section(
    mesh: mw.Mesh2D, wl: float = 1.55, core: mw.Material = mw.silicon
) -> mw.CrossSection:
    def box(x: float, y_min: float, y_max: float) -> mw.Box:
        return mw.Box(x_min=-x, x_max=x, y_min=y_min, y_max=y_max, z_min=0, z_max=1)

    cell = mw.Cell(
        structures=[
            mw.Structure(
                geometry=box(3, -3, 3), material=mw.silicon_oxide, mesh_order=2
            ),
            mw.Structure(geometry=box(0.25, 0, 0.22), material=core, mesh_order=1),
        ],
        mesh=mesh,
        z_min=0,
        z_max=1,
    )
    return mw.CrossSection.from_cell(cell=cell, env=mw.Environment(wl=wl))


def _constant_mode(mesh: mw.Mesh2D, *fields: str) -> mw.Mode:
    """A mode in vacuum with the given field components equal to one everywhere."""
    cs = mw.CrossSection(structures=[], mesh=mesh, env=mw.Environment())
    shape = (len(mesh.x_), len(mesh.y_))
    values = {f: np.full(shape, float(f in fields), dtype=complex) for f in FIELDS}
    return mw.Mode(cs=cs, neff=1.0, **values)


def _finite_difference_group_index(
    mesh: mw.Mesh2D, core: mw.Material, num_modes: int
) -> np.ndarray:
    """ng = d(neff * k) / dk, from solving the modes at two wavelengths."""
    wls = (1.549, 1.551)
    lo, hi = (
        np.array(
            [
                np.real(m.neff)
                for m in mw.compute_modes(
                    _cross_section(mesh, wl, core), num_modes=num_modes
                )
            ]
        )
        for wl in wls
    )
    return (lo / wls[0] - hi / wls[1]) / (1 / wls[0] - 1 / wls[1])


@pytest.mark.parametrize("field", FIELDS)
def test_energy_is_integrated_over_non_uniform_mesh(field: str) -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)
    mode = _constant_mode(mesh, field)
    # Components on the mesh lines have no sample on the last line, so the half cell
    # next to it is not covered.
    x_max = mesh.x[-1] if field in ("Ex", "Hy", "Hz") else mesh.x_[-1]
    y_max = mesh.y[-1] if field in ("Ey", "Hx", "Hz") else mesh.y_[-1]
    area = (x_max - mesh.x[0]) * (y_max - mesh.y[0])

    electric = 0.5 * eps0 * area if field.startswith("E") else 0.0
    magnetic = 0.5 * mu0 * area if field.startswith("H") else 0.0

    assert mw.electric_energy(mode) == pytest.approx(electric)
    assert mw.magnetic_energy(mode) == pytest.approx(magnetic)
    assert mw.energy(mode) == pytest.approx(electric + magnetic)


def test_electric_and_magnetic_energy_are_equal_on_non_uniform_mesh() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)

    for mode in mw.compute_modes(_cross_section(mesh), num_modes=2):
        ratio = mw.electric_energy(mode) / mw.magnetic_energy(mode)
        assert ratio == pytest.approx(1, abs=1e-6)


def test_energy_of_interpolated_mode_uses_the_interpolated_location() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)
    mode = _constant_mode(mesh, "Ex").model_copy(update={"interpolation": "Hz"})

    area = (mesh.x[-1] - mesh.x[0]) * (mesh.y[-1] - mesh.y[0])
    assert mw.electric_energy(mode) == pytest.approx(0.5 * eps0 * area)


def test_te_fraction_weighs_cells_by_area() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)
    mode = _constant_mode(mesh, "Ex", "Hx")
    # Ex is only non-zero in the coarse region and Hx in the fine region.
    coarse = np.abs(mesh.x_) > 0.5
    mode = mode.model_copy(
        update={
            "Ex": mode.Ex * coarse[:, None] / np.sqrt(eps0),
            "Hx": mode.Hx * ~coarse[:, None] / np.sqrt(mu0),
        }
    )

    # The coarse region is twice as wide, although it has much fewer cells.
    assert mw.te_fraction(mode) == pytest.approx(2 / 3, abs=0.02)


def test_pml_fraction_weighs_cells_by_area() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED, num_pml=(7, 7))
    mode = _constant_mode(mesh, "Hz")

    inner = (mesh.x[-8] - mesh.x[7]) * (mesh.y[-8] - mesh.y[7])
    total = (mesh.x[-1] - mesh.x[0]) * (mesh.y[-1] - mesh.y[0])
    assert mw.pml_fraction(mode) == pytest.approx(1 - inner / total)


@pytest.mark.parametrize(
    ("mesh_kwargs", "core"),
    [
        ({"x": X_UNIFORM, "y": Y_UNIFORM}, mw.silicon),
        ({"x": X_GRADED, "y": Y_GRADED}, mw.silicon),
        ({"x": X_UNIFORM, "y": Y_UNIFORM, "num_pml": (8, 8)}, mw.silicon),
        ({"x": X_GRADED, "y": Y_GRADED}, mw.IndexMaterial(name="lossy", n=3.4 + 0.05j)),
        ({"x": X_GRADED, "y": Y_GRADED, "bend_radius": 3, "bend_axis": 0}, mw.silicon),
        ({"x": X_GRADED, "y": Y_GRADED, "bend_radius": -3, "bend_axis": 1}, mw.silicon),
    ],
    ids=["uniform", "graded", "pml", "lossy", "bend_in_y", "bend_in_x"],
)
def test_group_index_matches_finite_difference(
    mesh_kwargs: dict, core: mw.Material
) -> None:
    mesh = mw.Mesh2D(**mesh_kwargs)
    # the second mode of a bend this tight is not guided by the core
    num_modes = 1 if "bend_radius" in mesh_kwargs else 2

    modes = mw.compute_modes(_cross_section(mesh, core=core), num_modes=num_modes)
    actual = [mode.group_index for mode in modes]

    expected = _finite_difference_group_index(mesh, core, num_modes)
    np.testing.assert_allclose(actual, expected, rtol=1e-4)


def test_group_index_includes_material_dispersion() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)
    mode = mw.compute_modes(_cross_section(mesh), num_modes=1)[0]
    n = mw.silicon(mode.env)
    constant = mw.IndexMaterial(name="constant_index", n=float(np.real(n)))
    cs = _cross_section(mesh, core=constant)
    undispersive = mw.compute_modes(cs, num_modes=1)[0]

    assert undispersive.neff == pytest.approx(mode.neff)
    assert mode.group_index > undispersive.group_index + 0.01


def test_group_index_does_not_depend_on_normalization() -> None:
    mesh = mw.Mesh2D(x=X_GRADED, y=Y_GRADED)
    mode = mw.compute_modes(_cross_section(mesh), num_modes=1)[0]
    expected = mode.group_index

    assert (mode * (0.3 - 2j)).group_index == pytest.approx(expected)
    # Some backends return E and H in units for which eps0 = mu0 = 1.
    scaled = {f: getattr(mode, f) * np.sqrt(mu0 / eps0) for f in ("Hx", "Hy", "Hz")}
    assert mode.model_copy(update=scaled).group_index == pytest.approx(expected)


def test_group_index_rejects_unsupported_modes() -> None:
    mode = _constant_mode(mw.Mesh2D(x=X_GRADED, y=Y_GRADED), "Ex", "Hy")
    with pytest.raises(ValueError, match="interpolated"):
        _ = mode.interpolate("Ez").group_index

    mode = _constant_mode(mw.Mesh2D(x=X_GRADED, y=Y_GRADED, angle_theta=0.1), "Ex")
    with pytest.raises(NotImplementedError, match="angle_theta"):
        _ = mode.group_index
