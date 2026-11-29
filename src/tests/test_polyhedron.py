"""Tests for slicing triangle meshes into MEOW cross sections."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
import trimesh
from pydantic import ValidationError

import meow as mw

# indicates whether to show visualizations. Set to true if run directly from Python
# instead of from within pytest.
show = False


def test_polyhedron_cell_cross_section_preserves_holes():
    outer = shapely.box(2, 3, 12, 13)
    holes = [shapely.box(3, 4, 6, 7), shapely.box(7, 8, 11, 12)]
    footprint = outer.difference(shapely.union_all(holes))
    mesh = trimesh.creation.extrude_polygon(footprint, height=2)
    structure = mw.Structure(
        geometry=mw.Polyhedron(mesh=mesh), material=mw.silicon, mesh_order=2
    )
    cell = mw.Cell(
        structures=[structure],
        mesh=mw.Mesh2D(x=np.linspace(1, 13, 49), y=np.linspace(2, 14, 49)),
        z_min=0,
        z_max=2,
    )
    restored = mw.Cell.model_validate_json(cell.model_dump_json())
    xsec = mw.CrossSection.from_cell(cell=restored, env=mw.Environment())
    if show:
        mw.visualize([structure])
        _, ax = plt.subplots()
        mw.visualize(restored, ax=ax, show=show)
        _, ax = plt.subplots()
        mw.visualize(xsec, ax=ax, show=show)

    assert len(xsec.structures) == 1
    sliced_structure_2d = xsec.structures[0]
    assert sliced_structure_2d.material == mw.silicon
    assert sliced_structure_2d.mesh_order == 2
    assert isinstance(sliced_structure_2d.geometry, mw.Polygon2D)
    assert sliced_structure_2d.geometry._shapely_polygon().equals(footprint)
    n = xsec.n_full()
    for x, y in [(4, 5), (9, 10)]:
        sample = (xsec.mesh.X_full == x) & (xsec.mesh.Y_full == y)
        assert sample.any()
        assert np.all(n[sample] == 1)
    solid = (xsec.mesh.X_full == 6.5) & (xsec.mesh.Y_full == 7.5)
    assert solid.any()
    assert np.all(n[solid] != 1)

    for z in (0, 2):
        projected_2d_structures = structure._project(z)
        assert len(projected_2d_structures) == 1
        cap = projected_2d_structures[0]
        assert cap.geometry._shapely_polygon().equals(footprint)
    assert structure._project(-1) == []
    assert structure._project(3) == []


def test_polyhedron_slice_contains_nested_island_and_disconnected_solid():
    shells = [
        trimesh.creation.box(extents=(side_length, side_length, side_length))
        for side_length in (10, 6, 2)
    ]
    separate = trimesh.creation.box(extents=(1, 1, 1)).apply_translation((12, 0, 0))
    geometry = mw.Polyhedron(mesh=trimesh.util.concatenate([*shells, separate]))
    geometries_2d = geometry._project(0)
    assert len(geometries_2d) == 3
    expected = shapely.box(-5, -5, 5, 5).difference(shapely.box(-3, -3, 3, 3))
    expected = expected.union(shapely.box(-1, -1, 1, 1))
    expected = expected.union(shapely.box(11.5, -0.5, 12.5, 0.5))
    assert shapely.union_all([s._shapely_polygon() for s in geometries_2d]).equals(
        expected
    )
    if show:
        structure = mw.Structure(geometry=geometry, material=mw.silicon)
        mw.visualize([structure])
        cell = mw.Cell(
            structures=[structure],
            mesh=mw.Mesh2D(x=np.linspace(-6, 14, 161), y=np.linspace(-6, 6, 97)),
            z_min=-0.5,
            z_max=0.5,
        )
        _, ax = plt.subplots()
        ax.set_title("Nested cavity, solid island, and disconnected solid at z = 0")
        mw.visualize(cell, ax=ax, show=show)


def test_polyhedron_slices_oblique_faces():
    geometry = mw.Polyhedron(
        vertices=[[2, 3, 0], [6, 3, 0], [2, 7, 0], [2, 3, 4]],
        faces=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
    (section,) = geometry._project(2)
    assert section._shapely_polygon().equals(shapely.Polygon([(2, 3), (4, 3), (2, 5)]))
    assert geometry._project(4) == []
    if show:
        mw.visualize(geometry)
        _, ax = plt.subplots()
        ax.set_title("Oblique face slice at z = 2")
        mw.visualize(section, ax=ax, show=show)


def test_polyhedron_slices_nearly_parallel_edge():
    geometry = mw.Polyhedron(
        vertices=[[0, 0, -1e-15], [2, 0, 1e-15], [0, 2, -1], [0, 0, 1]],
        faces=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
    (section,) = geometry._project(0)
    assert section._shapely_polygon().area == pytest.approx(1)


def test_polyhedron_rejects_open_mesh():
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    with pytest.raises(
        ValidationError, match="every edge must be shared by exactly two faces"
    ):
        mw.Polyhedron(mesh=mesh)


def test_polyhedron_rejects_two_sided_triangle():
    with pytest.raises(ValidationError, match="at least four triangular faces"):
        mw.Polyhedron(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            faces=[[0, 1, 2], [0, 2, 1]],
        )


def main() -> None:
    global show  # noqa: PLW0603
    show = True
    test_polyhedron_cell_cross_section_preserves_holes()
    test_polyhedron_slice_contains_nested_island_and_disconnected_solid()
    test_polyhedron_slices_oblique_faces()
    test_polyhedron_slices_nearly_parallel_edge()
    test_polyhedron_rejects_open_mesh()
    test_polyhedron_rejects_two_sided_triangle()


if __name__ == "__main__":
    # If run directly instead of from within pytest, run all tests and show
    # visualizations.
    main()
