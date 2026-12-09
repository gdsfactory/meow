"""Cross-section tests for gdsfactory LayerStack extrusion."""

import gdsfactory as gf
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer

import meow as mw

gf.gpdk.PDK.activate()

CORE = (1, 0)
CUT = (2, 0)
MATERIALS: dict[str, mw.Material] = {"Si": mw.silicon, "oxide": mw.silicon_oxide}

# Show plots only when running this file directly.
show = False


def _extrude(component: gf.Component, **levels: LayerLevel) -> list[mw.Structure3D]:
    structures = mw.extrude_gdsf_layer_stack(
        component, LayerStack(layers=levels), MATERIALS
    )
    if show:
        mw.visualize(component)
        if structures:
            mw.visualize(structures)
    return structures


def _cell(structures: list[mw.Structure3D], z: float) -> mw.Cell:
    axis = np.arange(-2, 11, 0.05)
    cell = mw.Cell(
        structures=structures,
        z_min=z - 0.25,
        z_max=z + 0.25,
        mesh=mw.Mesh2D(x=axis, y=axis),
    )
    if show:
        _, ax = plt.subplots()
        ax.set_title(f"Cell at propagation z = {z:g} µm")
        mw.visualize(cell, ax=ax, show=show)
    return cell


def test_oblique_sidewall_cut_has_two_different_slopes():
    component = gf.Component()
    component.add_polygon([(0, 0), (6, 0), (6, 8), (0, 2)], layer=CORE)
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=CORE,
            material="Si",
            zmin=0,
            thickness=1,
            sidewall_angle=45,
        ),
    )
    (section,) = _cell(structures, z=3).structures_2d

    # Layout y becomes MEOW x. At layout x=3, the two edges are at y=0 and y=5.
    # At height h, inset by h normal to each edge: y=h and y=5-sqrt(2)*h.
    expected = shapely.Polygon([(0, 0), (5, 0), (5 - np.sqrt(2), 1), (1, 1)])
    actual = section.geometry._shapely_polygon()
    # Manifold3D 2.3 exports float32 mesh vertices.
    assert actual.symmetric_difference(expected).area < 1e-6
    assert len(_cell(structures, z=7).structures_2d) == 0


def test_derived_layers_resolve_hierarchical_masks_and_mesh_order():
    component = gf.Component()
    (component << gf.components.rectangle((8, 6), layer=CORE)).move((1, 1))
    (component << gf.components.rectangle((2, 2), layer=CUT)).move((4, 3))
    output = LogicalLayer(layer=(101, 0))
    structures = _extrude(
        component,
        etched=LayerLevel(
            layer=LogicalLayer(layer=CORE) - LogicalLayer(layer=CUT),
            derived_layer=output,
            material="Si",
            zmin=0,
            thickness=2,
            width_to_z=0.5,
            sidewall_angle=45,
            mesh_order=1,
        ),
        fill=LayerLevel(
            layer=LogicalLayer(layer=CORE) & LogicalLayer(layer=CUT),
            derived_layer=output,
            material="oxide",
            zmin=0,
            thickness=2,
            mesh_order=9,
        ),
    )

    xsec = mw.CrossSection.from_cell(cell=_cell(structures, z=5), env=mw.Environment())
    if show:
        _, ax = plt.subplots()
        mw.visualize(xsec, ax=ax, show=show)
    # The middle of the cut is filled by oxide at mask width. Near the base,
    # the sloped Si and oxide overlap at x=3.5, where Si has priority.
    for x, y, material in [(4, 1, mw.silicon_oxide), (3.5, 0.25, mw.silicon)]:
        sample = np.isclose(xsec.mesh.X_full, x) & np.isclose(xsec.mesh.Y_full, y)
        assert sample.any()
        assert np.allclose(xsec.n_full()[sample], material(xsec.env))
    assert (101, 0) not in component.get_polygons(by="tuple")


def test_bias_profile_encloses_a_hole():
    component = gf.Component()
    component << gf.components.rectangle((6, 6), layer=CORE)
    (component << gf.components.rectangle((6, 1), layer=CUT)).dmove((0, 2.5))
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=LogicalLayer(layer=CORE) - LogicalLayer(layer=CUT),
            derived_layer=LogicalLayer(layer=(101, 0)),
            material="Si",
            zmin=0,
            thickness=2,
            z_to_bias=([0, 0.5, 1], [1, 0, 1]),
        ),
    )
    structures_2d = _cell(structures, z=3).structures_2d
    assert len(structures_2d) == 1
    structure_2d = structures_2d[0]
    polygon = structure_2d.geometry._shapely_polygon()
    assert len(polygon.interiors) == 1

    assert polygon.covers(shapely.Point(3, 0.4))
    assert not polygon.covers(shapely.Point(3, 1))
    assert polygon.covers(shapely.Point(3, 1.6))

    expected_hole = shapely.Polygon([(3, 0.5), (3.5, 1), (3, 1.5), (2.5, 1)])
    hole = shapely.Polygon(polygon.interiors[0])
    assert hole.symmetric_difference(expected_hole).area < 1e-6


def test_bias_profile_slice_parallel_to_slit():
    # this test failed at a previous implementation of slicing,
    # because trimesh did not like edges parallel to the slice plane
    component = gf.Component()
    component << gf.components.rectangle((6, 6), layer=CORE)
    (component << gf.components.rectangle((1, 6), layer=CUT)).move((2.5, 0))
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=LogicalLayer(layer=CORE) - LogicalLayer(layer=CUT),
            derived_layer=LogicalLayer(layer=(101, 0)),
            material="Si",
            zmin=0,
            thickness=2,
            z_to_bias=([0, 0.5, 1], [1, -1, 1]),
        ),
    )
    # At z=3, the endpoints of a nearly parallel triangle edge straddle the
    # slice plane. Trimesh's old slicing path detected the crossing, then
    # rejected the edge as effectively parallel and raised an AssertionError.
    sections = _cell(structures, z=3).structures_2d
    lower, upper = sorted(
        (section.geometry._shapely_polygon() for section in sections),
        key=lambda polygon: polygon.bounds[1],
    )
    assert lower.covers(shapely.Point(3, 0.125))
    assert upper.covers(shapely.Point(3, 1.875))
    assert lower.bounds[3] == pytest.approx(0.25)
    assert upper.bounds[1] == pytest.approx(1.75)


def test_background_exclusions_and_anisotropic_bias():
    component = gf.Component()
    component << gf.components.rectangle((8, 6), layer=CORE)
    (component << gf.components.rectangle((2, 2), layer=CUT)).move((2, 2))
    level = LayerLevel(
        layer=(103, 0),
        material="oxide",
        background=True,
        background_exclude_layers=[CUT],
        zmin=-1,
        thickness=1,
        bias=(0.5, 0.25),
    )
    with pytest.raises(KeyError, match=r"'box'.*'oxide'"):
        mw.extrude_gdsf_layer_stack(component, LayerStack(layers={"box": level}), {})

    structures = _extrude(component, box=level)
    structures_2d = _cell(structures, -0.25).structures_2d
    assert len(structures_2d) == 1
    edge = structures_2d[0]
    assert edge.geometry._shapely_polygon().bounds == pytest.approx(
        (-0.25, -1, 6.25, 0)
    )
    gap_structures = _cell(structures, 3).structures_2d
    np.testing.assert_allclose(
        sorted(
            structure_2d.geometry._shapely_polygon().bounds
            for structure_2d in gap_structures
        ),
        [(-0.25, -1, 2.25, 0), (3.75, -1, 6.25, 0)],
        atol=1e-9,
    )


def test_scalar_bias_cancels_profile_offset_before_hole_closes():
    # if the combination of bias and z_to_bias were handled naively by growing the
    # region outwards by bias then applying z_to_bias to the sidewalls, that would
    # incorrectly close some holes without reopening them. This test ensures that such
    # holes stay open.
    component = gf.Component()
    component.add_polygon([(-3, -3), (3, -3), (3, 3), (-3, 3)], layer=CORE)
    component.add_polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)], layer=CUT)
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=LogicalLayer(layer=CORE) - LogicalLayer(layer=CUT),
            derived_layer=LogicalLayer(layer=(101, 0)),
            material="Si",
            zmin=0,
            thickness=1,
            bias=3,
            z_to_bias=([0, 1], [-3, -3]),
        ),
    )
    sections = _cell(structures, 0).structures_2d
    actual = shapely.union_all([s.geometry._shapely_polygon() for s in sections])
    expected = shapely.box(-3, 0, -1, 1).union(shapely.box(1, 0, 3, 1))
    assert actual.equals(expected)


def test_bias_sidewall_angle_and_z_to_bias_work_together():
    component = gf.Component()
    component.add_polygon([(0, 0), (6, 0), (6, 6), (0, 6)], layer=CORE)
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=CORE,
            material="Si",
            zmin=0,
            thickness=1,
            bias=1,
            sidewall_angle=45,
            z_to_bias=([0, 0.5, 1], [0, 0.25, 0]),
        ),
    )
    (section,) = _cell(structures, 3).structures_2d
    # The 45-degree wall insets by 0.5 at mid-height, with bias restoring 0.25.
    expected = shapely.Polygon(
        [(-1, 0), (7, 0), (6.75, 0.5), (6, 1), (0, 1), (-0.75, 0.5)]
    )
    assert (
        section.geometry._shapely_polygon().symmetric_difference(expected).area < 1e-6
    )


def test_width_to_z():
    component = gf.Component()
    component.add_polygon([(0, 0), (4, 0), (4, 4), (0, 4)], layer=CORE)
    width_to_z_expected_poly = [
        (0, [(0, 0), (4, 0), (3.5, 1), (0.5, 1)]),
        (0.5, [(-0.25, 0), (4.25, 0), (3.75, 1), (0.25, 1)]),
        (1, [(-0.5, 0), (4.5, 0), (4, 1), (0, 1)]),
    ]
    for width_to_z, expected_poly in width_to_z_expected_poly:
        structures = _extrude(
            component,
            core=LayerLevel(
                layer=CORE,
                material="Si",
                zmin=0,
                thickness=1,
                sidewall_angle=np.rad2deg(np.arctan(0.5)),
                width_to_z=width_to_z,
            ),
        )
        (section,) = _cell(structures, 2).structures_2d
        assert (
            section.geometry._shapely_polygon()
            .symmetric_difference(shapely.Polygon(expected_poly))
            .area
            < 1e-6
        )


def test_z_to_bias_crosses_0():
    # when z_to_bias crosses from positive to negative in an interval, it is an edge
    # case that has to be handled separately in extrusion, so I test that it gives
    # expected results here
    component = gf.Component()
    component.add_polygon([(0, 0), (4, 0), (4, 4), (0, 4)], layer=CORE)
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=CORE,
            material="Si",
            zmin=0,
            thickness=1,
            z_to_bias=([0, 1], [-0.5, 0.5]),
        ),
    )
    structures_2d = _cell(structures, 2).structures_2d
    assert len(structures_2d) == 1
    structure_2d = structures_2d[0]
    expected = shapely.Polygon([(0.5, 0), (3.5, 0), (4.5, 1), (-0.5, 1)])
    assert (
        structure_2d.geometry._shapely_polygon().symmetric_difference(expected).area
        < 1e-6
    )


def test_layer_stack_extrudes_negative_thickness_toward_lower_heights():
    component = gf.Component()
    component << gf.components.rectangle((6, 6), layer=CORE)
    structures = _extrude(
        component,
        core=LayerLevel(
            layer=CORE,
            material="Si",
            zmin=-1,
            thickness=-2,
            z_to_bias=([0, 1], [0, -1]),
        ),
    )
    (section,) = _cell(structures, z=3).structures_2d
    expected = shapely.Polygon([(0, -1), (6, -1), (5, -3), (1, -3)])
    actual = section.geometry._shapely_polygon()
    assert actual.symmetric_difference(expected).area < 1e-6


def main() -> None:
    """Run all LayerStack tests with interactive visualization enabled."""
    global show  # noqa: PLW0603
    show = True

    test_oblique_sidewall_cut_has_two_different_slopes()
    test_derived_layers_resolve_hierarchical_masks_and_mesh_order()
    test_bias_profile_encloses_a_hole()
    test_bias_profile_slice_parallel_to_slit()
    test_background_exclusions_and_anisotropic_bias()
    test_scalar_bias_cancels_profile_offset_before_hole_closes()
    test_bias_sidewall_angle_and_z_to_bias_work_together()
    test_width_to_z()
    test_z_to_bias_crosses_0()
    test_layer_stack_extrudes_negative_thickness_toward_lower_heights()


if __name__ == "__main__":
    main()
