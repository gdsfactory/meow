"""GDS Extrusions."""

from __future__ import annotations

import sys
from itertools import pairwise
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import shapely.geometry as sg
from manifold3d import CrossSection, Error, Manifold, OpType
from pydantic import Field
from shapely import make_valid, orient_polygons, unary_union

from meow.arrays import FloatArray2D
from meow.base_model import BaseModel
from meow.geometries import Polyhedron, Prism
from meow.materials import Material
from meow.structures import Structure3D

if TYPE_CHECKING:
    from gdsfactory import Component
    from gdsfactory.technology import LayerLevel, LayerStack

# A polygon can reach an extrusion rule either as raw (N, 2) vertices or as an
# already-built shapely polygon. The latter is what `extrude_gdsf_component`
# produces, because that is the only representation that can carry holes.
PolygonInput: TypeAlias = FloatArray2D | sg.Polygon
"""A single polygon: ``(N, 2)`` vertex array, or a shapely polygon (may have holes)."""

PolygonsInput: TypeAlias = PolygonInput | list[PolygonInput]
"""One polygon or a list of them."""


class GdsExtrusionRule(BaseModel):
    """A `GdsExtrusionRule` describes a single extrusion rule.

    Multiple of such rules can later be associated with a gds layer tuple.
    """

    material: Material = Field(description="the material of the extrusion")
    h_min: float = Field(description="the extrusion starting height")
    h_max: float = Field(description="the extrusion ending height")
    buffer: float = Field(
        default=0.0,
        description="an extra buffer (grow / shrink) operation applied to the polygon",
    )
    mesh_order: int = Field(
        default=5, description="the mesh order of the resulting `Structure3D`"
    )

    def __call__(self, polys: PolygonsInput) -> list[Structure3D]:
        """Apply the extrusion rule to one or more polygons.

        Args:
            polys: a single polygon or a list of polygons. Each polygon is
                either an ``(N, 2)`` vertex array or a shapely
                :class:`~shapely.geometry.Polygon`. Shapely polygons are the
                only representation that can carry holes, so they are what
                :func:`extrude_gdsf_component` passes for gdsfactory >= 8.

        Returns:
            One `Structure3D` per connected part of the buffered polygon.
        """
        if isinstance(polys, (np.ndarray, sg.base.BaseGeometry)):
            polys = [polys]

        # make_valid heals holes, turning a polygon that traces a hole and
        # returns back to the outer boundary into an outer boundary polygon
        # with separate hole objects. It is a no-op for already-valid polygons,
        # so passing shapely polygons through it is safe.
        merged = unary_union([make_valid(_as_shapely(poly)) for poly in polys])

        buffered_polygon = merged.buffer(self.buffer)

        # A negative buffer can pinch a shape apart, in which case `buffer()`
        # returns a MultiPolygon. Each part is disconnected from the others and
        # so cannot share a single `Prism`; emit one structure per part rather
        # than silently dropping any of them.
        parts = (
            list(buffered_polygon.geoms)
            if isinstance(buffered_polygon, sg.MultiPolygon)
            else [buffered_polygon]
        )

        return [
            Structure3D(
                material=self.material,
                geometry=Prism(
                    poly=np.asarray(part.exterior.coords),
                    interiors=[
                        np.asarray(interior.coords) for interior in part.interiors
                    ],
                    h_min=self.h_min,
                    h_max=self.h_max,
                    axis="y",
                ),
                mesh_order=self.mesh_order,
            )
            for part in parts
            if part.area > 0
            # ensuring area > 0 removes parts that got shrunken down to 0 area by buffer
        ]


def _as_shapely(poly: PolygonInput) -> sg.Polygon:
    """Normalize a polygon given as raw vertices or as a shapely polygon.

    Args:
        poly: an ``(N, 2)`` vertex array, or an already-built shapely polygon.

    Returns:
        The shapely polygon. Passing an ``sg.Polygon`` through is a no-op, so
        its interior (hole) rings are preserved.

    Raises:
        TypeError: if ``poly`` is neither an array-like nor a shapely polygon.
    """
    if isinstance(poly, sg.Polygon):
        return poly
    if isinstance(poly, sg.base.BaseGeometry):
        # MultiPolygon / GeometryCollection etc. cannot be a single Prism
        msg = (
            f"expected a polygon, got {poly.geom_type}; pass its parts "
            f"separately instead"
        )
        raise TypeError(msg)
    return sg.Polygon(poly)


def _polygon_to_shapely(polygon: Any, scale: float = 1.0) -> sg.Polygon:
    """Convert a gdsfactory/klayout polygon to a shapely polygon, holes included.

    A klayout polygon stores its outline in the *hull* and any cut-outs in
    separate *hole* rings.

    The loop must be bounded by ``polygon.holes()``: ``each_point_hole(index)``
    does not bounds-check, so an out-of-range index reads out of bounds and
    faults with SIGSEGV/SIGBUS from within klayout instead of raising. An
    unguarded loop such as ``itertools.count()`` can therefore kill the
    interpreter.

    Args:
        polygon: a klayout polygon as returned by ``Component.get_polygons``.
        scale: factor applied to every coordinate (e.g. the layout database
            unit, to convert database units to microns).

    Returns:
        The polygon with its interior rings attached.
    """
    shell = [(p.x * scale, p.y * scale) for p in polygon.each_point_hull()]
    holes = [
        [(p.x * scale, p.y * scale) for p in polygon.each_point_hole(index)]
        for index in range(polygon.holes())
    ]
    return sg.Polygon(shell, holes)


def extrude_gds(
    cell: Any,
    extrusions: dict[tuple[int, int], list[GdsExtrusionRule]],
) -> list[Structure3D]:
    """Extrude a GDS cell.

    Accepts a :class:`gdsfactory.Component`, a :class:`gdspy.Cell` or a
    :class:`gdstk.Cell` and forwards to the matching ``extrude_*``
    function.\

    Args:
        cell: a gdsfactory Component, gdspy Cell or gdstk Cell to extrude.
        extrusions: the extrusion rules to use.

    Returns:
        A list of Structure3D objects created from the extruded polygons.

    Raises:
        TypeError: if ``cell`` is not one of the supported cell types.
    """
    # Look the types up in ``sys.modules`` instead of importing them: a
    # cell of a given type can only exist if its library is already
    # imported, so this is safe and avoids costly imports to check type.
    gdsfactory_module = sys.modules.get("gdsfactory")
    if gdsfactory_module is not None and isinstance(cell, gdsfactory_module.Component):
        return extrude_gdsf_component(cell, extrusions)

    gdspy_module = sys.modules.get("gdspy")
    if gdspy_module is not None and isinstance(cell, gdspy_module.Cell):
        return extrude_gdspy_cell(cell, extrusions)

    gdstk_module = sys.modules.get("gdstk")
    if gdstk_module is not None and isinstance(cell, gdstk_module.Cell):
        return extrude_gdstk_cell(cell, extrusions)

    msg = (
        "cell must be a gdsfactory.Component, gdspy.Cell or gdstk.Cell, "
        f"got {type(cell)}"
    )
    raise TypeError(msg)


def extrude_gdsf_component(
    component: gdsfactory.Component,  # noqa: F821  # ty: ignore[unresolved-reference]
    extrusions: dict[tuple[int, int], list[GdsExtrusionRule]],
) -> list[Structure3D]:
    """Extrude a gdsfactory Component given a dictionary of extrusion rules.

    Args:
        component: a gdsfactory Component to extrude.
        extrusions: the extrusion rules to use
            (if not given, the example extrusions will be used).

    Returns:
        A list of Structure3D objects created from the extruded polygons.
    """
    structures = []

    if _get_major_gdsfactory_version() < 8:
        polygons_dict = component.get_polygons(by_spec=True, as_array=True)
    else:
        polygons_dict = component.get_polygons(
            by="tuple",
            layers=extrusions.keys(),
        )
    for layer, polygons in polygons_dict.items():
        if layer not in extrusions:
            continue

        dbu = component.layout().dbu
        polygon_points = []
        for polygon in polygons:
            if _get_major_gdsfactory_version() < 8:
                # pre-8 gdsfactory returns raw arrays, which cannot carry holes
                polygon_points.append(np.asarray(polygon, dtype=float) * dbu)
            else:
                polygon_points.append(_polygon_to_shapely(polygon, dbu))

        for extrusion in extrusions[layer]:
            structures.extend(extrusion(polygon_points))
    return structures


def extrude_gdsf_layer_stack(
    component: Component,
    layer_stack: LayerStack,
    materials: dict[str, Material],
) -> list[Structure3D]:
    """Extrude a gdsfactory 8+ LayerStack using its nominal process geometry.

    Each level resolves its own logical or derived layer through gdsfactory.
    Background levels use the component bounding box minus their exclusions.
    Coordinates follow MEOW's GDS convention: layout (x, y) maps to MEOW
    (z, x), and stack height maps to MEOW y.

    A level's explicit `z_to_bias` offsets are added to the angled sidewall.
    Profile offsets are interpolated linearly and include any scalar `bias`.
    A two-value `bias` applies a fixed KLayout sizing in layout x and y.
    Rounded offsets use a 64-sided approximation to a circular buffer.

    Levels with no material name or zero thickness are skipped. Every
    populated physical level must have an entry in `materials`.
    """
    if _get_major_gdsfactory_version() < 8:
        msg = "LayerStack extrusion requires gdsfactory 8 or newer."
        raise RuntimeError(msg)

    from gdsfactory.technology import DerivedLayer, LogicalLayer
    from klayout.db import Region

    structures = []
    dbu = component.layout().dbu
    for name, level in layer_stack.layers.items():
        if level.material is None or level.thickness == 0:
            continue
        source = level.layer

        # gdsfactory 8 does not have background field in LayerLevel
        if getattr(level, "background", False):
            # background LayerLevels don't use the layer field, just the component
            # bounding box minus exclusions
            region = Region(component.kdb_cell.bbox())
            for layer in level.background_exclude_layers:
                region -= LogicalLayer(layer=layer).get_shapes(component)
        else:
            if not isinstance(source, (LogicalLayer, DerivedLayer)):
                source = LogicalLayer(layer=source)
            region = source.get_shapes(component)
        bias = level.bias
        if isinstance(bias, tuple):
            # if bias is specified separately as (dx, dy), apply bias to 2D region
            # before extruding. If it's a single bias number, it will be applied later
            # in _layer_profile.
            dx, dy = (round(value / dbu) for value in bias)
            region = region.sized(dx, dy, 2)
        polygons = [
            _polygon_to_shapely(polygon, dbu) for polygon in region.each_merged()
        ]
        if not polygons:
            continue
        if level.material not in materials:
            msg = f"LayerStack level {name!r} requires material {level.material!r}."
            raise KeyError(msg)
        profile = _layer_profile(level, name)
        geometry = _extrude_layer_profile(polygons, profile)
        if geometry is not None:
            structures.append(
                Structure3D(
                    material=materials[level.material],
                    geometry=geometry,
                    mesh_order=level.mesh_order,
                )
            )
    return structures


def _layer_profile(level: LayerLevel, name: str) -> list[tuple[float, float]]:
    """Return the sidewall profile as (stack height, lateral offset) pairs.

    Add any `z_to_bias` offsets to the angle-derived profile, extending the
    nearest bias offsets to missing endpoints. Add scalar `bias` uniformly
    at every height. Fraction 0 is at `zmin` and fraction 1 is at
    `zmin + thickness`, including for downward extrusions. Return the
    pairs in order of increasing stack height for mesh construction.
    """
    angle = level.sidewall_angle
    if not -90 < angle < 90:
        msg = (
            f"LayerStack level {name!r} requires a sidewall angle "
            "between -90 and 90 degrees."
        )
        raise ValueError(msg)
    if level.z_to_bias is None:
        fractions = np.array([0.0, 1.0])
        offsets = np.zeros(2)
    else:
        fractions = np.asarray(level.z_to_bias[0])
        offsets = np.asarray(level.z_to_bias[1])
        if (
            len(fractions) != len(offsets)
            or not len(fractions)
            or not np.all((0 <= fractions) & (fractions <= 1))
            or np.any(np.diff(fractions) < 0)
        ):
            msg = (
                f"LayerStack level {name!r} requires matching z_to_bias arrays "
                "with ordered fractions in [0, 1]."
            )
            raise ValueError(msg)
        if fractions[0] > 0:
            fractions = np.concatenate(([0.0], fractions))
            offsets = np.concatenate(([offsets[0]], offsets))
        if fractions[-1] < 1:
            fractions = np.concatenate((fractions, [1.0]))
            offsets = np.concatenate((offsets, [offsets[-1]]))

    # slope gets - sign because positive angle means structure becomes narrower towards
    # the top of the layer.
    slope = -level.thickness * np.tan(np.deg2rad(angle))
    offsets = offsets + (fractions - level.width_to_z) * slope
    if isinstance(level.bias, (int, float)):
        offsets = offsets + level.bias
    heights = level.zmin + level.thickness * fractions
    if not (np.isfinite(heights).all() and np.isfinite(offsets).all()):
        msg = f"LayerStack level {name!r} requires finite heights and bias values."
        raise ValueError(msg)
    profile = list(zip(heights.tolist(), offsets.tolist(), strict=True))
    return profile[::-1] if level.thickness < 0 else profile


def _extrude_layer_profile(
    polygons: list[sg.Polygon], profile: list[tuple[float, float]]
) -> Polyhedron | None:
    """Build a watertight polyhedron from layout polygons and a sidewall profile.

    Build one solid per interval between profile points, splitting intervals
    where the offset changes sign so each solid uses either growth or erosion.
    Union the solids and map layout x, layout y, and stack height to MEOW z,
    x, and y, respectively. Return None if the resulting solid is empty.
    """
    origin = np.min([polygon.bounds[:2] for polygon in polygons], axis=0)
    rings = []
    for polygon in polygons:
        oriented = orient_polygons(polygon)
        rings.extend(
            np.asarray(ring.coords)[:-1] - origin
            for ring in (oriented.exterior, *oriented.interiors)
        )
    footprint = CrossSection(rings)
    slabs = []
    for start, end in pairwise(profile):
        bottom, lower = start
        top, upper = end
        if bottom == top:
            continue
        if lower * upper < 0:
            zero = (bottom + (top - bottom) * lower / (lower - upper), 0.0)
            slabs.append(_profile_slab(footprint, rings, start, zero))
            slabs.append(_profile_slab(footprint, rings, zero, end))
        else:
            slabs.append(_profile_slab(footprint, rings, start, end))

    solid = Manifold.batch_boolean(slabs, OpType.Add)
    if solid.status() != Error.NoError:
        msg = f"LayerStack mesh construction failed: {solid.status()}."
        raise ValueError(msg)
    if solid.is_empty():
        return None
    mesh = solid.to_mesh64()
    points = mesh.vert_properties[:, :3].astype(np.float64)
    points[:, :2] += origin
    return Polyhedron(
        vertices=points[:, [1, 2, 0]], faces=mesh.tri_verts.astype(np.int64)
    )


def _profile_slab(
    footprint: CrossSection,
    rings: list[np.ndarray],
    start_knot: tuple[float, float],
    end_knot: tuple[float, float],
) -> Manifold:
    """Extrude a footprint between two (height, offset) profile points.

    Enclose each boundary edge in a swept volume whose radius varies linearly
    with height. Add these volumes to grow the footprint or subtract them to
    erode it. The offsets must have the same sign unless one is zero.
    """
    bottom, lower = start_knot
    top, upper = end_knot
    base = footprint.extrude(top - bottom).translate((0, 0, bottom))
    if lower == upper == 0:
        return base

    # An offset is the footprint plus (or minus) a tube around its boundary.
    # The convex hull of the endpoint capsules sweeps each edge continuously
    # between the two radii. Booleans handle pinches, merges and closing holes.
    angles = np.arange(64) * (2 * np.pi / 64)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    tubes = []
    for ring in rings:
        for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True):
            centers = np.array([start, end])[:, None, :]
            low = (centers + abs(lower) * circle).reshape(-1, 2)
            high = (centers + abs(upper) * circle).reshape(-1, 2)
            points = np.vstack(
                (
                    np.column_stack((low, np.full(len(low), bottom))),
                    np.column_stack((high, np.full(len(high), top))),
                )
            )
            tubes.append(Manifold.hull_points(points))
    operation = OpType.Subtract if min(lower, upper) < 0 else OpType.Add
    return Manifold.batch_boolean([base, *tubes], operation)


def extrude_gdspy_cell(
    cell: gdspy.Cell,  # ty: ignore[unresolved-reference] # noqa: F821
    extrusions: dict[tuple[int, int], list[GdsExtrusionRule]],
) -> list[Structure3D]:
    """Extrude a gdspy Cell given a dictionary of extrusion rules.

    Args:
        cell: a gdspy Cell to extrude.
        extrusions: the extrusion rules to use.

    Returns:
        A list of Structure3D objects created from the extruded polygons.
    """
    structures = []
    for layer, extrusion_rules in extrusions.items():
        polygons = cell.get_polygons(by_spec=layer)
        for extrusion_rule in extrusion_rules:
            structures.extend(extrusion_rule(list(polygons)))

    return structures


def extrude_gdstk_cell(
    cell: gdstk.Cell,  # ty: ignore[unresolved-reference] # noqa: F821
    extrusions: dict[tuple[int, int], list[GdsExtrusionRule]],
) -> list[Structure3D]:
    """Extrude a gdstk Cell given a dictionary of extrusion rules.

    Args:
        cell: a gdstk Cell to extrude.
        extrusions: the extrusion rules to use.

    Returns:
        A list of Structure3D objects created from the extruded polygons.
    """
    structures = []
    for layer, extrusion_rules in extrusions.items():
        polygons = cell.get_polygons(layer=layer[0], datatype=layer[1])
        for extrusion_rule in extrusion_rules:
            structures.extend(extrusion_rule([np.asarray(p.points) for p in polygons]))

    return structures


def _get_major_gdsfactory_version() -> int:
    from gdsfactory.config import __version__

    major_version = int(__version__.split(".")[0])
    return major_version
