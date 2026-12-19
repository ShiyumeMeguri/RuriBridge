# -*- coding: utf-8 -*-
"""Export Blender geometry, render UVs, material names and shader parameters."""

from __future__ import annotations

import contextlib

import bpy
import mathutils
import numpy

from ...Kernel import arena as arena_module
from ...Kernel import record as record_module
from ...Kernel.log import logger
from ...Kernel import mesh_fbx

LOG = logger("blender.mesh")

#: True on a material deliberately kept out of the texturing tool. A key written
#: into .blend files, so it never changes spelling.
KEPT_OUT_PROPERTY = "ruri_bridge_kept_out"
TEXTURE_SET_PROPERTY = "ruri_bridge_texture_set"
#: The custom property a generated material uses to say what its shading row
#: is. Written by whatever generated the material; the bridge only reads it.
SHADING_DECLARATION = "ruri_shading"
#: Modifier types whose output belongs to the render and not to the surface: an
#: armature poses the surface, and geometry nodes in this toolchain grow render
#: geometry -- outline shells, fur layers -- on top of it.
RENDER_TIME_MODIFIERS = frozenset(("ARMATURE", "NODES"))
#: Blender's world turned the way a texturing tool stands, Y up: a quarter turn
#: about X, (x, y, z) becoming (x, z, -y). Written out rather than computed, so it
#: carries no rounding into a frame that has to match to the last bit.
PAINTER_AXES = numpy.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))


# -- which Texture Set ---------------------------------------------------------

def is_kept_out(material):
    return bool(material.get(KEPT_OUT_PROPERTY, False))


def texture_set_of(material):
    """Use the explicit bridge binding, otherwise use the material name."""
    return "" if is_kept_out(material) else (material.get(TEXTURE_SET_PROPERTY) or material.name)


def painted_by(texture_set):
    """The material of this document that paints into the Texture Set, in a list: none when it
    is kept out, is a library's, or there is no such material."""
    return [material for material in bpy.data.materials
            if material.library is None and texture_set_of(material) == texture_set]


def keep_out(material, kept):
    """Keep this material's faces out of the texturing tool, or let them back in."""
    if kept:
        material[KEPT_OUT_PROPERTY] = True
    elif KEPT_OUT_PROPERTY in material.keys():
        del material[KEPT_OUT_PROPERTY]


# -- which objects, which materials ---------------------------------------------

def scope(view_layer):
    """The objects the model is made of: every visible mesh in the view layer."""
    return [entry for entry in view_layer.objects
            if entry.type == "MESH" and entry.visible_get()]


def _worn_indices(object_reference):
    """The slot indices some face of this object is actually rendered with.

    Read off the attribute, not the polygons: both answer the same question and
    one of them is free. An absent attribute is itself the answer -- Blender only
    stores it once some face leaves slot zero.
    """
    attribute = object_reference.data.attributes.get("material_index")
    if attribute is None:
        return (0,)
    indices = numpy.empty(len(attribute.data), dtype=numpy.int32)
    attribute.data.foreach_get("value", indices)
    return tuple(numpy.unique(indices).tolist())


def _material_at(slots, index):
    """The material a face with this slot index renders with. Past the last slot
    Blender uses the last one; an object with no slot renders with none."""
    if not len(slots):
        return None
    return slots[min(index, len(slots) - 1)].material


def wearers(objects):
    """Every material some face in scope wears, by name, in a stable order, with
    the objects some face of which wears it, in scope order.

    A slot no face points at is not shading anything -- a model imported from a
    game arrives with variant leftovers -- and a Texture Set for it would be a
    Texture Set for nothing.
    """
    found = {}
    for object_reference in objects:
        slots = object_reference.material_slots
        for index in _worn_indices(object_reference):
            material = _material_at(slots, index)
            if material is not None:
                _, wearing = found.setdefault(material.name, (material, []))
                if object_reference not in wearing:
                    wearing.append(object_reference)
    return {name: found[name] for name in sorted(found)}


def worn_materials(objects):
    return {name: material for name, (material, _) in wearers(objects).items()}


def bare_objects(objects):
    """Objects some of whose faces wear no material. Those faces have no Texture Set
    to paint into, so they stay out of the texturing tool.

    Nothing is made up for them: a material named after the object would be a name
    nobody chose, in Blender and as a Texture Set, and filling a slot behind the
    user's back changes what the object renders with.
    """
    found = []
    for object_reference in objects:
        slots = object_reference.material_slots
        if any(_material_at(slots, index) is None for index in _worn_indices(object_reference)):
            found.append(object_reference.name)
    return sorted(found)


def declared_shader(material):
    """The generated shader a material says it runs, and that shader's identity; two
    empty strings for a material whose shading nobody declared."""
    declaration = material.get(SHADING_DECLARATION)
    if declaration is None:
        return "", ""
    return str(declaration.get("name") or ""), str(declaration.get("identity") or "")


def texture_set_rows(objects):
    """Which Texture Set each worn material paints into, grouped by Texture Set."""
    rows = {}
    for material in worn_materials(objects).values():
        name = texture_set_of(material)
        if name:
            rows.setdefault(name, []).append(material.name)
    return [{"texture_set": name, "materials": sorted(materials)}
            for name, materials in sorted(rows.items())]


@contextlib.contextmanager
def surface_only(objects):
    """Evaluate these objects as the surface: render-time modifiers off, and every armature
    that deforms them in its rest pose.

    The surface crosses in the default pose of its rig and never in whatever frame of an
    animation is showing: the far side paints one surface, the axes the shader reads off the
    object (see ``object_basis``) are the rest ones, and a mesh that followed the animation
    would be a different one from the axes it is sent with.

    Everything is switched back in ``finally``, so the file holds exactly what it held before.
    Only modifiers that were on are touched -- one the user had switched off stays off -- and
    only an armature that was posing is put at rest.
    """
    switched = []
    posed = []
    try:
        for object_reference in objects:
            for modifier in object_reference.modifiers:
                if modifier.type in RENDER_TIME_MODIFIERS and modifier.show_viewport:
                    modifier.show_viewport = False
                    switched.append(modifier)
            carriers = [modifier.object for modifier in object_reference.modifiers
                        if modifier.type == 'ARMATURE' and modifier.show_viewport and modifier.object is not None]
            if object_reference.parent is not None and object_reference.parent.type == 'ARMATURE':
                carriers.append(object_reference.parent)
            for carrier in carriers:
                if carrier.data.pose_position == 'POSE' and carrier.data not in [held.data for held in posed]:
                    carrier.data.pose_position = 'REST'
                    posed.append(carrier)
        yield
    finally:
        for modifier in switched:
            modifier.show_viewport = True
        for carrier in posed:
            carrier.data.pose_position = 'POSE'


# -- reading one object ----------------------------------------------------------

class SurfacePart:
    """One object's paintable polygons, already in the project's frame, at the precision
    they cross at (32-bit floats, written to the last bit).

    ``corner_vertex`` indexes ``positions``; ``corner_normal`` and every array of
    ``uv_sets`` hold one row per corner, polygon after polygon (``polygon_totals``).
    Each polygon paints into ``texture_sets[polygon_texture_set]``.
    """

    __slots__ = ("name", "positions", "corner_vertex", "corner_normal", "polygon_totals",
                 "polygon_texture_set", "texture_sets", "uv_sets")

    def __init__(self, name, positions, corner_vertex, corner_normal, polygon_totals,
                 polygon_texture_set, texture_sets, uv_sets):
        self.name = name
        self.positions = positions
        self.corner_vertex = corner_vertex
        self.corner_normal = corner_normal
        self.polygon_totals = polygon_totals
        self.polygon_texture_set = polygon_texture_set
        self.texture_sets = texture_sets
        self.uv_sets = uv_sets


def render_uv_layer(mesh):
    """The UV map Blender renders with -- the one the far side paints in."""
    layers = list(mesh.uv_layers)
    if not layers:
        return None
    return next((layer for layer in layers if layer.active_render), layers[0])


def _corner_order(starts, totals):
    """Every corner of the given polygons, polygon after polygon, in loop order."""
    offsets = numpy.cumsum(totals) - totals
    return (numpy.arange(int(totals.sum()), dtype=numpy.int64)
            - numpy.repeat(offsets, totals) + numpy.repeat(starts, totals))


def gather_object(object_reference, depsgraph, frame_of_project):
    """Read one evaluated object, with its active render UV, into Painter's frame."""
    texture_sets = [texture_set_of(slot.material) if slot.material is not None else ""
                    for slot in object_reference.material_slots]
    if not texture_sets:
        return None
    evaluated = object_reference.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        return None
    try:
        polygon_count = len(mesh.polygons)
        if polygon_count == 0:
            return None
        polygon_material = numpy.empty(polygon_count, dtype=numpy.int32)
        mesh.polygons.foreach_get("material_index", polygon_material)
        slot_of_polygon = numpy.minimum(polygon_material, len(texture_sets) - 1)
        name_of_polygon = numpy.array(texture_sets, dtype=object)[slot_of_polygon]
        crossing = sorted({name for name in texture_sets if name})
        groups = [numpy.flatnonzero(name_of_polygon == name) for name in crossing]
        present = [(name, polygons) for name, polygons in zip(crossing, groups) if len(polygons)]
        if not present:
            return None
        ordered = numpy.concatenate([polygons for _name, polygons in present])
        starts = numpy.empty(polygon_count, dtype=numpy.int64)
        mesh.polygons.foreach_get("loop_start", starts)
        totals = numpy.empty(polygon_count, dtype=numpy.int64)
        mesh.polygons.foreach_get("loop_total", totals)

        corner_count = len(mesh.loops)
        vertex_of_loop = numpy.empty(corner_count, dtype=numpy.int32)
        mesh.loops.foreach_get("vertex_index", vertex_of_loop)
        positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
        mesh.vertices.foreach_get("co", positions)
        normal_of_loop = numpy.empty(corner_count * 3, dtype=numpy.float32)
        mesh.corner_normals.foreach_get("vector", normal_of_loop)
        render = render_uv_layer(mesh)
        if render is None:
            raise RuntimeError("{0} has no UV map, so it has no layout to paint in".format(
                object_reference.name))

        corners = _corner_order(starts[ordered], totals[ordered])
        used, corner_vertex = numpy.unique(vertex_of_loop[corners], return_inverse=True)

        world = numpy.array(object_reference.matrix_world, dtype=numpy.float64)
        scale = float(frame_of_project["scale"])
        offset = numpy.array(frame_of_project["offset"], dtype=numpy.float64)
        local = positions.reshape(-1, 3)[used].astype(numpy.float64)
        placed = (local @ world[:3, :3].T + world[:3, 3]) @ PAINTER_AXES.T * scale + offset

        normal_matrix = numpy.array(
            object_reference.matrix_world.to_3x3().inverted_safe().transposed(),
            dtype=numpy.float64)
        turned = normal_of_loop.reshape(-1, 3)[corners].astype(numpy.float64) @ (
            PAINTER_AXES @ normal_matrix).T
        turned /= numpy.maximum(numpy.linalg.norm(turned, axis=1, keepdims=True), 1e-30)

        values = numpy.empty(corner_count * 2, dtype=numpy.float32)
        render.uv.foreach_get("vector", values)
        uv_sets = [values.reshape(-1, 2)[corners]]
        polygon_texture_set = [numpy.full(len(polygons), index, dtype=numpy.int64)
                               for index, (_name, polygons) in enumerate(present)]
        return SurfacePart(object_reference.name, placed.astype(numpy.float32), corner_vertex.reshape(-1),
                           turned.astype(numpy.float32), totals[ordered],
                           numpy.concatenate(polygon_texture_set),
                           [name for name, _polygons in present], uv_sets)
    finally:
        evaluated.to_mesh_clear()


# -- writing ---------------------------------------------------------------------

def _scene_entry(part):
    counts = {name: int((part.polygon_texture_set == index).sum())
              for index, name in enumerate(part.texture_sets)}
    return {"name": part.name, "texture_sets": counts,
            "bounds_min": part.positions.min(axis=0).tolist(),
            "bounds_max": part.positions.max(axis=0).tolist()}


def gather(objects, frame_of_project):
    """Gather the visible paintable geometry without writing into the Blender scene."""
    with surface_only(objects):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        return [part for obj in objects
                if (part := gather_object(obj, depsgraph, frame_of_project)) is not None]


def publish(publisher, objects, frame_of_project):
    """Publish one native Painter mesh: geometry, materials and render UVs."""
    parts = gather(objects, frame_of_project)
    if not parts:
        raise RuntimeError("nothing to send: no visible object has a paintable face")
    with publisher.staging() as staging:
        path = staging.path(record_module.SURFACE_FILE_NAME)
        mesh_fbx.write(path, parts, ["UVSet0"])
        arena_module.keep_in_memory(path)
        return staging.publish(record_module.mesh(
            source="Blender", scene_file=record_module.SURFACE_FILE_NAME,
            scene=[_scene_entry(part) for part in parts], materials=texture_set_rows(objects),
            frame_of_project=frame_of_project))


# -- shading rows ------------------------------------------------------------------

def _linear(value):
    """One authored channel, as the shader reads it.

    The engine these materials come from linearises a gamma-encoded property on
    upload, and this is that curve to the letter -- including the branch at one,
    which is a plain 2.2 power rather than the sRGB piece, and which is what
    carries an HDR colour's overbright range through instead of flattening it.
    """
    one = float(value)
    if one <= 0.04045:
        return one / 12.92
    if one < 1.0:
        return ((one + 0.055) / 1.055) ** 2.4
    return one ** 2.2


def _authored(value):
    """The way back from ``_linear``: a channel as the shader read it, as it is authored."""
    one = float(value)
    if one <= 0.04045 / 12.92:
        return one * 12.92
    if one < 1.0:
        return 1.055 * one ** (1.0 / 2.4) - 0.055
    return one ** (1.0 / 2.2)


def _plain(value):
    """One custom property value as something that can cross."""
    if isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "to_list"):
        return value.to_list()
    return [_plain(entry) for entry in value]


def _shaped_like(held, offered):
    """An offered value in the shape the material holds that property in."""
    if isinstance(held, list):
        if not isinstance(offered, (list, tuple)):
            raise ValueError("it holds {0} numbers and was offered one".format(len(held)))
        taken = [float(one) for one in offered][:len(held)]
        return taken + [float(one) for one in held[len(taken):]]
    if isinstance(offered, (list, tuple)):
        raise ValueError("it holds one number and was offered {0}".format(len(offered)))
    if isinstance(held, bool):
        return bool(offered)
    if isinstance(held, int):
        return int(round(float(offered)))
    return float(offered)


def _same(held, offered):
    """Whether a value already holds what is offered, across a 32-bit round trip."""
    if isinstance(held, list):
        return len(held) == len(offered) and all(_same(one, other) for one, other in zip(held, offered))
    return abs(float(held) - float(offered)) <= 1e-6 * max(1.0, abs(float(held)), abs(float(offered)))


def declared_row(material):
    """The parameter row a material says it has, spelled the way its shader spells it.

    A generator stores a row in whatever shape suits it while a shader has one
    flat set of uniform names, and the difference is not guessable. So the
    material states it, and this reads the statement: which property groups hold
    the row, how each group's keys spell out over there, which values are
    constants of the material rather than parameters, and which are authored
    gamma-encoded and read linear.
    """
    declaration = material.get(SHADING_DECLARATION)
    if declaration is None:
        return None
    row = {}
    for group_name, spelling in dict(declaration.get("values") or {}).items():
        group = material.get(group_name)
        if group is None:
            continue
        plain = spelling == "{0}"
        for key, value in dict(group).items():
            row[key if plain else spelling.format(key)] = _plain(value)
    for name, value in dict(declaration.get("constants") or {}).items():
        row[name] = _plain(value)
    for name in list(declaration.get("gamma") or []):
        value = row.get(str(name))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            row[str(name)] = _linear(value)
        elif isinstance(value, list) and len(value) >= 3:
            row[str(name)] = [_linear(one) for one in value[:3]] + list(value[3:])
    return {"shader": str(declaration.get("shader") or ""),
            "name": str(declaration.get("name") or ""),
            "identity": str(declaration.get("identity") or ""),
            "variant": str(declaration.get("variant") or ""),
            "parameters": row}


def write_row(material, values):
    """The way back from ``declared_row``: values spelled the shader's way, written into
    the property groups the declaration names, authored the way the material keeps them.

    Only what the material holds is written, and only where it differs: a constant of
    the material, or a name it has no property for, is left as it is. Returns the names
    written, the names it holds no property for, and the ones offered in a shape it
    cannot hold, with why.
    """
    declaration = material.get(SHADING_DECLARATION)
    if declaration is None:
        raise RuntimeError("{0} declares no shading".format(material.name))
    gamma = {str(name) for name in declaration.get("gamma") or []}
    constants = set(dict(declaration.get("constants") or {}))
    places = {}
    for group_name, spelling in dict(declaration.get("values") or {}).items():
        group = material.get(group_name)
        if group is None:
            continue
        for key in group.keys():
            places[key if spelling == "{0}" else spelling.format(key)] = (group_name, key)
    groups = {}
    written, unheld, refused = [], [], {}
    for name, value in sorted(values.items()):
        if name in constants:
            continue
        place = places.get(name)
        if place is None:
            unheld.append(name)
            continue
        group_name, key = place
        group = groups.setdefault(group_name, {one: _plain(held)
                                               for one, held in material[group_name].items()})
        if name in gamma:
            value = ([_authored(one) for one in value[:3]] + list(value[3:])
                     if isinstance(value, (list, tuple)) else _authored(value))
        try:
            shaped = _shaped_like(group[key], value)
        except (TypeError, ValueError) as error:
            refused[name] = str(error)
            continue
        if _same(group[key], shaped):
            continue
        group[key] = shaped
        written.append(name)
    for group_name in sorted({places[name][0] for name in written}):
        material[group_name] = groups[group_name]
    return written, unheld, refused


#: The names the far side's shader exposes for the object's axes. Three columns
#: rather than a matrix because a shader parameter is a vector.
OBJECT_BASIS_PARAMETERS = ("i_ObjectToWorld0", "i_ObjectToWorld1", "i_ObjectToWorld2")

#: What the shading language calls object space, relative to Blender's: Y and Z
#: swapped. A reflection, not a rotation -- the two handedness conventions differ.
_OBJECT_AXIS_SWAP = mathutils.Matrix(((1.0, 0.0, 0.0, 0.0),
                                      (0.0, 0.0, 1.0, 0.0),
                                      (0.0, 1.0, 0.0, 0.0),
                                      (0.0, 0.0, 0.0, 1.0)))


def speakers(objects):
    """The material that speaks for each Texture Set -- the one painting it, named like it -- and
    one object wearing it."""
    return {texture_set_of(material): (material, wearing[0])
            for material, wearing in wearers(objects).values() if texture_set_of(material)}


def shading_rows(objects):
    """What each Texture Set's shading is, as the material that speaks for it states it.

    A material whose shading nobody declared has no row: its shader is not something
    this side knows how to describe.
    """
    rows = {}
    scene = bpy.context.scene
    for texture_set, (material, wearer) in speakers(objects).items():
        declared = declared_row(material)
        if declared is None:
            continue
        for parameter, column in zip(OBJECT_BASIS_PARAMETERS, object_basis(wearer)):
            declared["parameters"][parameter] = column
        declared["parameters"].update(engine_state(scene, material))
        declared["material"] = material.name
        rows[texture_set] = declared
    return rows


def engine_state(scene, material):
    """The engine globals a material's shader reads from the scene, as they stand in it now.

    The material declares them with their defaults; the scene's world holds what a level or a
    volume stack states for each as its difference from the default, and the shader reads the
    sum -- so a scene with nothing stated answers the defaults. They travel with every row
    because the far side keeps a value for each on every shader instance and keeps it across
    shader generations: left alone, it shades with whatever defaults the instance was first
    given."""
    declaration = material[SHADING_DECLARATION]
    if "engine" not in declaration:
        raise RuntimeError("{0} was built by a shading stack that does not declare the engine globals its "
                           "shader reads; it is rebuilt with the current one when the file is opened again"
                           .format(material.name))
    declared = dict(declaration["engine"])
    world = scene.world
    values = {}
    for name, base in declared.items():
        delta = world.get(name) if world is not None else None
        value = [float(component) for component in base]
        if delta is not None:
            value = [component + float(offset) for component, offset in zip(value, delta)]
        values[str(name)] = value[0] if len(value) == 1 else value
    return values


def object_basis(object_reference):
    """The object's axes as the far side's world sees them, column by column."""
    root = mathutils.Matrix(PAINTER_AXES.tolist()).to_4x4()
    matrix = root @ object_reference.matrix_world @ _OBJECT_AXIS_SWAP
    return [[matrix[row][column] for row in range(3)] + [0.0] for column in range(3)]
