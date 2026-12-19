# -*- coding: utf-8 -*-
"""Create or reload a Painter mesh with the native API; never rewrite .spp paint."""

from __future__ import annotations

import substance_painter.layerstack
import substance_painter.project
import substance_painter.textureset

from ...Kernel import record as record_module
from ...Kernel import texture_payload
from ...Kernel.log import logger

from . import project_facts

LOG = logger("painter.mesh")

FRAME_KEY = "frame"


class MeshIngestError(RuntimeError):
    """A mesh generation that cannot be applied to this project."""


_frame_of_new_project = None


def texture_sets():
    """The native project's Texture Sets, including any pre-existing custom ones."""
    return substance_painter.textureset.all_texture_sets()


def project_frame():
    """The frame the open project's surface lives in; None if nobody knows it."""
    if not substance_painter.project.is_open():
        return None
    return project_facts.read(FRAME_KEY)


def write_frame(frame_of_project):
    """State the open project's frame. Done once, when the frame becomes known."""
    project_facts.write(FRAME_KEY, frame_of_project)


def settle_new_project():
    """Write the frame onto a project the bridge just created. True if it did."""
    global _frame_of_new_project
    pending = _frame_of_new_project
    _frame_of_new_project = None
    if pending is None or not substance_painter.project.is_open():
        return False
    write_frame(pending)
    return True


def layer_count(texture_set):
    """Every layer in a Texture Set's stacks, folders and their contents included."""
    total = 0
    pending = []
    for stack in texture_set.all_stacks():
        pending.extend(substance_painter.layerstack.get_root_layer_nodes(stack))
    while pending:
        node = pending.pop()
        total += 1
        children = getattr(node, "sub_layers", None)
        if callable(children):
            pending.extend(children())
    return total


def incoming_texture_sets(record):
    """The Texture Set names a mesh generation paints into."""
    return {name for entry in record.get("scene", []) for name in entry.get("texture_sets", {})}


def would_lose(record):
    """Refuse before any native reload that would discard a painted Texture Set."""
    incoming = incoming_texture_sets(record)
    lost = []
    for texture_set in texture_sets():
        if texture_set.name not in incoming:
            layers = layer_count(texture_set)
            if layers:
                lost.append((texture_set.name, layers))
    return sorted(lost)


def _has_custom_paint_layout():
    """Read old project metadata only to avoid breaking an existing painted project."""
    if project_facts.read("canvases"):
        return True
    if any((project_facts.read("guests") or {}).values()):
        return True
    return any(table.get("layout") or table.get("extra")
               for table in (project_facts.read("layouts") or {}).values())


def apply(generation, texture_resolution, on_finished):
    """Queue a native create/reload, with no paint retargeting or hidden layers."""
    record = generation.record
    if record.get("uv_sets") != 1 or any(record.get(key) for key in ("carry", "guests", "repair", "relaid")):
        raise MeshIngestError("reload RuriBridge in Blender to send a plain bridge mesh")
    scene_path = texture_payload.stage_file(generation, record["scene_file"])
    frame_of_surface = record["frame"]
    project = substance_painter.project
    if not project.is_open():
        def create():
            global _frame_of_new_project
            _frame_of_new_project = frame_of_surface
            try:
                settings = project.Settings(default_texture_resolution=texture_resolution,
                                            import_cameras=False)
                project.create(mesh_file_path=str(scene_path), settings=settings)
            except Exception as error:
                _frame_of_new_project = None
                on_finished("could not create project: {0}".format(error))
        project.execute_when_not_busy(create)
        return "create"

    frame_of_project = project_frame()
    if frame_of_project is None or not record_module.same_frame(frame_of_project, frame_of_surface):
        raise MeshIngestError("the mesh frame does not match this project; no mesh or paint was changed")
    if _has_custom_paint_layout():
        raise MeshIngestError("this project uses an older bridge's custom paint layouts; "
                              "mesh reload is stopped to protect its paint")
    lost = would_lose(record)
    if lost:
        names = ", ".join("{0} ({1} layers)".format(name, count) for name, count in lost)
        raise MeshIngestError("mesh reload would drop painted Texture Sets: {0}. "
                              "Bind matching Blender materials before sending.".format(names))

    before = {texture_set.name for texture_set in texture_sets()}
    def finished(status):
        made = (sorted({texture_set.name for texture_set in texture_sets()} - before)
                if status == project.ReloadMeshStatus.SUCCESS else [])
        on_finished(str(status), created=made)

    def reload():
        try:
            settings = project.MeshReloadingSettings(import_cameras=False, preserve_strokes=True)
            project.reload_mesh(str(scene_path), settings, finished)
        except Exception as error:
            on_finished("could not reload mesh: {0}".format(error))

    project.execute_when_not_busy(reload)
    return "swap"


def describe_scene(generation):
    """A one-line summary of what the generation claims to carry."""
    scene = generation.record.get("scene", [])
    polygons = sum(count for entry in scene for count in entry.get("texture_sets", {}).values())
    return "{0} object(s), {1} Texture Set(s), {2} polygons".format(
        len(scene), len(incoming_texture_sets(generation.record)), polygons)
