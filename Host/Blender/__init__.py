# -*- coding: utf-8 -*-
"""The Blender driver: everything this add-on does that only Blender can do.

The same verbs as Painter's end, from this side, and one table:

* **Update Mesh** sends the model -- the surface somebody paints on -- and Painter
  swaps it in under every layer it already has; nothing else changes. **Update Mesh And
  Keep Paint** first has Painter give the Texture Sets canvases (``Spp.retarget.canvas``) for
  the changed mesh, the UV layouts staying where they are: the paint stays where it was painted,
  on the surface it was painted on, and what the model paints into reads it from there.
* **Push Shader** -- every Texture Set, or the one the active material paints into: the
  shader of the material that paints it, with every parameter, into Painter.
* **Push Textures** -- the material's own textures stood up in Painter, where it runs the
  same shader.
* **Pull Materials** -- every Texture Set, or the one the active material paints into: what
  is painted in Painter rendered into this document's textures folder and put into the
  materials that paint into it, with Painter's shader parameters written into those
  materials -- one pull, because textures taken without the parameters they were painted
  with show something nobody painted.
* **Pull Selected Layer** asks Painter for the one layer selected over there, on
  its own, as images in the same folder.
* **The table** is Painter's Texture Sets and the materials painting them: one each,
  called alike, so Painter holds the materials this document actually has. A material
  renamed here renames its Texture Set with the next Update Mesh, every layer kept; one
  that shared another's takes its faces' paint into its own. A Texture Set nothing paints
  is bound to a material by hand -- from here or from Painter -- and takes its name. A
  material kept out is not sent and Painter holds no Texture Set of it: the one it had goes
  with the next Update Mesh. It waits in the table's Hidden list until it is let back in.
* **Retarget Layout** moves the active material's Texture Set from the layout its
  Source UV holds to the one its Target UV holds (``layout_retarget``): the two maps
  swap on its faces, and Painter keeps every layer, reading what was laid out in the old
  layout through the map that holds it now.
* Faces that moved into another Texture Set take their paint along with **Update Mesh**
  (``guest_carry``): every surface goes one way (``surface_crossing``), and the record of
  where each face's paint lives (``face_ledger``) follows once Painter holds it.

Nothing is sent on its own. Every crossing is somebody pressing a button, here or
in Painter, so a timer here only reads a few integers out of the mapped control
block and answers what was asked.

This is the only place in the package allowed to import ``bpy``.
"""

import importlib
import os
import sys
import tempfile
import uuid

import bpy

from ...Kernel import arena as arena_module
from ...Kernel import host as host_port
from ...Kernel import layout as layout_module
from ...Kernel import log as log_module
from ...Kernel import painter_host
from ...Kernel import peers as peers_module
from ...Kernel import record as record_module
from ...Kernel import session as session_module
from ...Kernel import summon as summon_module
from ...Kernel import topic as topic_module
from ...Kernel import texture_payload
from ...Spp import fbx

from . import (chart_resample, face_ledger, glb_ingest, guest_carry, image_payload, layout_retarget,
               layout_triangles, layouts, material_inputs, material_relayout, mesh_publish, pixels,
               shader_ingest, slot_compose, surface_crossing, texture_ingest)

# Kernel.host is deliberately absent: it holds the bound driver, and reloading it
# would clear the binding while everything that already imported it kept the old
# module object -- "no application is bound", from the next call on.
for _module in (arena_module, record_module, topic_module, session_module, layout_module,
                glb_ingest, image_payload, texture_payload, fbx, layouts, face_ledger, mesh_publish, pixels, slot_compose,
                texture_ingest, material_inputs, shader_ingest, chart_resample, layout_triangles,
                material_relayout, surface_crossing, layout_retarget, guest_carry):
    importlib.reload(_module)

LOG = log_module.logger("blender")

POLL_SECONDS = 0.25
_document_id = uuid.uuid4().hex
_unsaved_textures = None
#: Ticks between looks at whether this document's materials changed. The look is
#: a walk over the visible objects' slots, and the table it feeds is read by a
#: person: once a second is plenty.
PRESENCE_TICKS = 4

PEER = peers_module.BLENDER
PAINTER = peers_module.SUBSTANCE
#: The add-on's own module, two packages above this driver. Blender files an add-on's
#: preferences under it; a class keyed by this driver's package is never attached.
ADDON = __package__.rsplit(".", 2)[0]


class BlenderHost(host_port.Host):
    """This application, as the bridge uses it."""

    @property
    def name(self):
        return PEER.name

    @property
    def capabilities(self):
        return PEER.capabilities

    def log(self, level, message):
        getattr(LOG, level if level != host_port.WARNING else "warning")(message)

    def schedule(self, seconds, function):
        bpy.app.timers.register(function, first_interval=seconds)

    def redraw(self):
        _tag_redraw()

    def receive(self, topic, generation):
        return _receive(topic, generation)

    def collect(self, topic):
        if topic is topic_module.PRESENCE:
            return presence_record()
        return None


HOST = host_port.bind(BlenderHost())


class _Connection:
    """The one live attachment this Blender process holds."""

    def __init__(self):
        self.session = None
        #: What each other application last said it has open, by name.
        self.peers = {}

    @property
    def is_open(self):
        return self.session is not None

    @property
    def arena(self):
        return self.session.arena if self.session is not None else None

    def open(self, session, root=None):
        """Attach. Nothing waiting is replayed: every crossing is asked for."""
        self.close()
        self.session = session_module.Session.open(
            HOST.name, HOST.capabilities, session=session, root=root)
        for one in topic_module.TOPICS:
            for endpoint in self.session.sources(one):
                endpoint.reader.skip_to_latest()
        self.peers = {peer: payload for peer, payload
                      in self.session.current_state(topic_module.PRESENCE)}
        LOG.info("attached to session %s at %s", session, self.session.arena.directory)
        return self.session.arena

    def close(self):
        if self.session is not None:
            self.session.close()
        self.session = None
        self.peers = {}


CONNECTION = _Connection()
_status = [""]
_view = {"materials": [], "bare": [], "fingerprint": None, "ticks": 0}


def connect(session=arena_module.DEFAULT_SESSION, root=None):
    """Attach without any UI, for headless drivers."""
    return CONNECTION.open(session, root)


def disconnect():
    CONNECTION.close()


def say(message):
    _status[0] = message
    LOG.info(message)
    _tag_redraw()


# -- what this document has -------------------------------------------------------

def preferences():
    """What is set for this add-on on this computer."""
    return bpy.context.preferences.addons[ADDON].preferences


def textures_directory():
    """The document's textures folder, or empty while the document has never been saved."""
    if not bpy.data.filepath:
        return ""
    return bpy.path.abspath("//" + preferences().textures_folder)


def _image_path(image):
    if image is None or not image.filepath:
        return ""
    return os.path.abspath(bpy.path.abspath(image.filepath, library=image.library))


def images_of(material):
    """Every image this material samples, by the name it samples it under.

    A generated material keeps them in its own record group; any other material
    keeps them in Image Texture nodes. Read here so Painter can offer them -- as
    a mask or a reference for the layer selected over there -- without guessing
    file names.
    """
    found = {}
    declaration = material.get(mesh_publish.SHADING_DECLARATION)
    group_name = None
    if declaration is not None:
        group_name = (dict(declaration.get("images") or {})).get("group")
    group = material.get(group_name) if group_name else None
    if group is not None:
        for slot, image in dict(group).items():
            if isinstance(image, bpy.types.Image) and image.source in {"FILE", "GENERATED"}:
                found[slot] = image
    elif material.node_tree is not None:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                if node.image.source in {"FILE", "GENERATED"}:
                    label = node.label or node.image.name
                    slot = label if label not in found else node.name
                    index = 2
                    while slot in found:
                        slot = "{0} ({1})".format(label, index)
                        index += 1
                    found[slot] = node.image
    return found


def material_rows(objects):
    """The table's Blender half: every worn material, what it paints into, on what, and
    which generated shader it runs."""
    rows = []
    for name, (material, wearing) in mesh_publish.wearers(objects).items():
        shader, identity = mesh_publish.declared_shader(material)
        rows.append({
            "name": name,
            "texture_set": mesh_publish.texture_set_of(material),
            "objects": sorted(entry.name for entry in wearing),
            "images": {slot: image.name for slot, image in images_of(material).items()},
            "shader": shader,
            "identity": identity,
        })
    return rows


def presence_record():
    """What this side states to the others: the materials that paint into a Texture Set -- one kept
    out is nothing Painter is told of."""
    state = record_module.presence(
        HOST.name, bpy.data.filepath, materials=[row for row in _view["materials"] if row["texture_set"]],
        interpreter=sys.executable)
    state.update(image_transport=texture_payload.TRANSPORT, document_id=_document_id)
    return state


def refresh_view(force=False):
    """Re-read this document's table; say so to the session when it moved."""
    objects = mesh_publish.scope(bpy.context.view_layer)
    rows = material_rows(objects)
    bare = mesh_publish.bare_objects(objects)
    fingerprint = (bpy.data.filepath, textures_directory(),
                   tuple((row["name"], row["texture_set"], row["identity"], tuple(sorted(row["images"].items())))
                         for row in rows),
                   tuple(bare))
    _view["materials"] = rows
    _view["bare"] = bare
    if not force and fingerprint == _view["fingerprint"]:
        return False
    _view["fingerprint"] = fingerprint
    if CONNECTION.is_open:
        CONNECTION.session.writer(topic_module.PRESENCE).write(presence_record())
    _tag_redraw()
    return True


def painter_state():
    """What Painter last said it has open, or an empty answer."""
    return CONNECTION.peers.get(PAINTER.name) or {}


def pending(context):
    """What the next Update Mesh changes in a project Painter already paints in, one line each, for
    the person sending to read first: Texture Sets taking a material's new name, paint going along
    with faces, Texture Sets of hidden materials going, and Texture Sets new to it with nothing
    painted on them -- a material just made, or one whose faces' paint is nowhere Painter has.

    Returns ``(lines, asks)``: ``asks`` is whether any of it destroys something in Painter -- Texture
    Sets of hidden materials going, layers and all, with no undo. New Texture Sets, renames and paint
    going along with faces lose nothing there, so they are sent without asking."""
    painter = painter_state()
    existing = painter.get("texture_sets") or []
    if not painter.get("document") or not any(entry["layers"] for entry in existing):
        return [], False
    going = hidden_texture_sets(context)
    found = guest_carry.survey(mesh_publish.scope(context.view_layer), painter, going)
    known = {entry["name"] for entry in existing}
    receiving = (set(found.renames.values()) | {target for _source, target in found.moves}
                 | {target for _holder, target in found.rehomes.values()})
    fresh = sorted({row["texture_set"] for row in _view["materials"]
                    if row["texture_set"] and row["texture_set"] not in known | receiving})
    layers = painter_texture_sets()
    lines = guest_carry.describe(found)
    lines += ["{0} (hidden) goes in Painter, {1} layer(s) with it, no undo".format(name, layers.get(name, 0))
              for name in going]
    asks = bool(going)
    if fresh:
        lines.append("{0} new Texture Set(s) with nothing painted on them: {1}".format(len(fresh), ", ".join(fresh)))
    return lines, asks


def painter_is_attached():
    """Whether Painter's half of the bridge is alive -- its heartbeat, not its process.

    A Painter with its plugin switched off is running and will never respond, and
    starting a second copy because a process check said "no" would be worse than
    saying so.
    """
    return CONNECTION.is_open and CONNECTION.session.present(PAINTER.name)


# -- the verbs ------------------------------------------------------------------------

def project_frame(context):
    """The frame the surface has to be written in for the project Painter has open.

    A project keeps the frame it was started in; a project not open yet is started
    in centimetres. Painter having a project whose frame nobody knows is a refusal,
    not a guess: a surface in the wrong frame moves everything painted in 3D.
    """
    painter = painter_state()
    if painter.get("document"):
        known = painter.get("frame")
        if not known:
            raise RuntimeError(
                "Painter's open project was not started by the bridge, so the frame its "
                "surface lives in is unknown; nothing was sent")
        return known
    return record_module.frame(
        record_module.CENTIMETRES_PER_METRE * context.scene.unit_settings.scale_length)


def send_mesh(context, dropped=(), renames=None, repair=None):
    """Send the model. Painter keeps every layer it has: it only swaps the surface -- a Texture Set
    whose material was renamed here takes the new name, and faces that moved into another Texture Set
    take their paint along: Painter is asked first, and the surface goes with its answer
    (``guest_carry``). ``renames`` are renames asked for by hand (``bind``); the Texture Sets
    ``dropped`` go in Painter with this surface (``drop_in_painter``), and so do those of the
    materials kept out of it; ``repair`` (``repair_request``) has Painter repair the paint of
    Texture Sets for this surface before it goes in. Returns one line about it."""
    if not CONNECTION.is_open:
        raise RuntimeError("not attached to a bridge session")
    objects = mesh_publish.scope(context.view_layer)
    if not objects:
        raise RuntimeError("no visible mesh object to send")
    if guest_carry.waiting():
        raise RuntimeError("the paint of faces moving between Texture Sets waits for Painter's answer")
    dropped = tuple(sorted(set(dropped) | set(hidden_texture_sets(context))))
    painter = painter_state()
    found = guest_carry.survey(objects, painter, dropped, renames)
    if found.problems:
        raise RuntimeError("; ".join(found.problems))
    if found.carries:
        if repair is not None:
            raise RuntimeError("faces move into another Texture Set and take their paint along with a plain Update "
                               "Mesh; send that first, then repair")
        if not painter_is_attached():
            raise RuntimeError("Texture Sets take new names and faces take their paint along only while Painter "
                               "is attached")
        line = guest_carry.begin(CONNECTION.session, found, dropped)
    else:
        generation = surface_crossing.send(CONNECTION.session, context, project_frame(context), painter,
                                           surface_crossing.Beside(), dropped=dropped, repair=repair)
        line = "sent the mesh, generation {0}".format(generation.number)
        if repair is not None:
            line += "; Painter repairs the paint of {0} first".format(", ".join(repair["texture_sets"]))
    if dropped:
        line += "; {0} go(es) in Painter with it".format(", ".join(sorted(dropped)))
    if found.relaid:
        named = ", ".join("{0} ({1})".format(name, count) for name, count in sorted(found.relaid.items()))
        LOG.warning("faces laid out anew in place since Painter last held them, so paint laid out in UV space "
                    "no longer lies on them: %s", named)
        line += "; faces laid out anew in place, without Retarget Layout: {0}".format(named)
    refresh_view(force=True)
    return line


def repair_request(texture_sets=None):
    """What an Update Mesh asks Painter to repair the paint of for the surface it sends, the layouts
    staying where they are and the mesh having changed: every Texture Set Painter holds that a
    material here paints, or these. Painter runs the repair in a process of its own, with the
    interpreter this side states in its presence."""
    painter = painter_state()
    if not painter_is_attached() or not painter.get("document"):
        raise RuntimeError("Painter has no project open, so there is no paint to repair")
    held = {entry["name"] for entry in painter.get("texture_sets") or []}
    painted = {row["texture_set"] for row in _view["materials"] if row["texture_set"]}
    chosen = sorted(held & painted if texture_sets is None else held & set(texture_sets))
    if not chosen:
        raise RuntimeError("no Texture Set both Painter's project and a material here paint into is named")
    return {"anchor": "uv", "texture_sets": chosen}


def selected_texture_set(context):
    """The Texture Set the active object's active material paints into."""
    material = context.object.active_material if context.object is not None else None
    if material is None:
        raise RuntimeError("the active object has no active material")
    texture_set = mesh_publish.texture_set_of(material)
    if not texture_set:
        raise RuntimeError("{0} paints into no Texture Set".format(material.name))
    return texture_set


def push_shader(context, texture_sets=None):
    """Push materials' shaders, with every parameter, into Painter -- every Texture Set's,
    or these: the shader, its identity, and the row of the material that speaks for each.

    Painter decides what it can take: the same shader by identity takes the whole row,
    any other shader only the parameters both name. Painter's Pull Shader asks for
    exactly this. Returns the rows pushed and the Texture Sets that were not, with why.
    """
    if not CONNECTION.is_open:
        raise RuntimeError("not attached to a bridge session")
    objects = mesh_publish.scope(context.view_layer)
    speaking = mesh_publish.speakers(objects)
    declared = mesh_publish.shading_rows(objects)
    wanted = sorted(speaking) if texture_sets is None else sorted(texture_sets)
    skipped = {}
    for texture_set in wanted:
        if texture_set not in speaking:
            skipped[texture_set] = "nothing here paints into it"
        elif texture_set not in declared:
            skipped[texture_set] = "{0} is not on a generated shader".format(
                speaking[texture_set][0].name)
    for texture_set, why in sorted(skipped.items()):
        LOG.warning("%s: shader not pushed: %s", texture_set, why)
    rows = {texture_set: declared[texture_set] for texture_set in wanted
            if texture_set in declared}
    if not rows:
        raise RuntimeError("no shader to push: " + "; ".join(
            "{0}: {1}".format(texture_set, why) for texture_set, why in sorted(skipped.items())))
    CONNECTION.session.writer(topic_module.SHADING).write(record_module.shading(
        HOST.name,
        {texture_set: row["parameters"] for texture_set, row in rows.items()},
        vocabulary_by_texture_set={texture_set: row["shader"] for texture_set, row in rows.items()},
        shader_name_by_texture_set={texture_set: row["name"] for texture_set, row in rows.items()},
        identity_by_texture_set={texture_set: row["identity"] for texture_set, row in rows.items()}))
    return rows, skipped


def _ask(what, **details):
    if not CONNECTION.is_open:
        raise RuntimeError("not attached to a bridge session")
    return CONNECTION.session.publisher(topic_module.REQUEST).publish_record(
        record_module.request(HOST.name, what, **details))


def push_textures(texture_sets=None):
    """Push the materials' own textures into Painter: every Texture Set, or these, stood
    up from them where Painter runs the same shader. Painter's Pull Textures does exactly
    this."""
    return _ask(record_module.ASK_TO_TAKE_TEXTURES, texture_sets=texture_sets)


def pull_materials(texture_sets=None):
    """Pull what is painted in Painter, and the shader parameters it is painted with, into the
    materials here: every Texture Set, or these -- the textures rendered into this document's
    textures folder, the parameters beside them. Painter's Push Materials does exactly this."""
    return _ask(record_module.ASK_FOR_MATERIALS, texture_sets=texture_sets, document_id=_document_id)


def pull_selected_layer():
    """Ask Painter for the layer selected over there, on its own."""
    return _ask(record_module.ASK_FOR_LAYER, document_id=_document_id)


def painter_texture_sets():
    """The Texture Sets of the project Painter has open, with the layers each holds."""
    return {entry["name"]: int(entry.get("layers") or 0) for entry in painter_state().get("texture_sets") or []}


def unpainted_texture_sets(context):
    """The Texture Sets Painter has that no material worn here paints into."""
    painted = {row["texture_set"] for row in material_rows(mesh_publish.scope(context.view_layer))}
    return sorted(name for name in painter_texture_sets() if name not in painted)


def kept_out_materials():
    """This document's materials kept out of Painter, by name. Each waits in the table's Hidden list
    until it is let back in, worn or not."""
    return sorted(material.name for material in bpy.data.materials
                  if material.library is None and mesh_publish.is_kept_out(material))


def hidden_texture_sets(context):
    """The Texture Sets Painter has that are named for a material kept out of it and that nothing
    else paints into: a hidden material has no Texture Set there, so these go in Painter with the
    next Update Mesh, layers and all."""
    hidden = set(kept_out_materials())
    return [name for name in unpainted_texture_sets(context) if name in hidden]


def drop_in_painter(context, texture_sets):
    """Delete Texture Sets in Painter, layers and all, that nothing here paints into any more -- a
    material cleaned up, merged into another: the surface goes now, saying they go with it, and a face
    whose paint lived in one starts over, painted by the layers of the Texture Set it paints into now.
    Returns one line about it."""
    if not painter_is_attached():
        raise RuntimeError("Painter is not attached, so nothing in it can be deleted")
    held = painter_texture_sets()
    missing = sorted(set(texture_sets) - set(held))
    if missing:
        raise RuntimeError("Painter has no Texture Set {0}".format(", ".join(missing)))
    painted = sorted(set(texture_sets) - set(unpainted_texture_sets(context)))
    if painted:
        raise RuntimeError("materials here still paint into {0}; keep them out of Painter or let them paint "
                           "another Texture Set first".format(", ".join(painted)))
    return send_mesh(context, dropped=tuple(sorted(texture_sets)))


def bind(texture_set, material_name):
    """Make a material paint a Texture Set Painter has that nothing here paints: the Texture Set takes
    the material's name -- a rename is the one edit there that keeps every layer -- with an Update
    Mesh, so it lands where the surface does. Refused for a material kept out, for one Painter already
    has a Texture Set of, whose faces would leave it, and for a Texture Set a material of its own name
    paints. A Texture Set that only repeats another goes with ``drop_in_painter``."""
    material = bpy.data.materials.get(material_name)
    if material is None:
        raise RuntimeError("there is no material called {0!r} here".format(material_name))
    if mesh_publish.is_kept_out(material):
        raise RuntimeError("{0} is kept out of Painter; let it back in first".format(material.name))
    if texture_set == material.name:
        return "{0} already paints into {1}".format(material.name, texture_set)
    held = painter_texture_sets()
    if texture_set not in held:
        raise RuntimeError("Painter has no Texture Set {0}".format(texture_set))
    if material.name in held:
        raise RuntimeError("Painter already has a Texture Set called {0}, which {0} paints into; delete the one "
                           "of the two that only repeats the other in Painter".format(material.name))
    if mesh_publish.painted_by(texture_set):
        raise RuntimeError("{0} is painted by the material of its name".format(texture_set))
    return send_mesh(bpy.context, renames={texture_set: material.name})


def exclude(material_name, excluded):
    """Keep a material's faces out of Painter, or let them back in."""
    material = bpy.data.materials.get(material_name)
    if material is None:
        raise RuntimeError("there is no material called {0!r} here".format(material_name))
    mesh_publish.keep_out(material, excluded)
    refresh_view(force=True)


def retarget_layout(context):
    """Move the Texture Set the active material paints from the layout the scene's Source
    UV holds to the one its Target UV holds: on its faces the source takes the new layout
    and the target keeps the old one. Painter is asked first, and the change completes
    with its answer."""
    if not painter_is_attached():
        raise RuntimeError("Painter is not attached, and a layout change keeps its layers "
                           "only with it")
    material = context.object.active_material if context.object is not None else None
    if material is None:
        raise RuntimeError("the active object has no active material")
    texture_set = mesh_publish.texture_set_of(material)
    if not texture_set:
        raise RuntimeError("{0} is kept out of Painter".format(material.name))
    settings = context.scene.ruri_bridge_retarget
    found = guest_carry.survey(mesh_publish.scope(context.view_layer), painter_state())
    if found.carries:
        raise RuntimeError("Texture Sets take new names or faces take their paint along with the next Update "
                           "Mesh; send it first")
    return layout_retarget.begin(CONNECTION.session, texture_set, settings.source, settings.target)


# -- where a material nobody generated takes Painter's maps --------------------------------

#: What a node or a lane is pointed at to take nothing from Painter. Never a map's name:
#: those come from file names, which keep no lone separator.
NOTHING = "-"


def painter_maps(texture_set):
    """The maps Painter says a whole export of this Texture Set writes, and why it cannot
    say when it cannot."""
    if not painter_is_attached():
        return [], "Painter is not attached, so its maps are not known"
    for entry in painter_state().get("texture_sets") or []:
        if entry["name"] == texture_set:
            return list(entry.get("maps") or []), str(entry.get("maps_refused") or "")
    return [], "Painter has no Texture Set {0}".format(texture_set)


def texture_nodes(material):
    """The material's Image Texture nodes, the textures a table can point at."""
    if material.node_tree is None:
        return []
    return [node for node in material.node_tree.nodes if node.type == "TEX_IMAGE"]


def _material(material_name):
    material = bpy.data.materials.get(material_name)
    if material is None:
        raise RuntimeError("there is no material called {0!r} here".format(material_name))
    return material


def _table_to_edit(material):
    """The material's table; the first time it is edited, the one that says what landing
    by name already does, so taking one node in hand changes nothing about the others."""
    table = texture_ingest.mapping_of(material)
    if table:
        return table
    maps, _why = painter_maps(mesh_publish.texture_set_of(material))
    return {node_name: slot_compose.whole(map_name)
            for node_name, map_name in texture_ingest.landing_by_name(material, maps).items()}


def map_texture(material_name, node_name, lane, choice):
    """Point a texture node at a Painter map whole, or one of its lanes at one component
    of a map; ``NOTHING`` takes nothing there."""
    material = _material(material_name)
    table = _table_to_edit(material)
    if lane < 0:
        table[node_name] = ([slot_compose.keep_lane() for _ in slot_compose.LANES]
                            if choice == NOTHING else slot_compose.whole(choice))
    else:
        lanes = table.get(node_name) or [slot_compose.keep_lane() for _ in slot_compose.LANES]
        if choice == NOTHING:
            lanes[lane] = slot_compose.keep_lane()
        else:
            map_name, component = choice.rsplit(":", 1)
            lanes[lane] = {"map": map_name, "component": int(component), "invert": False}
        table[node_name] = lanes
    texture_ingest.set_mapping(material, table)


def invert_lane(material_name, node_name, lane):
    """Take one minus what a lane takes, or stop doing so."""
    material = _material(material_name)
    table = _table_to_edit(material)
    lanes = table.get(node_name)
    if not lanes or not lanes[lane]["map"]:
        raise RuntimeError("lane {0} of {1} takes nothing to invert".format(
            slot_compose.LANES[lane], node_name))
    lanes[lane]["invert"] = not lanes[lane]["invert"]
    texture_ingest.set_mapping(material, table)


def reset_mapping(material_name):
    """Drop the material's table: Painter's maps land in the nodes named after them again."""
    texture_ingest.set_mapping(_material(material_name), {})


# -- what arrives -------------------------------------------------------------------------

def _publish_image(request):
    publisher = CONNECTION.session.publisher(topic_module.INPUTS)
    request_id = request["request_id"]
    try:
        if request.get("document_id") != _document_id:
            raise RuntimeError("the Blender document changed; select the image again")
        materials = mesh_publish.worn_materials(mesh_publish.scope(bpy.context.view_layer))
        material = materials.get(request["material"])
        if material is None or mesh_publish.texture_set_of(material) != request["texture_set"]:
            raise RuntimeError("that material no longer paints this Texture Set")
        image = images_of(material).get(request["slot"])
        if image is None:
            raise RuntimeError("that image is no longer used by the material")
        with publisher.staging() as stage:
            name = image_payload.write(stage, image, _image_path(image))
            stage.publish(record_module.image_answer(HOST.name, request_id, filename=name))
        return "sent {0} to Painter".format(name)
    except Exception as error:
        LOG.warning("could not send image to Painter: %s", error)
        publisher.publish_record(record_module.image_answer(HOST.name, request_id, error=str(error)))
        return "could not send the image to Painter"


def _texture_destination():
    global _unsaved_textures
    directory = textures_directory()
    if directory:
        return directory
    if _unsaved_textures is None:
        # Do not point an unsaved document into the retiring generation.
        cache = os.path.join(os.getenv("LOCALAPPDATA") or os.path.expanduser("~"),
                             "RuriBridge", "UnsavedTextures")
        os.makedirs(cache, exist_ok=True)
        _unsaved_textures = tempfile.mkdtemp(prefix="Painter-", dir=cache)
    return _unsaved_textures


def _receive(topic, generation):
    """One arrival, dispatched on the topic it arrived on."""
    if topic is topic_module.TEXTURES:
        if generation.kind == record_module.LAYOUT_ANSWER:
            line = layout_retarget.complete(bpy.context, CONNECTION.session, generation,
                                            project_frame(bpy.context), textures_directory(), painter_state())
        elif generation.kind == record_module.CARRY_ANSWER:
            line = guest_carry.complete(bpy.context, CONNECTION.session, generation,
                                        project_frame(bpy.context), painter_state())
        else:
            if generation.record.get("transport") != texture_payload.TRANSPORT:
                raise RuntimeError("reload RuriBridge in Painter before transferring textures")
            if generation.record.get("document_id") != _document_id:
                raise RuntimeError("the Blender document changed; send the textures again")
            line = texture_ingest.ingest(generation, _texture_destination())
        refresh_view(force=True)
        return line
    if topic is topic_module.ANIMATION:
        path = generation.directory / generation.record["scene_file"]
        return glb_ingest.apply_performance(
            path, bpy.context.active_object,
            name="{0}_{1}".format(generation.record.get("source", "bridge"),
                                  generation.number))
    if topic is topic_module.REQUEST:
        asked = generation.record.get("for")
        if not topic_module.can_answer(asked, HOST.capabilities):
            return None
        if asked == record_module.ASK_FOR_MESH:
            return send_mesh(bpy.context)
        if asked == record_module.ASK_TO_BIND:
            return bind(generation.record["texture_set"], generation.record["material"])
        if asked == record_module.ASK_FOR_SHADING:
            rows, _skipped = push_shader(bpy.context, generation.record["texture_sets"])
            return "pushed the shader of {0} Texture Set(s) to Painter".format(len(rows))
        if asked == record_module.ASK_FOR_IMAGE:
            return _publish_image(generation.record)
        if asked == record_module.ASK_FOR_INPUTS:
            return material_inputs.bake(
                CONNECTION.session.publisher(topic_module.INPUTS), generation.record,
                mesh_publish.worn_materials(mesh_publish.scope(bpy.context.view_layer)))
    raise RuntimeError(
        "nothing here receives {0!r} yet, and the topic says this application "
        "hears it".format(topic.key))


def _describe(report):
    """One line about a textures arrival, saying what is waiting and why."""
    results = [entry for entry in report if not entry["layer"]]
    parts = []
    if results:
        placed = sum(sum(entry["placed"].values()) for entry in results)
        homeless = [entry["texture_set"] for entry in results if not entry["materials"]]
        stood_up = [entry for entry in results if entry["stood_up"] is not None]
        parts.append("{0} Texture Set(s) in, {1} channel(s) placed".format(
            len(results), placed))
        if stood_up:
            took = {material: slots for entry in stood_up
                    for material, slots in entry["stood_up"]["taken"].items()}
            parts.append("{0} material(s) took {1} texture(s) from Painter".format(
                len(took), sum(len(slots) for slots in took.values())))
        flat = [entry["texture_set"] for entry in stood_up if entry["stood_up"]["flat"]]
        if flat:
            parts.append("nothing painted on {0}, so its materials keep their textures".format(
                ", ".join(flat)))
        refused = ["{0}{1}: {2}".format(entry["texture_set"], " " + slot if slot else "", why)
                   for entry in stood_up for slot, why in sorted(entry["stood_up"]["refused"].items())]
        if refused:
            LOG.warning("not stood up: %s", "; ".join(refused))
            parts.append("{0} texture(s) not stood up (see the log)".format(len(refused)))
        if homeless:
            parts.append("nothing here paints into {0}".format(", ".join(homeless)))
    for entry in report:
        if entry["layer"]:
            parts.append("layer {0} of {1}: {2} image(s), kept out of the materials".format(
                entry["layer"], entry["texture_set"], len(entry["images"])))
    return "; ".join(parts)


def pump():
    """Consume what the others published since the last pump.

    A generation that raises is acknowledged all the same: leaving it unread
    would retry it at every tick forever, turning one bad payload into a channel
    that never moves again. The failure belongs in the log, not in the queue.
    """
    if not CONNECTION.is_open:
        return []
    handled = []
    said = []
    for endpoint, generation in CONNECTION.session.incoming():
        try:
            result = _receive(endpoint.topic, generation)
            handled.append((endpoint.topic.key, generation.number, result))
            if isinstance(result, str):
                said.append(result)
            elif endpoint.topic is topic_module.TEXTURES:
                said.append(_describe(result))
        except Exception as error:
            LOG.error("%s generation %d from %s failed and is being skipped: %s",
                      endpoint.topic.key, generation.number, endpoint.peer, error)
            said.append("{0} from {1} failed: {2}".format(
                endpoint.topic.key, endpoint.peer, error))
            handled.append((endpoint.topic.key, generation.number, None))
        endpoint.reader.acknowledge(generation)
    for endpoint, payload in CONNECTION.session.changed_state():
        if endpoint.topic is topic_module.PRESENCE:
            CONNECTION.peers[endpoint.peer] = payload
            remember_painter_executable(payload.get("host_executable"))
            if endpoint.peer == PAINTER.name:
                settled = surface_crossing.settle(payload)
                if settled:
                    said.append(settled)
            _tag_redraw()
        elif endpoint.topic is topic_module.SHADING:
            try:
                line = shader_ingest.take(payload, mesh_publish.scope(bpy.context.view_layer))
            except Exception as error:
                LOG.error("the shader from %s could not be taken: %s", endpoint.peer, error)
                line = "shader not taken: {0}".format(error)
            handled.append((endpoint.topic.key, None, line))
            said.append(line)
    said = [line for line in said if line]
    if said:
        say("; ".join(said))
    return handled


def _timer():
    if not CONNECTION.is_open:
        return None
    try:
        pump()
        _view["ticks"] += 1
        if _view["ticks"] >= PRESENCE_TICKS:
            _view["ticks"] = 0
            refresh_view()
        CONNECTION.session.touch()
    except Exception as error:
        LOG.error("pump failed: %s", error)
        say("pump failed: {0}".format(error))
    return POLL_SECONDS


@bpy.app.handlers.persistent
def _ruri_bridge_after_load(_path):
    """A different document is open: its table is a different table."""
    global _document_id, _unsaved_textures
    _document_id = uuid.uuid4().hex
    _unsaved_textures = None
    _view["fingerprint"] = None
    if CONNECTION.is_open:
        refresh_view(force=True)


def _tag_redraw():
    manager = getattr(bpy.context, "window_manager", None)
    if manager is None:
        return
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _start_timer():
    if not bpy.app.timers.is_registered(_timer):
        bpy.app.timers.register(_timer, first_interval=POLL_SECONDS, persistent=True)


def _stop_timer():
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)


# -- where the other applications live ---------------------------------------------------

def painter_executable():
    """The configured path, or whatever Windows recorded about the install."""
    stored = preferences()
    if stored.painter_executable:
        return bpy.path.abspath(stored.painter_executable)
    return painter_host.discover_executable()


def remember_painter_executable(path):
    stored = preferences()
    if path and not stored.painter_executable:
        stored.painter_executable = path
        LOG.info("learned where Painter lives: %s", path)


def _start_painter():
    """Start Painter if nobody is answering. Says why when it does not."""
    if painter_is_attached():
        return False
    if painter_host.is_running():
        raise RuntimeError("Painter is running but its RuriBridge plugin is off; switch "
                           "it on in Painter's Python menu")
    remember_painter_executable(painter_host.launch(
        painter_executable(), os.environ.get("RURI_BRIDGE_SESSION",
                                             arena_module.DEFAULT_SESSION)))
    return True


def _cascadeur_hint():
    stored = preferences()
    return bpy.path.abspath(stored.cascadeur_executable) if stored.cascadeur_executable else ""


class RuriBridgePreferences(bpy.types.AddonPreferences):
    """What is true of this computer, not of the file being worked on."""

    bl_idname = ADDON

    painter_executable: bpy.props.StringProperty(
        name="Painter",
        description="Substance 3D Painter, started when a mesh is sent and nobody is "
                    "answering. Filled from the Windows registry on its own",
        subtype="FILE_PATH", default="")
    textures_folder: bpy.props.StringProperty(
        name="Textures Folder",
        description="The folder beside the .blend where Painter writes the textures "
                    "and this document reads them",
        default="textures")
    cascadeur_executable: bpy.props.StringProperty(
        name="Cascadeur",
        description="Cascadeur, summoned to look at a published performance",
        subtype="FILE_PATH", default="")

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.prop(self, "painter_executable")
        row.operator(RURIBRIDGE_OT_locate_painter.bl_idname, text="", icon="VIEWZOOM")
        layout.prop(self, "textures_folder")
        row = layout.row(align=True)
        row.prop(self, "cascadeur_executable")
        row.operator(RURIBRIDGE_OT_locate_cascadeur.bl_idname, text="", icon="VIEWZOOM")


# -- operators ------------------------------------------------------------------------------

class RURIBRIDGE_OT_send_mesh(bpy.types.Operator):
    bl_idname = "ruri_bridge.send_mesh"
    bl_label = "更新网格"
    bl_description = ("把所有可见网格换进 Painter,保留 Painter 已有的图层。多出来的材质直接在 Painter 里新建 Texture Set,"
                      "材质改名的 Texture Set 会跟着改名,换了 Texture Set 的面会带着颜料一起走,"
                      "隐藏的材质在 Painter 里的 Texture Set 会连图层一起删掉。"
                      "有图层但这边没有任何材质在画的别的 Texture Set 会让替换中止")

    def invoke(self, context, event):
        refresh_view()
        try:
            lines, asks = pending(context)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not asks:
            return self.execute(context)
        return context.window_manager.invoke_confirm(
            self, event, title="更新网格", message="; ".join(lines), confirm_text="更新")

    def execute(self, context):
        try:
            started = _start_painter()
            line = send_mesh(context)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        say("{0}{1}".format(line, ";Painter 正在启动,打开后会接收" if started else ""))
        return {"FINISHED"}


def _scope(properties):
    return "当前材质的 Texture Set" if properties.selected else "全部 Texture Set"


class RURIBRIDGE_OT_repair_mesh(bpy.types.Operator):
    bl_idname = "ruri_bridge.repair_mesh"
    verb, subject = "更新网格并保住", "绘画"
    bl_label = verb + subject
    selected: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return ("更新网格,并让 Painter 保住 {0} 已经画上去的一切:UV 没动、网格变了,所有图层(笔触、填充、点选、"
                "生成器、实例……)原封不动留在一个隐藏的画布纹理集里,照旧在原来的网格上重放;新网格上的纹理集按同一个 "
                "UV 位置读它,画上去的东西落回原来的 UV 位置。Painter 会存盘、关掉工程、在另一个进程里改文件、"
                "重开工程再换网格,工程要先存过盘".format(_scope(properties)))

    def execute(self, context):
        try:
            texture_sets = [selected_texture_set(context)] if self.selected else None
            line = send_mesh(context, repair=repair_request(texture_sets))
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        say(line)
        return {"FINISHED"}


def _scoped(operator, context, act):
    """Run one push or pull on every Texture Set, or the active material's, and say so."""
    try:
        texture_sets = [selected_texture_set(context)] if operator.selected else None
        line = act(context, texture_sets, texture_sets[0] if texture_sets else "全部 Texture Set")
    except Exception as error:
        operator.report({"ERROR"}, str(error))
        return {"CANCELLED"}
    say(line)
    return {"FINISHED"}


def _pushed_shader(context, texture_sets, named):
    rows, skipped = push_shader(context, texture_sets)
    line = "已把 {0} 的材质参数推送到 Painter".format(
        named if texture_sets else "{0} 个 Texture Set".format(len(rows)))
    if skipped:
        line += ";已跳过 " + ", ".join("{0} ({1})".format(texture_set, why)
                                         for texture_set, why in sorted(skipped.items()))
    return line


def _pushed_textures(_context, texture_sets, named):
    push_textures(texture_sets)
    return "正在把 {0} 的贴图推送到 Painter".format(named)


def _pulled_materials(_context, texture_sets, named):
    pull_materials(texture_sets)
    return "正在从 Painter 拉取 {0} 的材质(贴图和着色器参数)".format(named)


class RURIBRIDGE_OT_push_shader(bpy.types.Operator):
    bl_idname = "ruri_bridge.push_shader"
    verb, subject = "推送", "材质参数"
    bl_label = verb + subject
    selected: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return ("把 {0} 在 Painter 里设成画它的材质的着色器,带全部参数。同一着色器整行照搬,"
                "不同着色器只推双方都有的参数".format(_scope(properties)))

    def execute(self, context):
        return _scoped(self, context, _pushed_shader)


class RURIBRIDGE_OT_push_textures(bpy.types.Operator):
    bl_idname = "ruri_bridge.push_textures"
    verb, subject = "推送", "贴图"
    bl_label = verb + subject
    selected: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return ("用画 {0} 的材质的贴图在 Painter 里立起一个独立图层,垫在其余图层之下,"
                "前提是 Painter 跑的是同一着色器".format(_scope(properties)))

    def execute(self, context):
        return _scoped(self, context, _pushed_textures)


class RURIBRIDGE_OT_pull_materials(bpy.types.Operator):
    bl_idname = "ruri_bridge.pull_materials"
    verb, subject = "拉取", "材质"
    bl_label = verb + subject
    selected: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return ("把 Painter 里 {0} 画的内容和着色器参数一起拉回画它的材质:贴图导出到本文档的"
                "贴图文件夹并接进这些材质,参数写进这些材质".format(_scope(properties)))

    def execute(self, context):
        return _scoped(self, context, _pulled_materials)


class RURIBRIDGE_OT_pull_selected_layer(bpy.types.Operator):
    bl_idname = "ruri_bridge.pull_selected_layer"
    bl_label = "拉取选中图层"
    bl_description = "让 Painter 单独导出它那边选中的图层到本文档的贴图文件夹,只以图片形式到达,不会接进任何材质"

    def execute(self, context):
        try:
            pull_selected_layer()
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        say("已向 Painter 请求选中图层")
        return {"FINISHED"}


_MATERIAL_ITEMS = []


def _material_items(_self, _context):
    """The worn materials a Texture Set nothing paints can be bound to: painting into Painter, with no
    Texture Set of their own there. Kept alive on purpose: Blender reads enum strings after this
    returns, and a list it does not hold can be gone by then."""
    held = set(painter_texture_sets())
    _MATERIAL_ITEMS[:] = [(row["name"], row["name"], "on {0}".format(", ".join(row["objects"][:3])))
                          for row in _view["materials"] if row["texture_set"] and row["name"] not in held]
    return _MATERIAL_ITEMS


class RURIBRIDGE_OT_bind(bpy.types.Operator):
    bl_idname = "ruri_bridge.bind"
    bl_label = "Painted By"
    bl_description = ("Choose the material that paints into this Texture Set: it takes the material's "
                      "name, every layer kept, with an Update Mesh")
    bl_property = "material"

    texture_set: bpy.props.StringProperty()
    material: bpy.props.EnumProperty(items=_material_items)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            say(bind(self.texture_set, self.material))
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class RURIBRIDGE_OT_drop_in_painter(bpy.types.Operator):
    bl_idname = "ruri_bridge.drop_in_painter"
    bl_label = "Delete In Painter"
    bl_description = ("Delete this Texture Set in Painter, layers and all: nothing here paints into it any "
                      "more. The mesh goes now; a face whose paint lived in it takes the layers of the "
                      "Texture Set it paints into now")

    texture_set: bpy.props.StringProperty(
        description="The Texture Set to delete; empty for every one nothing here paints into")

    def _chosen(self, context):
        return [self.texture_set] if self.texture_set else unpainted_texture_sets(context)

    def invoke(self, context, event):
        chosen = self._chosen(context)
        layers = painter_texture_sets()
        return context.window_manager.invoke_confirm(
            self, event, title="Delete In Painter",
            message="Delete {0} in Painter, {1} layer(s) with it? There is no undo for it".format(
                ", ".join(chosen), sum(layers.get(name, 0) for name in chosen)),
            confirm_text="Delete", icon="WARNING")

    def execute(self, context):
        try:
            say(drop_in_painter(context, self._chosen(context)))
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class RURIBRIDGE_OT_exclude(bpy.types.Operator):
    bl_idname = "ruri_bridge.exclude"
    bl_label = "Keep Out Of Painter"
    bl_description = "Keep this material's faces out of Painter, or let them back in"

    material: bpy.props.StringProperty()
    excluded: bpy.props.BoolProperty()

    @classmethod
    def description(cls, context, properties):
        if properties.excluded:
            return ("Hide {0}: Update Mesh stops sending its faces and deletes its Texture Set in "
                    "Painter, layers and all. It waits in the Hidden list below, where it can be "
                    "let back in".format(properties.material))
        return ("Let {0} back into Painter: the next Update Mesh sends its faces and makes it a "
                "new Texture Set there".format(properties.material))

    def execute(self, context):
        try:
            exclude(self.material, self.excluded)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class RuriBridgeRetargetSettings(bpy.types.PropertyGroup):
    """The two UV maps a layout change goes between, kept with the scene."""

    source: bpy.props.StringProperty(
        name="Source UV",
        description="The UV map the Texture Set's textures are laid out in now: the one its "
                    "meshes render with, which Painter paints in. It takes the new layout")
    target: bpy.props.StringProperty(
        name="Target UV",
        description="The UV map holding the layout the textures move to. It keeps the old "
                    "layout afterwards, and Painter's layers made for that layout read it there")


class RURIBRIDGE_OT_retarget_layout(bpy.types.Operator):
    bl_idname = "ruri_bridge.retarget_layout"
    bl_label = "Retarget Layout"
    bl_description = ("Move the active material's Texture Set from the layout the Source UV "
                      "holds to the one the Target UV holds: the two maps swap on its faces, so "
                      "the Source UV takes the new layout and the Target UV keeps the old one. "
                      "Painter keeps every layer and lays its mesh maps out again, and the "
                      "material's own pictures are laid out again beside them. Run it again "
                      "to swap back")

    def execute(self, context):
        try:
            say(retarget_layout(context))
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


#: The texture nodes whose four lanes are open in Pull Mapping, by (material, node): how
#: the panel is folded, not a fact of the document, so it is written nowhere.
_open_lanes = set()
_MAP_ITEMS = []


def _map_items(operator, _context):
    """Painter's maps for the Texture Set the operator's material paints into: whole maps
    for a node, map components for a lane. Kept alive on purpose (see ``_material_items``)."""
    material = bpy.data.materials.get(operator.material)
    maps = painter_maps(mesh_publish.texture_set_of(material))[0] if material is not None else []
    if operator.lane < 0:
        items = [(NOTHING, "Not pulled", "This texture takes nothing from Painter")]
        items.extend((name, name, "All of {0}, unchanged".format(name)) for name in maps)
    else:
        items = [(NOTHING, "Keep its own", "This lane keeps what the texture has there")]
        items.extend(("{0}:{1}".format(name, index), "{0}.{1}".format(name, letter),
                      "Lane {0} of {1}".format(letter, name))
                     for name in maps for index, letter in enumerate(slot_compose.LANES))
    _MAP_ITEMS[:] = items
    return _MAP_ITEMS


class _OnTextureNode:
    material: bpy.props.StringProperty()
    node: bpy.props.StringProperty()
    lane: bpy.props.IntProperty(default=-1)


class RURIBRIDGE_OT_map_texture(_OnTextureNode, bpy.types.Operator):
    bl_idname = "ruri_bridge.map_texture"
    bl_label = "Take From Painter"
    bl_description = "Choose which of Painter's maps this texture takes, or this lane of it"
    bl_property = "choice"

    choice: bpy.props.EnumProperty(items=_map_items)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            map_texture(self.material, self.node, self.lane, self.choice)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _tag_redraw()
        return {"FINISHED"}


class RURIBRIDGE_OT_invert_lane(_OnTextureNode, bpy.types.Operator):
    bl_idname = "ruri_bridge.invert_lane"
    bl_label = "Invert Lane"
    bl_description = "Take one minus what this lane takes, as smoothness is of roughness"

    def execute(self, context):
        try:
            invert_lane(self.material, self.node, self.lane)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _tag_redraw()
        return {"FINISHED"}


class RURIBRIDGE_OT_open_lanes(_OnTextureNode, bpy.types.Operator):
    bl_idname = "ruri_bridge.open_lanes"
    bl_label = "Lanes"
    bl_description = "Show or hide this texture's four lanes"

    def execute(self, context):
        key = (self.material, self.node)
        if key in _open_lanes:
            _open_lanes.discard(key)
        else:
            _open_lanes.add(key)
        _tag_redraw()
        return {"FINISHED"}


class RURIBRIDGE_OT_reset_mapping(bpy.types.Operator):
    bl_idname = "ruri_bridge.reset_mapping"
    bl_label = "Land By Name"
    bl_description = ("Drop this material's table: Painter's maps land in the texture nodes "
                      "named after them again, and the missing ones are made")

    material: bpy.props.StringProperty()

    def execute(self, context):
        try:
            reset_mapping(self.material)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _tag_redraw()
        return {"FINISHED"}


class RURIBRIDGE_OT_start_painter(bpy.types.Operator):
    bl_idname = "ruri_bridge.start_painter"
    bl_label = "Start Painter"
    bl_description = "Start Substance 3D Painter; it attaches on its own"

    def execute(self, context):
        try:
            started = _start_painter()
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        say("starting Painter" if started else "Painter is already attached")
        return {"FINISHED"}


class RURIBRIDGE_OT_reattach(bpy.types.Operator):
    bl_idname = "ruri_bridge.reattach"
    bl_label = "Reattach"
    bl_description = "Attach to the bridge session again"

    def execute(self, context):
        try:
            CONNECTION.open(os.environ.get("RURI_BRIDGE_SESSION",
                                           arena_module.DEFAULT_SESSION))
            _start_timer()
            refresh_view(force=True)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class RURIBRIDGE_OT_locate_painter(bpy.types.Operator):
    bl_idname = "ruri_bridge.locate_painter"
    bl_label = "Find Painter"
    bl_description = "Read Painter's install path out of the Windows registry"

    def execute(self, context):
        found = painter_host.discover_executable()
        if found is None:
            self.report({"ERROR"}, "Windows has no record of a Painter install")
            return {"CANCELLED"}
        preferences().painter_executable = found
        self.report({"INFO"}, found)
        return {"FINISHED"}


class RURIBRIDGE_OT_locate_cascadeur(bpy.types.Operator):
    bl_idname = "ruri_bridge.locate_cascadeur"
    bl_label = "Find Cascadeur"
    bl_description = "Read Cascadeur's install path out of the Windows registry"

    def execute(self, context):
        found = summon_module.locate(peers_module.CASCADEUR)
        if not found:
            self.report({"WARNING"}, "Windows has no registration for cascadeur.exe")
            return {"CANCELLED"}
        preferences().cascadeur_executable = found
        self.report({"INFO"}, found)
        return {"FINISHED"}


def publish_animation(context):
    """Publish the performance on the selected rig, as a GLB carrying only it.

    Blender's own exporter writes it: a second writer for a format the
    application already writes is a second set of rounding. Only the active
    actions go -- a character file keeps every take it was given, and the thing
    being handed over is the one on the rig.
    """
    if not CONNECTION.is_open:
        raise RuntimeError("not attached to a bridge session")
    publisher = CONNECTION.session.publisher(topic_module.ANIMATION)
    with publisher.staging() as staging:
        target = staging.path(record_module.SCENE_FILE_NAME)
        bpy.ops.export_scene.gltf(
            filepath=str(target), export_format="GLB", use_selection=True,
            export_animations=True, export_animation_mode="ACTIVE_ACTIONS",
            export_skins=True, export_yup=True, export_apply=False)
        if not target.exists():
            raise RuntimeError("the glTF exporter wrote nothing to {0}".format(target))
        return staging.publish(record_module.performance(
            HOST.name, record_module.SCENE_FILE_NAME, context.scene.name,
            frame_start=context.scene.frame_start, frame_end=context.scene.frame_end,
            fps=context.scene.render.fps))


def _summon_cascadeur():
    try:
        return " ".join(summon_module.summon(
            peers_module.CASCADEUR.name, hint=_cascadeur_hint()))
    except summon_module.SummonError as error:
        LOG.warning("could not summon Cascadeur: %s", error)
        return ""


class RURIBRIDGE_OT_send_animation(bpy.types.Operator):
    bl_idname = "ruri_bridge.send_animation"
    bl_label = "Send Rig And Animation"
    bl_description = "Publish the selected rig and what it is doing, then summon Cascadeur"

    def execute(self, context):
        try:
            generation = publish_animation(context)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        knocked = _summon_cascadeur()
        say("sent the rig and its animation, generation {0}{1}".format(
            generation.number, "; summoned Cascadeur" if knocked else ""))
        return {"FINISHED"}


class RURIBRIDGE_OT_fetch_animation(bpy.types.Operator):
    bl_idname = "ruri_bridge.fetch_animation"
    bl_label = "Fetch Animation"
    bl_description = ("Ask Cascadeur for what it has and summon it to answer; it lands "
                      "on the active armature")

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def execute(self, context):
        try:
            generation = _ask(record_module.ASK_FOR_ANIMATION)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        knocked = _summon_cascadeur()
        say("asked Cascadeur, generation {0}{1}".format(
            generation.number, "; summoned it" if knocked else "; could not summon it"))
        return {"FINISHED"}


# -- the panel ----------------------------------------------------------------------------------

def _project_label(state):
    document = state.get("document") or ""
    return os.path.basename(document) if document else "no project open"


def _draw_status(layout):
    box = layout.box()
    if not CONNECTION.is_open:
        row = box.row()
        row.label(text="Not attached", icon="UNLINKED")
        row.operator(RURIBRIDGE_OT_reattach.bl_idname, text="", icon="FILE_REFRESH")
        return False
    if not painter_is_attached():
        row = box.row()
        row.label(text="Painter is not running", icon="UNLINKED")
        row.operator(RURIBRIDGE_OT_start_painter.bl_idname, text="", icon="PLAY")
        return True
    box.label(text="Painter: " + _project_label(painter_state()), icon="LINKED")
    return True


def _draw_table(layout):
    state = painter_state() if painter_is_attached() else {}
    sets = list(state.get("texture_sets") or [])
    rows = _view["materials"]
    by_set = {}
    for row in rows:
        if row["texture_set"]:
            by_set.setdefault(row["texture_set"], []).append(row["name"])
    hidden = set(kept_out_materials())
    if sets:
        box = layout.box()
        box.label(text="Texture Sets in Painter")
        for entry in sets:
            name = entry["name"]
            painters = by_set.get(name, [])
            line = box.row(align=True)
            if not painters and name in hidden:
                line.label(text=name, icon="HIDE_ON")
                line.label(text="hidden: goes with the next Update Mesh")
                continue
            orphan = entry.get("layers", 0) and not painters
            line.label(text=name, icon="ERROR" if orphan else "TEXTURE")
            if not painters:
                label = ("nothing paints it ({0} layers)".format(entry.get("layers", 0))
                         if orphan else "nothing paints it")
                operator = line.operator(RURIBRIDGE_OT_bind.bl_idname, text=label, icon="DOWNARROW_HLT")
                operator.texture_set = name
            if orphan:
                operator = line.operator(RURIBRIDGE_OT_drop_in_painter.bl_idname, text="", icon="TRASH")
                operator.texture_set = name
            for painter in painters:
                operator = line.operator(RURIBRIDGE_OT_exclude.bl_idname, text="",
                                         icon="HIDE_OFF")
                operator.material, operator.excluded = painter, True
    orphans = [entry for entry in sets
               if entry.get("layers", 0) and not by_set.get(entry["name"]) and entry["name"] not in hidden]
    if len(orphans) > 1:
        operator = box.operator(RURIBRIDGE_OT_drop_in_painter.bl_idname,
                                text="Delete {0} Unpainted In Painter".format(len(orphans)), icon="TRASH")
        operator.texture_set = ""
    known = {entry["name"] for entry in sets}
    fresh = [row for row in rows if row["texture_set"] and row["texture_set"] not in known]
    if fresh:
        box = layout.box()
        box.label(text="New In Painter With The Next Update Mesh")
        for row in fresh:
            line = box.row(align=True)
            line.label(text=row["name"], icon="ADD")
            operator = line.operator(RURIBRIDGE_OT_exclude.bl_idname, text="",
                                     icon="HIDE_OFF")
            operator.material, operator.excluded = row["name"], True
    standby = kept_out_materials()
    if standby:
        box = layout.box()
        box.label(text="Hidden: not in Painter ({0})".format(len(standby)))
        for name in standby:
            line = box.row(align=True)
            line.label(text=name, icon="MATERIAL")
            operator = line.operator(RURIBRIDGE_OT_exclude.bl_idname, text="", icon="HIDE_ON")
            operator.material, operator.excluded = name, False
    if _view["bare"]:
        box = layout.box()
        box.label(text="No material, not sent")
        for name in _view["bare"]:
            box.label(text=name, icon="MESH_DATA")


def _draw_scoped(column, operator, icon):
    """One operator's two buttons -- every Texture Set, or the active material's -- each naming
    the act, the scope and what it acts on."""
    row = column.row(align=True)
    row.operator(operator.bl_idname, text=operator.verb + "全部" + operator.subject,
                 icon=icon).selected = False
    row.operator(operator.bl_idname,
                 text=operator.verb + "选中" + operator.subject).selected = True


class RURIBRIDGE_PT_panel(bpy.types.Panel):
    bl_label = "RuriBridge"
    bl_idname = "RURIBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RuriBridge"

    def draw(self, context):
        layout = self.layout
        attached = _draw_status(layout)
        sending = layout.column(align=True)
        sending.enabled = CONNECTION.is_open
        sending.scale_y = 1.3
        sending.operator(RURIBRIDGE_OT_send_mesh.bl_idname, icon="EXPORT")
        _draw_scoped(sending, RURIBRIDGE_OT_repair_mesh, "MOD_MESHDEFORM")
        column = layout.column(align=True)
        column.enabled = attached
        column.scale_y = 1.3
        _draw_scoped(column, RURIBRIDGE_OT_pull_materials, "IMPORT")
        column.operator(RURIBRIDGE_OT_pull_selected_layer.bl_idname, icon="RENDERLAYERS")
        if attached:
            _draw_table(layout)
        if _status[0]:
            layout.label(text=_status[0], icon="INFO")


class RURIBRIDGE_PT_push(bpy.types.Panel):
    bl_label = "推送(会覆盖 Painter,谨慎)"
    bl_idname = "RURIBRIDGE_PT_push"
    bl_parent_id = "RURIBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RuriBridge"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        column = self.layout.column(align=True)
        column.enabled = CONNECTION.is_open
        column.scale_y = 1.3
        _draw_scoped(column, RURIBRIDGE_OT_push_shader, "MATERIAL")
        _draw_scoped(column, RURIBRIDGE_OT_push_textures, "TEXTURE")


def _lane_text(lane):
    if not lane["map"]:
        return "keep"
    text = "{0}.{1}".format(lane["map"], slot_compose.LANES[lane["component"]])
    return "1 - " + text if lane["invert"] else text


def _node_text(lanes):
    whole_map = slot_compose.whole_map_of(lanes)
    if whole_map:
        return whole_map
    if not any(lane["map"] for lane in lanes):
        return "not pulled"
    return "  ".join("{0} {1}".format(letter, _lane_text(lane))
                     for letter, lane in zip(slot_compose.LANES, lanes) if lane["map"])


def _on_node(operator, material, node, lane=-1):
    operator.material, operator.node, operator.lane = material.name, node.name, lane


def _draw_mapping(layout, material, texture_set):
    """One material's table: each texture node, what it takes, and its lanes when open."""
    box = layout.box()
    header = box.row(align=True)
    header.label(text="{0} -> {1}".format(material.name, texture_set), icon="MATERIAL")
    try:
        table = texture_ingest.mapping_of(material)
    except RuntimeError as error:
        box.label(text=str(error), icon="ERROR")
        header.operator(RURIBRIDGE_OT_reset_mapping.bl_idname, text="",
                        icon="LOOP_BACK").material = material.name
        return
    if table:
        header.operator(RURIBRIDGE_OT_reset_mapping.bl_idname, text="",
                        icon="LOOP_BACK").material = material.name
    maps, why = painter_maps(texture_set)
    if why:
        box.label(text=why, icon="INFO")
    landing = {} if table else texture_ingest.landing_by_name(material, maps)
    nodes = texture_nodes(material)
    if not nodes:
        box.label(text="No Image Texture node: maps land by name, in nodes made for them",
                  icon="INFO")
    for node in nodes:
        if node.name in table:
            lanes = table[node.name]
        elif node.name in landing:
            lanes = slot_compose.whole(landing[node.name])
        else:
            lanes = [slot_compose.keep_lane() for _ in slot_compose.LANES]
        opened = (material.name, node.name) in _open_lanes
        line = box.row(align=True)
        _on_node(line.operator(RURIBRIDGE_OT_open_lanes.bl_idname, text="", emboss=False,
                               icon="DOWNARROW_HLT" if opened else "RIGHTARROW"), material, node)
        line.label(text=node.label or node.name, icon="IMAGE_DATA")
        text = _node_text(lanes)
        if node.name in landing:
            text = "by name: " + text
        _on_node(line.operator(RURIBRIDGE_OT_map_texture.bl_idname, text=text,
                               icon="DOWNARROW_HLT"), material, node)
        if not opened:
            continue
        for index, letter in enumerate(slot_compose.LANES):
            lane_line = box.row(align=True)
            lane_line.separator(factor=3.0)
            lane_line.label(text=letter)
            _on_node(lane_line.operator(RURIBRIDGE_OT_map_texture.bl_idname,
                                        text=_lane_text(lanes[index])), material, node, index)
            _on_node(lane_line.operator(RURIBRIDGE_OT_invert_lane.bl_idname, text="",
                                        icon="ARROW_LEFTRIGHT", depress=lanes[index]["invert"]),
                     material, node, index)


class RURIBRIDGE_PT_pull_mapping(bpy.types.Panel):
    bl_label = "Pull Mapping"
    bl_idname = "RURIBRIDGE_PT_pull_mapping"
    bl_parent_id = "RURIBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RuriBridge"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        rows = [row for row in _view["materials"] if row["texture_set"]]
        generated = [row for row in rows if row["shader"]]
        if generated:
            layout.label(text="{0} generated material(s) take Painter's maps one to one".format(
                len(generated)), icon="CHECKMARK")
        for row in rows:
            material = bpy.data.materials.get(row["name"])
            if row["shader"] or material is None:
                continue
            _draw_mapping(layout, material, row["texture_set"])


def _wrapped(layout, context, text, icon):
    """A label broken into lines that fit the region, the icon on the first."""
    width = max(16, int(context.region.width / (7.0 * context.preferences.system.ui_scale)))
    line = ""
    lines = []
    for word in text.split(" "):
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = word if not line else line + " " + word
    lines.append(line)
    column = layout.column(align=True)
    for index, one in enumerate(lines):
        column.label(text=one, icon=icon if index == 0 else "BLANK1")


class RURIBRIDGE_PT_layout(bpy.types.Panel):
    bl_label = "Active Material"
    bl_idname = "RURIBRIDGE_PT_layout"
    bl_parent_id = "RURIBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RuriBridge"

    def draw(self, context):
        layout = self.layout
        object_reference = context.object
        material = object_reference.active_material if object_reference is not None else None
        if material is None:
            layout.label(text="No active material", icon="INFO")
            return
        texture_set = mesh_publish.texture_set_of(material)
        if not texture_set:
            row = layout.row(align=True)
            row.label(text="{0} is kept out of Painter".format(material.name), icon="HIDE_ON")
            operator = row.operator(RURIBRIDGE_OT_exclude.bl_idname, text="Let Back In", icon="HIDE_OFF")
            operator.material, operator.excluded = material.name, False
            return
        settings = context.scene.ruri_bridge_retarget
        box = layout.box()
        box.label(text="{0} -> {1}".format(material.name, texture_set), icon="MATERIAL")
        if object_reference.type == "MESH":
            render = mesh_publish.render_uv_layer(object_reference.data)
            if render is not None:
                box.label(text="Painted in {0!r}, the map it renders with".format(render.name), icon="UV")
            box.prop_search(settings, "source", object_reference.data, "uv_layers", icon="UV")
            box.prop_search(settings, "target", object_reference.data, "uv_layers", icon="UV")
        else:
            box.prop(settings, "source")
            box.prop(settings, "target")
        try:
            table = layouts.table_of_texture_set(texture_set, mesh_publish.painted_by(texture_set))
        except Exception as error:
            _wrapped(layout, context, str(error), "ERROR")
            return
        for index, entry in sorted(table["extra"].items(), key=lambda item: int(item[0])):
            _wrapped(box, context, "{0!r} holds an earlier layout Painter's layers read as UV set {1}; "
                     "keep it".format(entry["layer"], index), "UV_DATA")
        found = layout_retarget.problems(texture_set, settings.source, settings.target)
        if not painter_is_attached():
            found.insert(0, "Painter is not attached")
        row = layout.row()
        row.scale_y = 1.3
        row.enabled = CONNECTION.is_open and not found
        row.operator(RURIBRIDGE_OT_retarget_layout.bl_idname,
                     text="Retarget {0} -> {1}".format(settings.source or "?", settings.target or "?"),
                     icon="UV_SYNC_SELECT")
        for line in found:
            _wrapped(layout, context, line, "ERROR")


class RURIBRIDGE_PT_cascadeur(bpy.types.Panel):
    bl_label = "Cascadeur"
    bl_idname = "RURIBRIDGE_PT_cascadeur"
    bl_parent_id = "RURIBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RuriBridge"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        column = self.layout.column(align=True)
        column.enabled = CONNECTION.is_open
        column.operator(RURIBRIDGE_OT_send_animation.bl_idname, icon="ACTION")
        column.operator(RURIBRIDGE_OT_fetch_animation.bl_idname, icon="IMPORT")


_CLASSES = (RuriBridgePreferences, RuriBridgeRetargetSettings,
            RURIBRIDGE_OT_send_mesh, RURIBRIDGE_OT_repair_mesh, RURIBRIDGE_OT_push_shader,
            RURIBRIDGE_OT_push_textures, RURIBRIDGE_OT_pull_materials,
            RURIBRIDGE_OT_pull_selected_layer, RURIBRIDGE_OT_bind, RURIBRIDGE_OT_drop_in_painter,
            RURIBRIDGE_OT_exclude, RURIBRIDGE_OT_retarget_layout,
            RURIBRIDGE_OT_map_texture, RURIBRIDGE_OT_invert_lane,
            RURIBRIDGE_OT_open_lanes, RURIBRIDGE_OT_reset_mapping,
            RURIBRIDGE_OT_start_painter, RURIBRIDGE_OT_reattach,
            RURIBRIDGE_OT_locate_painter, RURIBRIDGE_OT_locate_cascadeur,
            RURIBRIDGE_OT_send_animation, RURIBRIDGE_OT_fetch_animation,
            RURIBRIDGE_PT_panel, RURIBRIDGE_PT_push, RURIBRIDGE_PT_layout, RURIBRIDGE_PT_pull_mapping,
            RURIBRIDGE_PT_cascadeur)


def register():
    log_module.install_stream_sink()
    for entry in _CLASSES:
        bpy.utils.register_class(entry)
    bpy.types.Scene.ruri_bridge_retarget = bpy.props.PointerProperty(type=RuriBridgeRetargetSettings)
    if _ruri_bridge_after_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_ruri_bridge_after_load)
    # A headless Blender that names no session stays out of the one the user's own Blender and Painter talk on.
    if bpy.app.background and "RURI_BRIDGE_SESSION" not in os.environ:
        return
    try:
        CONNECTION.open(os.environ.get("RURI_BRIDGE_SESSION", arena_module.DEFAULT_SESSION),
                        os.environ.get("RURI_BRIDGE_ROOT") or None)
        _start_timer()
    except Exception as error:
        LOG.error("could not attach on start: %s", error)


def unregister():
    _stop_timer()
    if _ruri_bridge_after_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_ruri_bridge_after_load)
    CONNECTION.close()
    del bpy.types.Scene.ruri_bridge_retarget
    for entry in reversed(_CLASSES):
        bpy.utils.unregister_class(entry)
