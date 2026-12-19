# -*- coding: utf-8 -*-
"""The wire contract: which channels exist and what a generation carries.

A generation directory always holds ``record.json``. Bulk payloads sit beside it
under names this module names, so a consumer never guesses a path: it reads the
record and follows what the record says is there.

Every record is a plain dictionary. That is the point -- the bridge moves data
and does not know what either host will do with it. The material rows a mesh
record carries, for instance, are whatever the producing side considers a
material; the bridge neither interprets nor validates them, so a shader
generator can change its vocabulary without this module moving.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FORMAT_VERSION = 18

#: What a request is asking for. The only "kind" left, because it is the only
#: one that distinguishes something WITHIN a topic -- every other distinction is
#: the channel a record arrived on.
ASK_FOR_MESH = "mesh"
#: "State your materials for these Texture Sets": what is painted, rendered into the
#: folder named, and the shading parameters it is painted with. Answered by the
#: application with Texture Sets, on the textures topic and the shading topic -- one
#: errand, because textures that arrive without the parameters they were painted with
#: show something nobody painted.
ASK_FOR_MATERIALS = "materials"
#: "Render the layer you have selected, on its own": answered by the application with
#: Texture Sets, on the textures topic, as images kept out of every material.
ASK_FOR_LAYER = "layer"
ASK_FOR_ANIMATION = "anim"
#: "This Texture Set is painted by that material": answered by the application
#: that owns the materials, because it is the one that names what crosses.
ASK_TO_BIND = "bind"
#: "State your shading for these Texture Sets": answered by whichever side holds
#: shading parameters and was not the one asking, on the shading topic -- the same
#: errand pulls a shader either way.
ASK_FOR_SHADING = "shading"
#: "Cut these lanes out of your materials' textures": answered by the application
#: whose materials hold the textures, on the inputs topic.
ASK_FOR_INPUTS = "inputs"
ASK_FOR_IMAGE = "image"
IMAGE_ANSWER = "image_answer"
#: "Stand these Texture Sets up from my materials' textures": answered by the
#: application with Texture Sets, which knows what its shader reads and asks for
#: exactly that.
ASK_TO_TAKE_TEXTURES = "take_textures"
RECORD_FILE_NAME = "record.json"
#: A rig and its performance, as the animation tools on either side read it.
SCENE_FILE_NAME = "scene.glb"
#: The surface somebody paints on, as the texturing tool reads it.
SURFACE_FILE_NAME = "surface.fbx"
TEXTURE_DIRECTORY_NAME = "maps"

#: The texturing tool's own length unit, per metre. A project the bridge starts
#: measures in it, so a brush or a projection sized in centimetres means what it
#: says.
CENTIMETRES_PER_METRE = 100.0

COLOR_SPACE_SRGB = "sRGB"
COLOR_SPACE_DATA = "Non-Color"

CHANNEL_FORMAT_SRGB8 = "sRGB8"


class RecordError(RuntimeError):
    """A record that is absent, unreadable, or of an unexpected shape."""


def write(generation_directory, record):
    """Write the record last, after every payload beside it is complete."""
    directory = Path(generation_directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True)
    path = directory / RECORD_FILE_NAME
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(payload)
    return path


def checked(record, where):
    """The record, if it is in the shape this build speaks; refused by name otherwise.

    Two applications on one session run whatever copy of the bridge each loaded,
    and a record from another copy is missing what this one reads or means
    something else by it -- read anyway, it fails three calls later as a missing
    key nobody can trace back.
    """
    version = record.get("format_version")
    if version != FORMAT_VERSION:
        raise RecordError("{0} is record format {1}, this build speaks {2}: restart the "
                          "application that wrote it".format(where, version, FORMAT_VERSION))
    return record


def read(generation_directory):
    directory = Path(generation_directory)
    path = directory / RECORD_FILE_NAME
    if not path.exists():
        raise RecordError("generation {0} has no {1}".format(directory, RECORD_FILE_NAME))
    with open(path, "r", encoding="utf-8") as handle:
        return checked(json.load(handle), "generation {0}".format(directory))


def _base(kind, source):
    """Every record says who published it and what shape it is.

    ``kind`` is the shape, not the destination: where it goes was decided by the
    channel it was published on, and a record that also named its destination
    would be a second statement of the same thing.
    """
    return {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "source": source,
        "process_id": os.getpid(),
    }


def frame(scale, offset=(0.0, 0.0, 0.0)):
    """Where a modelling world lands inside a texturing project.

    A project keeps the frame its surface first arrived in, for life: a texturing
    tool places its 3D projections and re-projects its strokes relative to that
    frame, so a surface that arrives in any other one is a different surface to
    it. Positions in the file are ``scale`` times the world turned Y-up, plus
    ``offset``.
    """
    return {"scale": float(scale), "offset": [float(value) for value in offset]}


def same_frame(first, second, tolerance=1e-9):
    if not first or not second:
        return False
    if abs(float(first["scale"]) - float(second["scale"])) > tolerance * max(
            1.0, abs(float(first["scale"]))):
        return False
    return all(abs(float(a) - float(b)) <= tolerance * max(1.0, abs(float(a)))
               for a, b in zip(first["offset"], second["offset"]))


def mesh(source, scene_file, scene, materials, frame_of_project):
    """A surface with named materials and one render UV set."""
    record = _base("mesh", source)
    record.update(scene_file=scene_file, scene=scene, materials=materials,
                  frame=frame_of_project, uv_sets=1)
    return record


def performance(source, scene_file, scene_name, **timing):
    """A rig and what it does: the GLB beside the record, and when it plays."""
    record = _base("anim", source)
    record.update({
        "scene_file": scene_file,
        "scene": {"name": scene_name},
    })
    record.update(timing)
    return record


def request(source, asked_for, **details):
    """Ask another application to do a thing.

    One builder, not one per errand. An application that cannot read another's
    document has asking as its only move, and what it is asking for is a field
    rather than a channel -- so the third application asks for a model without a
    line of new plumbing anywhere.
    """
    record = _base("ask", source)
    record["for"] = asked_for
    record.update(details)
    return record


def image_answer(source, request_id, filename="", error=""):
    record = _base(IMAGE_ANSWER, source)
    record.update(request_id=request_id, file=filename, error=error)
    return record


def textures(source, texture_sets):
    """Rendered channels stored in the generation's maps folder.

    Filenames are relative to that folder. The receiving application decides
    where its own copies live. Each map carries its own colour space.

    A Texture Set whose materials run a generated shader the texturing side holds
    the same generation of also carries ``slots``: for each texture that shader
    samples, lane by lane, which exported map and component stands it up again, through
    which operation, and whether anyone can paint the input -- or ``slots_refused``,
    saying why not.
    """
    record = _base("tex", source)
    record.update({
        "texture_sets": texture_sets,
    })
    return record


def inputs(source, texture_sets):
    """A material's own textures, cut into the inputs a texturing tool's shader reads.

    Each Texture Set names the material the lanes came from, the shader they were cut
    for, and one file per input beside the record with the hash of its bytes -- so a
    reader that already holds those bytes does not take them in twice -- plus the
    inputs that could not be cut and why.
    """
    record = _base("inputs", source)
    record["texture_sets"] = texture_sets
    return record


def presence(source, document, texture_sets=(), materials=(), frame_of_project=None):
    """Current document, materials, Texture Sets and native mesh frame."""
    record = _base("here", source)
    record.update(document=document or "", texture_sets=list(texture_sets),
                  materials=list(materials), frame=frame_of_project)
    return record


def shading(source, values_by_texture_set, shader_url_by_texture_set=None,
            vocabulary_by_texture_set=None, shader_name_by_texture_set=None,
            lookups_by_texture_set=None, identity_by_texture_set=None):
    """The current value of every shading parameter, per Texture Set synced.

    State and not an event, so it rides in the control block: a value that has
    already been replaced has nothing to say. It names the Texture Sets being synced
    -- every one, or the one selected on whichever side asked -- and nothing else.

    ``identity_by_texture_set`` is the shader's own identity -- the one hash its
    generator stamped into every application's copy of it. Two equal identities
    mean the two sides run the same shader, so every value crosses as it is and the
    material's textures follow; two different ones mean only the names both shaders
    share can be trusted to mean the same thing.
    """
    record = _base("shade", source)
    record.update({
        "by_texture_set": values_by_texture_set,
        "shader_url_by_texture_set": shader_url_by_texture_set or {},
        "vocabulary_by_texture_set": vocabulary_by_texture_set or {},
        "shader_name_by_texture_set": shader_name_by_texture_set or {},
        "lookups_by_texture_set": lookups_by_texture_set or {},
        "identity_by_texture_set": identity_by_texture_set or {},
    })
    return record


def color_space_for(channel_format_name):
    """The one place a Painter channel format becomes a colour space name.

    The deciding fact is the format's storage, which Painter documents per
    ChannelFormat member: sRGB8 is the only member stored sRGB-encoded, and every
    other member is stored linear. So exactly one answer is an encoding, and the
    rest are values to be taken as they are.

    ``Channel.is_color`` is deliberately not consulted. It means RGB rather than
    grayscale, not perceptual colour -- a normal map is RGB16F and answers True --
    so letting it choose between linear colour and data marks every normal map in
    every default Painter project as colour.
    """
    if channel_format_name == CHANNEL_FORMAT_SRGB8:
        return COLOR_SPACE_SRGB
    return COLOR_SPACE_DATA
