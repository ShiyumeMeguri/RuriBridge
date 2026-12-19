"""Publish a single material image from the Blender process that owns it."""

import os
from pathlib import PureWindowsPath
import re
import shutil

import bpy

from ...Kernel.texture_payload import reserved_name
from . import pixels


_FILE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr",
               ".tga", ".bmp", ".hdr", ".psd"}


def _name(label, suffix):
    stem = PureWindowsPath(label).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")[:160]
    name = (stem or "Image") + suffix
    if reserved_name(name):
        name = "_" + name
    return name


def write(stage, image, source):
    """Prefer actual bytes; serialize in-memory pixels only when necessary."""
    if image.source not in {"FILE", "GENERATED"}:
        raise RuntimeError("use a single still image; use Pull Textures for UDIM materials")
    packed = image.packed_file
    suffix = PureWindowsPath(source or image.name).suffix.lower()
    if suffix not in _FILE_TYPES:
        suffix = {"JPEG": ".jpg", "TIFF": ".tiff", "OPEN_EXR": ".exr",
                  "TARGA": ".tga", "TARGA_RAW": ".tga", "BMP": ".bmp",
                  "HDR": ".hdr"}.get(image.file_format, ".png")
    label = PureWindowsPath(source).name if source else image.name
    filename = _name(label, suffix)
    if not image.is_dirty:
        if packed is not None:
            stage.path(filename).write_bytes(packed.data)
            return filename
        if source and os.path.isfile(source) and PureWindowsPath(source).suffix.lower() in _FILE_TYPES:
            try:
                shutil.copyfile(source, stage.path(filename))
                return filename
            except FileNotFoundError:
                pass  # It moved between checking and copying; try the pixels.
    if not image.has_data and len(image.pixels) == 0:
        raise RuntimeError("Blender has no pixels for " + label +
                           "; reload or pack the image in Blender")
    filename = _name(label, ".exr" if image.is_float else ".png")
    # Image.copy() does not copy unsaved pixel edits. Read them directly and
    # do not run the original datablock through Blender's colour-managed save.
    values, _wide = pixels.held_values(image)
    height, width = values.shape[:2]
    if image.is_float:
        scratch = bpy.data.images.new("RuriBridge transfer", width, height, alpha=True, float_buffer=True)
        try:
            scratch.colorspace_settings.name = "Non-Color"
            scratch.pixels.foreach_set(values.ravel())
            scratch.file_format = "OPEN_EXR"
            scratch.save(filepath=str(stage.path(filename)), save_copy=True)
        finally:
            bpy.data.images.remove(scratch)
    else:
        stage.path(filename).write_bytes(pixels.png(values, False))
    if not stage.path(filename).is_file():
        raise RuntimeError("Blender could not serialize " + label)
    return filename
