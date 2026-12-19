"""Run with Blender -b --factory-startup --python-exit-code 1 --python <this file>."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import nullcontext
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RuriBridge.Host import Blender
from RuriBridge.Host.Blender import image_payload, material_inputs, mesh_publish, texture_ingest
from RuriBridge.Kernel.cli import verify_surface
from RuriBridge.Kernel import record, texture_payload


with TemporaryDirectory() as folder:
    root = Path(folder)
    source = root / "old" / "Eyeshadow.png"
    source.parent.mkdir()
    stage = SimpleNamespace(path=lambda name: root / "wire" / name)
    stage.path("").mkdir()
    generated = bpy.data.images.new("Float image", 4, 4, alpha=True, float_buffer=True)
    generated.pixels[:] = [0.25, 0.5, 0.75, 1] * 16
    old = (generated.filepath, generated.file_format, generated.is_dirty)
    name = image_payload.write(stage, generated, "")
    assert (generated.filepath, generated.file_format, generated.is_dirty) == old
    assert name.endswith(".exr")
    reloaded = bpy.data.images.load(str(stage.path(name)))
    reloaded.colorspace_settings.name = "Non-Color"
    assert abs(reloaded.pixels[0] - 0.25) < 0.002, list(reloaded.pixels[:4])

    original = bpy.data.images.new("Original", 4, 4, alpha=True)
    original.file_format = "PNG"
    original.pixels[:] = [0.2, 0.4, 0.7, 1] * 16
    original.save(filepath=str(source), save_copy=True)
    expected = source.read_bytes()
    packed = bpy.data.images.load(str(source), check_existing=False)
    name = image_payload.write(stage, packed, str(source))
    assert stage.path(name).read_bytes() == expected
    packed.pack()
    source.unlink()
    name = image_payload.write(stage, packed, str(source))
    assert stage.path(name).read_bytes() == expected

    packed_values, _wide = material_inputs._source_values(packed)
    assert abs(packed_values[0, 0, 0] - 0.2) < 0.01
    (root / "wire" / "maps").mkdir()
    map_name = "BaseColor.png"
    (root / "wire" / "maps" / map_name).write_bytes(expected)
    entry = {"channel": "BaseColor", "files": [map_name], "color_space": "sRGB"}
    payload = record.textures("Substance", [{"name": "Test", "layer": "Layer", "maps": [entry]}])
    payload["transport"] = texture_payload.TRANSPORT
    generation = SimpleNamespace(directory=root / "wire", record=payload)
    destination = root / "entirely different project" / "textures"
    report = texture_ingest.ingest(generation, str(destination))
    assert report[0]["channels"] == ["BaseColor"]
    (root / "wire" / "maps" / map_name).unlink()
    assert (destination / map_name).read_bytes() == expected
    print("PASS: original file, packed missing source, dirty float image, and durable Blender ingest")


with TemporaryDirectory() as folder:
    Blender.register()
    try:
        root = Path(folder)
        stage = SimpleNamespace(path=lambda name: root / name, publish=lambda record: record)
        writer = SimpleNamespace(staging=lambda: nullcontext(stage))
        cube = bpy.context.object
        material = bpy.data.materials.new("My material")
        cube.data.materials.clear()
        cube.data.materials.append(material)
        material[mesh_publish.TEXTURE_SET_PROPERTY] = "Existing Painter Set"
        mesh = mesh_publish.publish(writer, [cube], record.frame(100))
        assert mesh["uv_sets"] == 1 and not ({"layouts", "repair", "carry"} & set(mesh))
        problems, counts = verify_surface(root / mesh["scene_file"], mesh)
        assert not problems, problems
        assert counts[(cube.name, "Existing Painter Set")] == len(cube.data.polygons)
        assert not hasattr(bpy.types.Scene, "ruri_bridge_retarget")
        print("PASS: Blender registers without removed operators and publishes a valid plain mesh")
    finally:
        Blender.unregister()
