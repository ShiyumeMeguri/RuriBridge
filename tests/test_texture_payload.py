"""Local transport regression tests; no Painter project or UI needed."""

import ast
import contextlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RuriBridge.Kernel import record, texture_payload


class TexturePayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.target = self.root / "blender elsewhere"
        self.generation = SimpleNamespace(directory=self.root / "queue")
        (self.generation.directory / "maps" / "nested").mkdir(parents=True)

    def publish(self, names):
        self.generation.record = record.textures(
            "Substance", [{"maps": [{"files": names}]}])
        self.generation.record["transport"] = texture_payload.TRANSPORT

    def test_udim_transfer_stays_available_after_generation_is_deleted(self):
        names = ["nested/map_1001.png", "nested/map_1002.png"]
        for name in names:
            (self.generation.directory / "maps" / name).write_bytes(name.encode())
        self.publish(names)
        self.assertNotIn("directory", self.generation.record)
        texture_payload.receive_maps(self.generation, self.target)
        for name in names:
            (self.generation.directory / "maps" / name).unlink()
            self.assertEqual((self.target / name).read_bytes(), name.encode())

    def test_missing_file_does_not_replace_existing_map(self):
        name = "face.png"
        (self.generation.directory / "maps" / name).write_bytes(b"new")
        self.target.mkdir()
        (self.target / name).write_bytes(b"old")
        self.publish([name, "missing.png"])
        with self.assertRaises(RuntimeError):
            texture_payload.receive_maps(self.generation, self.target)
        self.assertEqual((self.target / name).read_bytes(), b"old")

    def test_refuse_absolute_and_traversal_paths(self):
        for name in ("../x.png", "maps/../x.png", "/tmp/x.png", "C:/x.png",
                     "C:" + chr(92) + "x.png", "NUL.png", "x.png:stream", "maps//x.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                texture_payload.relative_file(name)

    def test_painter_adapter_exports_into_its_generation(self):
        directory = self.generation.directory
        (directory / "maps" / "nested").rmdir()
        (directory / "maps").rmdir()
        stage = SimpleNamespace(directory=directory, path=lambda name: directory / name,
                                publish=lambda payload: payload)
        canvas = SimpleNamespace(name="Face", get_resolution=lambda: SimpleNamespace(width=16, height=16))
        planned = SimpleNamespace(key="BaseColor", pattern=re.compile("^BaseColor$"),
                                  file_format="png", bit_depth="8", is_color=True,
                                  color_space="sRGB", source_channels=["basecolor"])
        success = object()

        def export(config):
            target = Path(config["exportPath"])
            self.assertEqual(target, directory / "maps")
            path = target / "BaseColor.png"
            path.write_bytes(b"Painter map")
            return SimpleNamespace(status=success, message="", textures={"face": [path]})

        def build(directory, _preset, _sets, _suffix):
            return {"exportPath": str(directory)}, {
                "face": (canvas, SimpleNamespace(name=lambda: ""), [planned]),
            }

        # Run the actual adapter with just Painter's host APIs stubbed out.
        painter = SimpleNamespace(project=SimpleNamespace(is_open=lambda: True),
                                  export=SimpleNamespace(export_project_textures=export,
                                                         ExportStatus=SimpleNamespace(Success=success)))
        scope = dict(contextlib=contextlib, os=__import__("os"), LOG=Mock(),
                     DEFAULT_PRESET_NAME="Test", texture_payload=texture_payload,
                     record_module=record, build_configuration=build,
                     TexturePublishError=RuntimeError, substance_painter=painter)
        file = Path(__file__).resolve().parents[1] / "Host/Substance/texture_publish.py"
        tree = ast.parse(file.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if getattr(node, "name", "") in
                     {"publish", "_publish", "_attribute"}]
        exec(compile(tree, str(file), "exec"), scope)
        publisher = SimpleNamespace(staging=lambda: contextlib.nullcontext(stage))
        self.generation.record = scope["publish"](publisher, document_id="active-doc", texture_sets=[canvas])
        self.assertEqual(self.generation.record["document_id"], "active-doc")
        self.assertNotIn("directory", self.generation.record)
        texture_payload.receive_maps(self.generation, self.target)
        self.assertEqual((self.target / "BaseColor.png").read_bytes(), b"Painter map")

    def test_skip_legacy_records_that_only_point_at_external_files(self):
        self.publish([])
        del self.generation.record["transport"]
        self.generation.record["directory"] = str(self.root)
        with self.assertRaisesRegex(RuntimeError, "reload"):
            texture_payload.receive_maps(self.generation, self.target)


if __name__ == "__main__":
    unittest.main()
