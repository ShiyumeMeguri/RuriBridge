"""Validate native Painter mesh actions without opening or altering a real project."""

import ast
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RuriBridge.Kernel import record, texture_payload


class MeshIngestTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        path = directory / record.SURFACE_FILE_NAME
        path.write_bytes(b"mesh")
        self.frame = record.frame(100)
        self.generation = SimpleNamespace(directory=directory, record=record.mesh(
            "Blender", path.name, [{"texture_sets": {"Kept": 1}}], [], self.frame))
        self.finished = Mock()
        self.project = Mock()
        self.project.is_open.return_value = True
        self.project.execute_when_not_busy.side_effect = lambda callback: callback()
        self.project.ReloadMeshStatus.SUCCESS = "success"
        self.project.reload_mesh.side_effect = lambda path, settings, finish: finish("success")

        self.facts = {"frame": self.frame}
        self.sets = [SimpleNamespace(name="Kept")]
        self.scope = dict(record_module=record, texture_payload=texture_payload,
                          project_facts=SimpleNamespace(read=self.facts.get, write=self.facts.__setitem__),
                          substance_painter=SimpleNamespace(project=self.project, textureset=SimpleNamespace(
                              all_texture_sets=lambda: self.sets)),
                          LOG=Mock())
        file = Path(__file__).resolve().parents[1] / "Host/Substance/mesh_ingest.py"
        tree = ast.parse(file.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
                     and not (isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == "LOG" for target in node.targets))]
        exec(compile(tree, str(file), "exec"), self.scope)
        self.scope["layer_count"] = lambda texture_set: 2

    def test_reload_calls_native_preserve_strokes(self):
        self.assertEqual(self.scope["apply"](self.generation, 2048, self.finished), "swap")
        self.project.MeshReloadingSettings.assert_called_once_with(import_cameras=False, preserve_strokes=True)
        self.finished.assert_called_once_with("success", created=[])

    def test_no_retarget_or_deletion_of_painted_texture_set(self):
        self.sets.append(SimpleNamespace(name="Missing"))
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.scope["apply"](self.generation, 2048, self.finished)
        self.project.reload_mesh.assert_not_called()

    def test_old_projects_using_custom_layout_are_not_reloaded(self):
        self.facts["layouts"] = {"Kept": {"layout": "changed", "extra": {"1": {}}}}
        with self.assertRaisesRegex(RuntimeError, "custom paint layouts"):
            self.scope["apply"](self.generation, 2048, self.finished)
        self.project.reload_mesh.assert_not_called()

    def test_create_writes_project_frame_when_ready(self):
        self.project.is_open.return_value = False
        self.facts.clear()
        self.assertEqual(self.scope["apply"](self.generation, 2048, self.finished), "create")
        self.project.create.assert_called_once()
        self.project.is_open.return_value = True
        self.assertTrue(self.scope["settle_new_project"]())
        self.assertEqual(self.facts["frame"], self.frame)


if __name__ == "__main__":
    unittest.main()
