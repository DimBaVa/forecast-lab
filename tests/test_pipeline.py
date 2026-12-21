import tempfile
import unittest
from pathlib import Path

from forecast_lab.pipeline import STEPS, execute


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)

    def test_validate_required(self):
        for step in STEPS[:2]:
            execute(step, "ridge", "test", self.store)
        with self.assertRaises(FileNotFoundError):
            execute("publish", "ridge", "test", self.store)
        execute("validate", "ridge", "test", self.store)
        with (self.store / "runs/test/evaluation.json").open("a") as f:
            f.write(" ")
        with self.assertRaises(ValueError):
            execute("publish", "ridge", "test", self.store)
        self.assertFalse((self.store / "releases").exists())

    def test_repeat_and_rejection(self):
        for step in STEPS:
            path = execute(step, "ridge", "first", self.store)
        stamp = path.stat().st_mtime_ns
        for step in STEPS[:2]:
            execute(step, "last", "bad", self.store)
        for step in STEPS[2:]:
            with self.assertRaises(ValueError):
                execute(step, "last", "bad", self.store)
        for step in STEPS:
            execute(step, "ridge", "repeat", self.store)
        self.assertEqual(list((self.store / "releases").iterdir()), [path])
        self.assertEqual(stamp, path.stat().st_mtime_ns)
