import json
import unittest
from pathlib import Path

from scripts.monitor import replay


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(
            (
                Path(__file__).resolve().parents[1] / "artifacts/inflation-v2.json"
            ).read_text()
        )

    def test_alert_and_recovery(self):
        rows = replay(self.data, "ridge")["quarters"]
        self.assertEqual(
            [r["through"] for r in rows if r["alert"]], ["2024-06", "2024-09"]
        )
        self.assertEqual(rows[7]["consecutive_losses"], 0)

    def test_missing_month_is_not_a_zero(self):
        self.data["actual"].pop()
        with self.assertRaises(ValueError):
            replay(self.data, "ridge")
