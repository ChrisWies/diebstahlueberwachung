from __future__ import annotations

import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile

import numpy as np
from fastapi.testclient import TestClient

from app.config import DetectorConfig
from app.detector import TheftDetector, compute_grab_score
from app.main import app


def _make_hand_landmarks(open_hand: bool = True):
    # Minimal 21 landmarks: 0=wrist, 9=middle_mcp, 4=thumb_tip, 8,12,16,20=fingertips
    pts = [(0.5, 0.7) for _ in range(21)]
    pts[0] = (0.5, 0.8)   # wrist
    pts[9] = (0.5, 0.6)   # middle_mcp -> palm_size = 0.2
    if open_hand:
        pts[4] = (0.30, 0.55)
        pts[8] = (0.42, 0.35)
        pts[12] = (0.50, 0.32)
        pts[16] = (0.58, 0.35)
        pts[20] = (0.65, 0.42)
    else:
        # Geschlossene / greifende Hand
        pts[4] = (0.50, 0.61)
        pts[8] = (0.51, 0.62)
        pts[12] = (0.52, 0.63)
        pts[16] = (0.53, 0.64)
        pts[20] = (0.54, 0.65)
    return [SimpleNamespace(x=x, y=y) for x, y in pts]


class TestDiebstahlueberwachung(unittest.TestCase):
    def test_grab_score_open_vs_closed(self):
        open_score = compute_grab_score(_make_hand_landmarks(open_hand=True))
        closed_score = compute_grab_score(_make_hand_landmarks(open_hand=False))
        self.assertLess(open_score, 0.35)
        self.assertGreater(closed_score, 0.75)

    def test_detector_process_frame_and_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            det = TheftDetector(config=DetectorConfig(camera_source="demo"), alerts_dir=Path(tmp))
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            out = det.process_frame(frame, dt=0.05)
            self.assertEqual(out.shape, (480, 640, 3))
            det.stop()

        with TestClient(app) as client:
            r_index = client.get("/")
            self.assertEqual(r_index.status_code, 200)
            self.assertIn("Diebstahlüberwachung", r_index.text)

            r_cfg = client.post(
                "/api/config",
                json={"grab_threshold": 0.55, "dwell_seconds": 1.2, "camera_source": "demo"},
            )
            self.assertEqual(r_cfg.status_code, 200)
            self.assertAlmostEqual(r_cfg.json()["config"]["grab_threshold"], 0.55)
            self.assertAlmostEqual(r_cfg.json()["config"]["dwell_seconds"], 1.2)

            r_status = client.get("/api/status")
            self.assertEqual(r_status.status_code, 200)
            self.assertIn("person_count", r_status.json())


if __name__ == "__main__":
    unittest.main()
