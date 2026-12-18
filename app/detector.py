from __future__ import annotations

import math
import os
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options
from ultralytics import YOLO

from app.config import DetectorConfig
from app.face_analysis import FaceAnalyzer

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# 21 MediaPipe Hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# 17 COCO Pose connections (Koerper, Arme, Beine, Kopf)
POSE_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Kopf
    (5, 6), (5, 11), (6, 12), (11, 12),      # Torso / Schultern / Huefte
    (5, 7), (7, 9),                          # Linker Arm
    (6, 8), (8, 10),                         # Rechter Arm
    (11, 13), (13, 15),                      # Linkes Bein
    (12, 14), (14, 16),                      # Rechtes Bein
]


def _dist2d(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_grab_score(landmarks: List[Any]) -> float:
    """
    Berechnet einen Greif-Score (0.0 = offene Hand, 1.0 = geschlossene/greifende Hand)
    aus den 21 MediaPipe-Handpunkten.
    """
    pts = [(lm.x, lm.y) for lm in landmarks]
    wrist = pts[0]
    middle_mcp = pts[9]
    palm_size = max(_dist2d(wrist, middle_mcp), 1e-4)

    pinch_index = _dist2d(pts[4], pts[8]) / palm_size
    pinch_middle = _dist2d(pts[4], pts[12]) / palm_size
    min_pinch = min(pinch_index, pinch_middle)
    pinch_score = max(0.0, min(1.0, 1.0 - (min_pinch - 0.20) / 0.90))

    tip_ratios = [_dist2d(pts[idx], wrist) / palm_size for idx in (8, 12, 16, 20)]
    avg_tip_ratio = sum(tip_ratios) / len(tip_ratios)
    curl_score = max(0.0, min(1.0, 1.0 - (avg_tip_ratio - 0.85) / 1.05))

    return round(0.55 * pinch_score + 0.45 * curl_score, 3)


class TheftDetector:
    def __init__(self, config: DetectorConfig, alerts_dir: Path) -> None:
        self.config = config
        self.alerts_dir = alerts_dir
        self.models_dir = alerts_dir.parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest_jpeg: Optional[bytes] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_dirty = False

        # Live-Status
        self._person_count = 0
        self._persons_info: List[Dict[str, Any]] = []
        self._hands_detected = 0
        self._in_zone = False
        self._grab_score = 0.0
        self._dwell_elapsed = 0.0
        self._last_match_time = 0.0
        self._alarm_active = False
        self._alarm_until = 0.0
        self._last_alarm_trigger = 0.0
        self._fps = 0.0
        self._camera_status = "Startet..."
        self._recent_alerts: List[Dict[str, Any]] = []

        self._yolo_pose: Optional[YOLO] = None
        self._hand_landmarker: Optional[vision.HandLandmarker] = None
        self._face_analyzer = FaceAnalyzer(self.models_dir)
        self._frame_idx = 0
        self._cached_faces: List[Dict[str, Any]] = []

    def _ensure_models(self) -> None:
        if self._yolo_pose is None:
            pose_path = self.models_dir / "yolo11n-pose.pt"
            self._yolo_pose = YOLO(str(pose_path))

        if self._hand_landmarker is None:
            hand_path = self.models_dir / "hand_landmarker.task"
            if not hand_path.exists():
                urllib.request.urlretrieve(HAND_MODEL_URL, str(hand_path))
            options = vision.HandLandmarkerOptions(
                base_options=base_options.BaseOptions(model_asset_path=str(hand_path)),
                num_hands=4,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._hand_landmarker = vision.HandLandmarker.create_from_options(options)

        self._face_analyzer.ensure_loaded()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None
        self._face_analyzer.close()

    def update_config(
        self,
        camera_source: Optional[str] = None,
        zone: Optional[List[float]] = None,
        grab_threshold: Optional[float] = None,
        dwell_seconds: Optional[float] = None,
    ) -> None:
        with self._lock:
            if camera_source is not None and camera_source != self.config.camera_source:
                self.config.camera_source = camera_source
                self._source_dirty = True
            if zone is not None:
                x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in zone]
                self.config.zone = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if grab_threshold is not None:
                self.config.grab_threshold = float(grab_threshold)
            if dwell_seconds is not None:
                self.config.dwell_seconds = float(dwell_seconds)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "person_count": self._person_count,
                "persons": list(self._persons_info),
                "hands_detected": self._hands_detected,
                "in_zone": self._in_zone,
                "grab_score": self._grab_score,
                "dwell_elapsed": self._dwell_elapsed,
                "dwell_target": self.config.dwell_seconds,
                "alarm_active": self._alarm_active,
                "fps": self._fps,
                "camera_status": self._camera_status,
                "recent_alerts": list(self._recent_alerts),
                "config": {
                    "camera_source": self.config.camera_source,
                    "zone": list(self.config.zone),
                    "grab_threshold": self.config.grab_threshold,
                    "dwell_seconds": self.config.dwell_seconds,
                },
            }

    def trigger_manual_alarm(self, reason: str = "Test-Alarm") -> None:
        with self._lock:
            now = time.time()
            self._alarm_active = True
            self._alarm_until = now + 2.5
            jpeg = self._latest_jpeg
        self._save_alert(reason, jpeg)

    def _save_alert(self, reason: str, jpeg_bytes: Optional[bytes]) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"alarm_{file_ts}.jpg"
        image_url = None
        if jpeg_bytes:
            out_path = self.alerts_dir / filename
            out_path.write_bytes(jpeg_bytes)
            image_url = f"/api/alerts/{filename}"

        with self._lock:
            self._recent_alerts.insert(
                0,
                {
                    "timestamp": ts,
                    "reason": reason,
                    "image_url": image_url,
                },
            )
            self._recent_alerts = self._recent_alerts[:20]

    def _open_camera(self, source: str) -> Optional[cv2.VideoCapture]:
        if source.lower() == "demo":
            return None
        if source.isdigit():
            idx = int(source)
            if os.name == "nt":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    return cap
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                return cap
            return None
        cap = cv2.VideoCapture(source)
        return cap if cap.isOpened() else None

    def _generate_demo_frame(self, tick: float) -> np.ndarray:
        frame = np.full((480, 640, 3), (22, 30, 46), dtype=np.uint8)
        cv2.putText(
            frame,
            "DEMO-MODUS (Keine Webcam angeschlossen)",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (100, 200, 255),
            2,
        )
        cx = int(320 + 90 * math.sin(tick * 1.1))
        cv2.rectangle(frame, (cx - 55, 120), (cx + 55, 430), (50, 75, 110), -1)
        cv2.circle(frame, (cx, 95), 28, (60, 90, 130), -1)
        cv2.putText(
            frame,
            "Webcam unter Windows anschliessen fuer Live-Erkennung",
            (20, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (160, 180, 200),
            1,
        )
        return frame

    @staticmethod
    def _draw_pose_skeleton(frame: np.ndarray, kpts_xy: np.ndarray, kpts_conf: np.ndarray) -> None:
        # Linien (Arme, Torso, Beine, Kopf)
        for a, b in POSE_CONNECTIONS:
            if kpts_conf[a] >= 0.35 and kpts_conf[b] >= 0.35:
                pt1 = (int(kpts_xy[a][0]), int(kpts_xy[a][1]))
                pt2 = (int(kpts_xy[b][0]), int(kpts_xy[b][1]))
                if pt1 != (0, 0) and pt2 != (0, 0):
                    cv2.line(frame, pt1, pt2, (235, 210, 40), 2)
        # Gelenkpunkte
        for idx in range(len(kpts_xy)):
            if kpts_conf[idx] >= 0.35:
                pt = (int(kpts_xy[idx][0]), int(kpts_xy[idx][1]))
                if pt != (0, 0):
                    cv2.circle(frame, pt, 4, (140, 255, 100), -1)
                    cv2.circle(frame, pt, 4, (20, 80, 40), 1)

    def process_frame(self, frame: np.ndarray, dt: float) -> np.ndarray:
        self._ensure_models()
        self._frame_idx += 1
        h, w = frame.shape[:2]

        with self._lock:
            zone = list(self.config.zone)
            grab_threshold = self.config.grab_threshold
            dwell_target = self.config.dwell_seconds
            person_conf = self.config.person_confidence
            cooldown = self.config.alarm_cooldown_seconds

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. Gesichtserkennung + Emotion + Alter (alle 3 Frames fuer fluessige FPS)
        if self._frame_idx % 3 == 1:
            self._cached_faces = self._face_analyzer.analyze_faces(frame, rgb)
        faces = self._cached_faces

        # 2. Personenerkennung + Koerper-/Arm-Skelett (YOLO11n-pose)
        person_count = 0
        persons_info: List[Dict[str, Any]] = []
        results = self._yolo_pose.predict(
            frame, classes=[0], conf=person_conf, verbose=False
        )

        for res in results:
            if res.boxes is None:
                continue
            kpts_obj = res.keypoints
            for i, box in enumerate(res.boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                person_count += 1

                # Strichmodell (Arme & Koerper mit Gelenkpunkten) zeichnen
                if kpts_obj is not None and kpts_obj.xy is not None and i < len(kpts_obj.xy):
                    kpts_xy = kpts_obj.xy[i].cpu().numpy()
                    kpts_conf = (
                        kpts_obj.conf[i].cpu().numpy()
                        if kpts_obj.conf is not None
                        else np.ones(len(kpts_xy), dtype=np.float32)
                    )
                    self._draw_pose_skeleton(frame, kpts_xy, kpts_conf)

                # Passendes Gesicht innerhalb des Personen-Rahmens suchen
                matched_face = None
                for f in faces:
                    fx1, fy1, fx2, fy2 = f["box"]
                    fcx = (fx1 + fx2) // 2
                    fcy = (fy1 + fy2) // 2
                    if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                        matched_face = f
                        break

                # Gruener Rahmen um Person
                cv2.rectangle(frame, (x1, y1), (x2, y2), (94, 197, 34), 3)

                label = f"Person {person_count} ({conf:.0%})"
                if matched_face is not None:
                    label += (
                        f" | {matched_face['emotion']} ({matched_face['emotion_conf']:.0%})"
                        f" | ~{matched_face['age_est']} J."
                    )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (94, 197, 34),
                    2,
                )

                persons_info.append(
                    {
                        "id": person_count,
                        "confidence": round(conf, 2),
                        "emotion": matched_face["emotion"] if matched_face else None,
                        "emotion_conf": matched_face["emotion_conf"] if matched_face else None,
                        "age_est": matched_face["age_est"] if matched_face else None,
                        "age_range": matched_face["age_range"] if matched_face else None,
                    }
                )

        # Gesichter direkt mit kleinem Rahmen & Info anzeigen (auch falls Person nah an Kamera)
        for f in faces:
            fx1, fy1, fx2, fy2 = f["box"]
            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (245, 190, 60), 2)
            face_lbl = f"{f['emotion']} | ~{f['age_est']} J. ({f['age_range']})"
            cv2.putText(
                frame,
                face_lbl,
                (fx1, min(h - 8, fy2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (245, 190, 60),
                1,
            )

        # 3. Hand-Tracking (MediaPipe 21 Fingerpunkte)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hand_result = self._hand_landmarker.detect(mp_image)

        zx1, zy1, zx2, zy2 = zone
        any_in_zone = False
        best_grab = 0.0
        hands_detected = len(hand_result.hand_landmarks)

        for landmarks in hand_result.hand_landmarks:
            grab_score = compute_grab_score(landmarks)
            best_grab = max(best_grab, grab_score)

            key_indices = (0, 4, 8, 9, 12)
            hand_in_zone = any(
                zx1 <= landmarks[i].x <= zx2 and zy1 <= landmarks[i].y <= zy2
                for i in key_indices
            )
            if hand_in_zone:
                any_in_zone = True

            is_grabbing = grab_score >= grab_threshold
            hand_color = (0, 0, 255) if (hand_in_zone and is_grabbing) else (
                (0, 200, 255) if hand_in_zone else (255, 220, 0)
            )

            px_pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, px_pts[a], px_pts[b], hand_color, 2)
            for pt in px_pts:
                cv2.circle(frame, pt, 3, hand_color, -1)

            wx, wy = px_pts[0]
            cv2.putText(
                frame,
                f"Greifen: {grab_score:.2f}",
                (max(5, wx - 30), min(h - 10, wy + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                hand_color,
                2,
            )

        # 4. Parameter 3: Verweildauer & Alarm-Logik
        now = time.time()
        condition_met = any_in_zone and (best_grab >= grab_threshold)

        with self._lock:
            if condition_met:
                self._dwell_elapsed = min(dwell_target + 1.0, self._dwell_elapsed + dt)
                self._last_match_time = now
            elif now - self._last_match_time > 0.18:
                self._dwell_elapsed = max(0.0, self._dwell_elapsed - dt * 2.5)

            trigger_snapshot = False
            if self._dwell_elapsed >= dwell_target:
                self._alarm_active = True
                self._alarm_until = now + 2.5
                if now - self._last_alarm_trigger >= cooldown:
                    self._last_alarm_trigger = now
                    trigger_snapshot = True
            elif now > self._alarm_until:
                self._alarm_active = False

            alarm_now = self._alarm_active
            dwell_now = self._dwell_elapsed
            self._person_count = person_count
            self._persons_info = persons_info
            self._hands_detected = hands_detected
            self._in_zone = any_in_zone
            self._grab_score = best_grab

        # Schutzzone zeichnen
        rx1, ry1, rx2, ry2 = int(zx1 * w), int(zy1 * h), int(zx2 * w), int(zy2 * h)
        zone_color = (0, 0, 255) if alarm_now else ((0, 180, 255) if any_in_zone else (246, 130, 59))
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), zone_color, 2)
        cv2.putText(
            frame,
            "Schutzzone",
            (rx1 + 6, max(20, ry1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            zone_color,
            2,
        )

        if dwell_now > 0.0:
            ratio = min(1.0, dwell_now / max(0.1, dwell_target))
            bar_w = max(60, rx2 - rx1)
            cv2.rectangle(frame, (rx1, ry2 + 6), (rx1 + bar_w, ry2 + 16), (30, 30, 30), -1)
            cv2.rectangle(
                frame,
                (rx1, ry2 + 6),
                (rx1 + int(bar_w * ratio), ry2 + 16),
                (0, 0, 255) if ratio >= 1.0 else (0, 180, 255),
                -1,
            )

        if alarm_now:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

        if trigger_snapshot:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                self._save_alert("Greifbewegung in Schutzzone", buf.tobytes())

        return frame

    def _run_loop(self) -> None:
        self._ensure_models()
        self._cap = self._open_camera(self.config.camera_source)
        with self._lock:
            if self.config.camera_source.lower() == "demo":
                self._camera_status = "Demo-Modus"
            elif self._cap is not None:
                self._camera_status = f"Aktiv ({self.config.camera_source})"
            else:
                self._camera_status = "Demo-Modus"

        last_time = time.time()
        while self._running:
            with self._lock:
                dirty = self._source_dirty
                source = self.config.camera_source
                self._source_dirty = False

            if dirty:
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                self._cap = self._open_camera(source)
                with self._lock:
                    if source.lower() == "demo" or self._cap is None:
                        self._camera_status = "Demo-Modus"
                    else:
                        self._camera_status = f"Aktiv ({source})"

            now = time.time()
            dt = max(0.001, min(0.25, now - last_time))
            last_time = now

            frame = None
            if self._cap is not None:
                ok, cam_frame = self._cap.read()
                if ok and cam_frame is not None:
                    frame = cam_frame
                else:
                    self._cap.release()
                    self._cap = None
                    with self._lock:
                        self._camera_status = "Demo-Modus"

            if frame is None:
                frame = self._generate_demo_frame(now)

            annotated = self.process_frame(frame, dt)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
                    inst_fps = 1.0 / dt
                    self._fps = round(0.85 * self._fps + 0.15 * inst_fps, 1)

            if self._cap is None:
                time.sleep(0.04)
