from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
EMOTION_MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)
AGE_MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "body_analysis/age_gender/models/age_googlenet.onnx"
)

EMOTION_LABELS_DE = [
    "Neutral",
    "Freude",
    "Ueberrascht",
    "Traurig",
    "Wuetend",
    "Ekel",
    "Angst",
    "Verachtung",
]

AGE_RANGES = [
    "0-2",
    "4-6",
    "8-12",
    "15-20",
    "25-32",
    "38-43",
    "48-53",
    "60+",
]
AGE_MIDPOINTS = [1.0, 5.0, 10.0, 17.5, 28.5, 40.5, 50.5, 70.0]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class FaceAnalyzer:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._face_detector: Optional[vision.FaceDetector] = None
        self._emotion_sess: Optional[ort.InferenceSession] = None
        self._age_sess: Optional[ort.InferenceSession] = None

    def ensure_loaded(self) -> None:
        face_path = self.models_dir / "blaze_face_short_range.tflite"
        emotion_path = self.models_dir / "emotion-ferplus-8.onnx"
        age_path = self.models_dir / "age_googlenet.onnx"

        if not face_path.exists():
            urllib.request.urlretrieve(FACE_MODEL_URL, str(face_path))
        if not emotion_path.exists():
            urllib.request.urlretrieve(EMOTION_MODEL_URL, str(emotion_path))
        if not age_path.exists():
            urllib.request.urlretrieve(AGE_MODEL_URL, str(age_path))

        if self._face_detector is None:
            opts = vision.FaceDetectorOptions(
                base_options=base_options.BaseOptions(model_asset_path=str(face_path)),
                min_detection_confidence=0.45,
            )
            self._face_detector = vision.FaceDetector.create_from_options(opts)

        if self._emotion_sess is None:
            self._emotion_sess = ort.InferenceSession(
                str(emotion_path), providers=["CPUExecutionProvider"]
            )

        if self._age_sess is None:
            self._age_sess = ort.InferenceSession(
                str(age_path), providers=["CPUExecutionProvider"]
            )

    def close(self) -> None:
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None

    def _predict_emotion(self, face_bgr: np.ndarray) -> Tuple[str, float]:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        inp = resized.astype(np.float32).reshape(1, 1, 64, 64)
        input_name = self._emotion_sess.get_inputs()[0].name
        logits = self._emotion_sess.run(None, {input_name: inp})[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return EMOTION_LABELS_DE[idx], float(probs[idx])

    def _predict_age(self, face_bgr: np.ndarray) -> Tuple[str, int]:
        resized = cv2.resize(face_bgr, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Mean subtraction BGR (104, 117, 123)
        resized[:, :, 0] -= 104.0
        resized[:, :, 1] -= 117.0
        resized[:, :, 2] -= 123.0
        chw = np.transpose(resized, (2, 0, 1))[np.newaxis, ...]
        input_name = self._age_sess.get_inputs()[0].name
        logits = self._age_sess.run(None, {input_name: chw})[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        est_age = int(round(float(np.sum(probs * np.array(AGE_MIDPOINTS)))))
        return AGE_RANGES[idx], est_age

    def analyze_faces(self, frame_bgr: np.ndarray, frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
        self.ensure_loaded()
        h, w = frame_bgr.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        det_res = self._face_detector.detect(mp_image)

        faces: List[Dict[str, Any]] = []
        for detection in det_res.detections:
            bb = detection.bounding_box
            pad_x = int(bb.width * 0.15)
            pad_y = int(bb.height * 0.18)
            x1 = max(0, bb.origin_x - pad_x)
            y1 = max(0, bb.origin_y - pad_y)
            x2 = min(w, bb.origin_x + bb.width + pad_x)
            y2 = min(h, bb.origin_y + bb.height + pad_y)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            crop = frame_bgr[y1:y2, x1:x2]
            emotion, emotion_conf = self._predict_emotion(crop)
            age_range, age_est = self._predict_age(crop)

            faces.append(
                {
                    "box": [x1, y1, x2, y2],
                    "emotion": emotion,
                    "emotion_conf": round(emotion_conf, 2),
                    "age_range": age_range,
                    "age_est": age_est,
                }
            )
        return faces
