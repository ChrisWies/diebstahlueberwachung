from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import DetectorConfig
from app.detector import TheftDetector

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
ALERTS_DIR = PROJECT_DIR / "alerts"
ALERTS_DIR.mkdir(parents=True, exist_ok=True)

detector = TheftDetector(config=DetectorConfig(), alerts_dir=ALERTS_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    detector.start()
    try:
        yield
    finally:
        detector.stop()


app = FastAPI(title="Diebstahlüberwachung", lifespan=lifespan)


class ConfigUpdate(BaseModel):
    camera_source: Optional[str] = None
    zone: Optional[List[float]] = Field(default=None, min_length=4, max_length=4)
    grab_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    dwell_seconds: Optional[float] = Field(default=None, ge=0.1, le=10.0)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


def _mjpeg_generator():
    while True:
        frame_bytes = detector.get_latest_jpeg()
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def get_status():
    return detector.get_status()


@app.post("/api/config")
def update_config(payload: ConfigUpdate):
    detector.update_config(
        camera_source=payload.camera_source,
        zone=payload.zone,
        grab_threshold=payload.grab_threshold,
        dwell_seconds=payload.dwell_seconds,
    )
    return {"ok": True, "config": detector.get_status()["config"]}


@app.post("/api/test_alarm")
def trigger_test_alarm():
    detector.trigger_manual_alarm("Test-Alarm (manuell ausgelöst)")
    return {"ok": True}


@app.get("/api/alerts/{filename}")
def get_alert_image(filename: str):
    safe_name = os.path.basename(filename)
    path = ALERTS_DIR / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Alarmbild nicht gefunden")
    return FileResponse(path, media_type="image/jpeg")
