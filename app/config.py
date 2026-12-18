from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class DetectorConfig:
    # Kamera-Quelle: "0", "1" fuer Webcam, Pfad zu Videodatei oder "demo"
    camera_source: str = "0"

    # Parameter 1: Handposition - Schutzzone [x1, y1, x2, y2] normalisiert (0.0 bis 1.0)
    zone: List[float] = field(default_factory=lambda: [0.30, 0.25, 0.70, 0.75])

    # Parameter 2: Greifgeste - Schwellenwert (0.15 = sehr empfindlich, 0.85 = sehr streng)
    grab_threshold: float = 0.45

    # Parameter 3: Verweildauer in Sekunden bevor Alarm ausloest
    dwell_seconds: float = 0.8

    # Erkennungs-Parameter
    person_confidence: float = 0.40
    alarm_cooldown_seconds: float = 4.0
    sound_enabled: bool = True
