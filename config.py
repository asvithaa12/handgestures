"""
OpenPipe — Configuration Module
================================
Central configuration for gesture mappings, timing thresholds,
UI styling, and MediaPipe parameters.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Tuple

# ── Model path (relative to this file) ───────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH: str = os.path.join(_HERE, "models", "hand_landmarker.task")


@dataclass(frozen=True)
class GestureMapping:
    """Maps a finger count to a label and URL."""
    label: str
    url: str


@dataclass(frozen=True)
class MediaPipeConfig:
    """Parameters forwarded to the MediaPipe Tasks HandLandmarker."""
    num_hands: int = 1
    min_detection_confidence: float = 0.8
    min_presence_confidence: float = 0.8
    min_tracking_confidence: float = 0.8


@dataclass(frozen=True)
class TimingConfig:
    """Timing thresholds (in seconds)."""
    hold_duration: float = 1.0       # Gesture must be held this long to trigger
    cooldown_duration: float = 3.0   # Cooldown after an action is triggered


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture settings."""
    device_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720


@dataclass(frozen=True)
class UIColors:
    """BGR colour palette for the overlay HUD."""
    background: Tuple[int, int, int] = (30, 30, 30)
    panel: Tuple[int, int, int] = (40, 40, 40)
    panel_border: Tuple[int, int, int] = (80, 80, 80)
    accent_cyan: Tuple[int, int, int] = (224, 200, 50)       # Cyan-ish in BGR
    accent_green: Tuple[int, int, int] = (100, 220, 80)
    accent_orange: Tuple[int, int, int] = (50, 160, 255)
    accent_purple: Tuple[int, int, int] = (200, 100, 180)
    text_primary: Tuple[int, int, int] = (240, 240, 240)
    text_secondary: Tuple[int, int, int] = (160, 160, 160)
    text_dim: Tuple[int, int, int] = (100, 100, 100)
    progress_bar_bg: Tuple[int, int, int] = (60, 60, 60)
    progress_bar_fill: Tuple[int, int, int] = (224, 200, 50)
    cooldown_bar_fill: Tuple[int, int, int] = (50, 100, 255)
    landmark_dot: Tuple[int, int, int] = (224, 200, 50)
    landmark_line: Tuple[int, int, int] = (100, 100, 100)


# ── Default gesture table ────────────────────────────────────────────
DEFAULT_GESTURES: Dict[int, GestureMapping] = {
    0: GestureMapping(label="Close Tab", url="action:close_tab"),
    1: GestureMapping(label="YouTube",   url="https://www.youtube.com"),
    2: GestureMapping(label="Google",    url="https://www.google.com"),
    3: GestureMapping(label="Instagram", url="https://www.instagram.com"),
}

# ── Finger landmark tip IDs (MediaPipe convention) ───────────────────
# Thumb, Index, Middle, Ring, Pinky
FINGER_TIP_IDS: Tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_PIP_IDS: Tuple[int, ...] = (3, 6, 10, 14, 18)  # proximal joints

WINDOW_TITLE: str = "OpenPipe  |  Gesture Launcher"
