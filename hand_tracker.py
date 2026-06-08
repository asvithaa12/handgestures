"""
OpenPipe — Hand Tracker
========================
Wraps the MediaPipe Tasks *HandLandmarker* (v0.10.35+) for
real-time hand-landmark detection.

The legacy ``mp.solutions.hands`` API was removed in recent
MediaPipe releases.  This module uses the new Tasks API which
requires a ``.task`` model file (downloaded automatically on
first run — see ``config.MODEL_PATH``).
"""

from __future__ import annotations

import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import MediaPipeConfig, UIColors, MODEL_PATH

# ── New Tasks API imports ────────────────────────────────────────────
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
    HandLandmarksConnections,
    RunningMode,
)


class HandTracker:
    """Detects hand landmarks in BGR frames using the MediaPipe Tasks API.

    Parameters
    ----------
    config : MediaPipeConfig
        Detection / tracking thresholds forwarded to HandLandmarker.
    """

    def __init__(self, config: MediaPipeConfig | None = None) -> None:
        cfg = config or MediaPipeConfig()

        model_path = MODEL_PATH
        if not os.path.isfile(model_path):
            print(
                f"[OpenPipe] ERROR: Hand-landmarker model not found at '{model_path}'.\n"
                "  Download it with:\n"
                "    Invoke-WebRequest -Uri "
                "\"https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/"
                "hand_landmarker.task\" -OutFile \"models\\hand_landmarker.task\""
            )
            sys.exit(1)

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker: HandLandmarker = HandLandmarker.create_from_options(options)
        self._result: Optional[HandLandmarkerResult] = None
        self._frame_shape: Tuple[int, int] = (0, 0)  # (h, w)
        self._frame_ts: int = 0  # monotonic timestamp in ms

    # ── Public API ───────────────────────────────────────────────────

    def process(self, bgr_frame: np.ndarray) -> bool:
        """Run detection on *bgr_frame*. Returns True if ≥ 1 hand found."""
        self._frame_shape = bgr_frame.shape[:2]

        # Convert BGR → RGB and wrap in mp.Image
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamps must be strictly increasing (milliseconds)
        self._frame_ts = int(time.monotonic_ns() // 1_000_000)

        self._result = self._landmarker.detect_for_video(mp_image, self._frame_ts)
        return self.found

    @property
    def found(self) -> bool:
        """True when at least one hand is detected in the last frame."""
        return (
            self._result is not None
            and len(self._result.hand_landmarks) > 0
        )

    def landmarks(self, hand_index: int = 0) -> Optional[List[Tuple[float, float]]]:
        """Return normalised (x, y) landmarks for *hand_index*, or None."""
        if not self.found:
            return None
        try:
            hand = self._result.hand_landmarks[hand_index]
        except IndexError:
            return None
        return [(lm.x, lm.y) for lm in hand]

    def pixel_landmarks(self, hand_index: int = 0) -> Optional[List[Tuple[int, int]]]:
        """Return pixel-space (x, y) landmarks for *hand_index*, or None."""
        norms = self.landmarks(hand_index)
        if norms is None:
            return None
        h, w = self._frame_shape
        return [(int(x * w), int(y * h)) for x, y in norms]

    def handedness(self, hand_index: int = 0) -> str:
        """Return ``"Left"`` or ``"Right"`` for *hand_index*."""
        if not self.found:
            return "Right"
        try:
            cats = self._result.handedness[hand_index]
            if cats:
                return cats[0].category_name
        except (IndexError, AttributeError):
            pass
        return "Right"

    # ── Drawing ──────────────────────────────────────────────────────

    def draw_landmarks(
        self,
        frame: np.ndarray,
        colors: UIColors | None = None,
        hand_index: int = 0,
    ) -> None:
        """Draw custom styled landmarks & connections on *frame* (in-place)."""
        pts = self.pixel_landmarks(hand_index)
        if pts is None:
            return
        c = colors or UIColors()

        # Use the connections defined in the Tasks API
        connections = HandLandmarksConnections.HAND_CONNECTIONS
        for conn in connections:
            cv2.line(frame, pts[conn.start], pts[conn.end],
                     c.landmark_line, 2, cv2.LINE_AA)

        # Dots – fingertips slightly larger
        tip_ids = {4, 8, 12, 16, 20}
        for idx, pt in enumerate(pts):
            radius = 6 if idx in tip_ids else 3
            color = c.accent_cyan if idx in tip_ids else c.landmark_dot
            cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, radius, (0, 0, 0), 1, cv2.LINE_AA)

    # ── Cleanup ──────────────────────────────────────────────────────

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()
