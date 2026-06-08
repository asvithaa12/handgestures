"""
OpenPipe — Gesture Detector
=============================
Analyses hand landmarks to count raised fingers and classify
the current gesture.  Handles thumb-vs-finger logic for both
left and right hands.
"""

from __future__ import annotations

import math
from collections import deque, Counter
from typing import List, Optional, Tuple

from config import (
    DEFAULT_GESTURES,
    FINGER_PIP_IDS,
    FINGER_TIP_IDS,
    GestureMapping,
)


class GestureStabilizer:
    """Stabilizes gesture detection using a rolling window and majority voting.
    
    This reduces false positives caused by hand movement and camera noise by 
    requiring the gesture to be consistent over recent frames.
    """
    
    def __init__(self, window_size: int = 15):
        self.window = deque(maxlen=window_size)
        self.stable_count: Optional[int] = None
        self.confidence: float = 0.0

    def update(self, finger_count: Optional[int]) -> None:
        """Add a new frame's prediction to the window."""
        self.window.append(finger_count)
        if not self.window:
            return
            
        # Count occurrences in the window
        counter = Counter(self.window)
        most_common_item, most_common_count = counter.most_common(1)[0]
        
        self.stable_count = most_common_item
        self.confidence = most_common_count / len(self.window)
        
    def get_stable_gesture(self, threshold: float = 0.6) -> Optional[int]:
        """Returns the gesture if its confidence is above the threshold."""
        if self.stable_count is not None and self.confidence >= threshold:
            return self.stable_count
        return None


class GestureDetector:
    """Counts raised fingers and maps the count to a gesture label.

    Parameters
    ----------
    gestures : dict[int, GestureMapping] | None
        Custom mapping of finger-count → (label, url).  Falls back to
        :data:`config.DEFAULT_GESTURES` when *None*.
    """

    def __init__(
        self,
        gestures: dict[int, GestureMapping] | None = None,
    ) -> None:
        self._gestures = gestures or DEFAULT_GESTURES

    # ── Public API ───────────────────────────────────────────────────

    def count_fingers(
        self,
        landmarks: List[Tuple[float, float]],
        handedness: str = "Right",
    ) -> int:
        """Return the number of raised fingers (0-5).

        Parameters
        ----------
        landmarks : list[(x, y)]
            21 normalised landmarks from MediaPipe Hands.
        handedness : str
            ``"Left"`` or ``"Right"`` — affects thumb logic because the
            webcam image is typically mirrored.
        """
        if len(landmarks) < 21:
            return 0

        fingers_up = 0
        wrist = landmarks[0]

        # ── Thumb ────────────────────────────────────────────────────
        # To make it robust to rotation, compare the distance from the thumb tip 
        # to the pinky MCP vs the thumb IP to the pinky MCP. If the thumb is open, 
        # the tip is typically further from the pinky base than the IP joint.
        thumb_tip = landmarks[FINGER_TIP_IDS[0]]
        thumb_ip = landmarks[FINGER_PIP_IDS[0]]
        pinky_mcp = landmarks[17]
        
        if math.dist(thumb_tip, pinky_mcp) > math.dist(thumb_ip, pinky_mcp):
            fingers_up += 1

        # ── Index → Pinky ──────────────────────────────────────────
        # A finger is raised if its tip is further from the wrist than its PIP joint.
        # This uses landmark distance relationships, which is much more robust 
        # than comparing Y-coordinates, enabling detection at any hand angle.
        for i in range(1, 5):
            tip = landmarks[FINGER_TIP_IDS[i]]
            pip = landmarks[FINGER_PIP_IDS[i]]
            
            if math.dist(tip, wrist) > math.dist(pip, wrist):
                fingers_up += 1

        return fingers_up

    def classify(self, finger_count: int) -> Optional[GestureMapping]:
        """Return the :class:`GestureMapping` for *finger_count*, or *None*."""
        return self._gestures.get(finger_count)
