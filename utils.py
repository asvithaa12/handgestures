"""
OpenPipe — Utility Helpers
===========================
Shared helpers for FPS tracking, time measurement, and drawing primitives.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Tuple

import cv2
import numpy as np


class FPSCounter:
    """Rolling-window FPS estimator."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=window_size)

    def tick(self) -> None:
        """Record the current timestamp."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Return the current estimated FPS."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


def draw_rounded_rect(
    img: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 12,
    thickness: int = -1,
    border_color: Tuple[int, int, int] | None = None,
    border_thickness: int = 1,
) -> None:
    """Draw a rectangle with rounded corners onto *img* (in-place).

    Parameters
    ----------
    img : np.ndarray
        The BGR frame to draw on.
    top_left, bottom_right : (int, int)
        Bounding box corners.
    color : BGR tuple
        Fill colour (used when *thickness* == -1).
    radius : int
        Corner radius in pixels.
    thickness : int
        -1 for filled, >0 for outline only.
    border_color : BGR tuple | None
        If provided, an additional outline is drawn after the fill.
    border_thickness : int
        Width of the optional border outline.
    """
    x1, y1 = top_left
    x2, y2 = bottom_right

    # Clamp radius so it never exceeds half the rect dimension
    radius = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

    # Build a mask for the rounded rect
    overlay = img.copy()

    # Four corner circles
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, color, thickness)

    # Connecting rectangles
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)

    # Alpha blend for a subtle translucency
    alpha = 0.82
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Optional border
    if border_color is not None:
        cv2.circle(overlay, (x1 + radius, y1 + radius), radius, border_color, border_thickness)
        cv2.circle(overlay, (x2 - radius, y1 + radius), radius, border_color, border_thickness)
        cv2.circle(overlay, (x1 + radius, y2 - radius), radius, border_color, border_thickness)
        cv2.circle(overlay, (x2 - radius, y2 - radius), radius, border_color, border_thickness)
        cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y1 + border_thickness), border_color, -1)
        cv2.rectangle(overlay, (x1 + radius, y2 - border_thickness), (x2 - radius, y2), border_color, -1)
        cv2.rectangle(overlay, (x1, y1 + radius), (x1 + border_thickness, y2 - radius), border_color, -1)
        cv2.rectangle(overlay, (x2 - border_thickness, y1 + radius), (x2, y2 - radius), border_color, -1)


def put_text_shadow(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 0.6,
    color: Tuple[int, int, int] = (240, 240, 240),
    thickness: int = 1,
    shadow_offset: int = 2,
    shadow_color: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Draw *text* with a subtle drop-shadow for readability."""
    cv2.putText(img, text, (org[0] + shadow_offset, org[1] + shadow_offset),
                font_face, font_scale, shadow_color, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, font_face, font_scale, color, thickness, cv2.LINE_AA)
