"""
OpenPipe — Action Controller
==============================
Manages gesture hold timing, cooldown enforcement, and browser
launching.  Ensures a gesture must be held for a configurable
duration before firing, and prevents repeated triggers during
cooldown.
"""

from __future__ import annotations

import time
import webbrowser
from typing import Optional

from config import GestureMapping, TimingConfig


class ActionController:
    """State machine that gates gesture → browser-open actions.

    States
    ------
    IDLE
        Waiting for a new gesture to begin.
    HOLDING
        A gesture is being held; waiting to hit *hold_duration*.
    COOLDOWN
        An action was just triggered; ignoring gestures for *cooldown_duration*.

    Parameters
    ----------
    timing : TimingConfig | None
        Hold and cooldown thresholds.
    """

    def __init__(self, timing: TimingConfig | None = None) -> None:
        cfg = timing or TimingConfig()
        self._hold_duration: float = cfg.hold_duration
        self._cooldown_duration: float = cfg.cooldown_duration

        # Internal state
        self._current_gesture: Optional[GestureMapping] = None
        self._hold_start: float = 0.0
        self._cooldown_start: float = 0.0
        self._in_cooldown: bool = False

        # Public read-only state for the overlay
        self.last_action: str = "None"
        self.last_action_time: float = 0.0

    # ── Public API ───────────────────────────────────────────────────

    def update(self, gesture: Optional[GestureMapping]) -> None:
        """Call once per frame with the currently detected gesture (or *None*).

        When the hold threshold is met the corresponding URL is opened
        and a cooldown period begins.
        """
        now = time.perf_counter()

        # ── Cooldown gate ────────────────────────────────────────────
        if self._in_cooldown:
            if now - self._cooldown_start >= self._cooldown_duration:
                self._in_cooldown = False
            else:
                # Still cooling down — reset hold tracking
                self._current_gesture = None
                return

        # ── No gesture → reset hold ─────────────────────────────────
        if gesture is None:
            self._current_gesture = None
            return

        # ── New gesture or changed gesture → restart hold timer ──────
        if gesture != self._current_gesture:
            self._current_gesture = gesture
            self._hold_start = now
            return

        # ── Same gesture held — check if threshold met ───────────────
        if now - self._hold_start >= self._hold_duration:
            self._trigger(gesture)

    # ── Properties for the overlay HUD ───────────────────────────────

    @property
    def hold_progress(self) -> float:
        """0.0 → 1.0 progress toward the hold threshold."""
        if self._current_gesture is None or self._in_cooldown:
            return 0.0
        elapsed = time.perf_counter() - self._hold_start
        return min(elapsed / self._hold_duration, 1.0)

    @property
    def cooldown_remaining(self) -> float:
        """Seconds remaining in the cooldown, or 0.0."""
        if not self._in_cooldown:
            return 0.0
        remaining = self._cooldown_duration - (time.perf_counter() - self._cooldown_start)
        return max(remaining, 0.0)

    @property
    def cooldown_progress(self) -> float:
        """0.0 → 1.0 progress through the cooldown period (1.0 = done)."""
        if not self._in_cooldown:
            return 1.0
        elapsed = time.perf_counter() - self._cooldown_start
        return min(elapsed / self._cooldown_duration, 1.0)

    @property
    def in_cooldown(self) -> bool:
        return self._in_cooldown

    # ── Internal ─────────────────────────────────────────────────────

    def _trigger(self, gesture: GestureMapping) -> None:
        """Execute the gesture action and enter cooldown."""
        try:
            if gesture.url == "action:close_tab":
                import pyautogui
                pyautogui.hotkey('ctrl', 'w')
                self.last_action = gesture.label
            else:
                webbrowser.open(gesture.url)
                self.last_action = f"Opened {gesture.label}"
        except Exception as exc:  # pragma: no cover
            self.last_action = f"Error: {exc}"
        self.last_action_time = time.perf_counter()
        self._in_cooldown = True
        self._cooldown_start = time.perf_counter()
        self._current_gesture = None  # prevent re-trigger
