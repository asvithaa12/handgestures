"""
OpenPipe — Main Entry Point
=============================
Real-time hand-gesture webcam launcher.  Hold gestures
for 1 second to trigger actions.

Run:
    python main.py        (from the project root)
    python src/main.py    (from the parent directory, if using src/ layout)

Press **Q** to quit.
"""

from __future__ import annotations

import sys
from typing import Optional

import cv2
import numpy as np

from action_controller import ActionController
from config import (
    CameraConfig,
    MediaPipeConfig,
    TimingConfig,
    UIColors,
    WINDOW_TITLE,
)
from gesture_detector import GestureDetector, GestureMapping, GestureStabilizer
from hand_tracker import HandTracker
from utils import FPSCounter, draw_rounded_rect, put_text_shadow


# ─────────────────────────────────────────────────────────────────────
# HUD Overlay
# ─────────────────────────────────────────────────────────────────────

def _draw_hud(
    frame: np.ndarray,
    fps: float,
    raw_finger_count: Optional[int],
    stable_finger_count: Optional[int],
    confidence: float,
    gesture: Optional[GestureMapping],
    controller: ActionController,
    colors: UIColors,
) -> None:
    """Render the translucent status overlay on the top-left of *frame*."""
    h, w = frame.shape[:2]

    # ── Panel geometry ───────────────────────────────────────────────
    panel_x, panel_y = 20, 20
    panel_w, panel_h = 340, 340
    draw_rounded_rect(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        colors.panel,
        radius=16,
        border_color=colors.panel_border,
        border_thickness=1,
    )

    # ── Title ────────────────────────────────────────────────────────
    put_text_shadow(frame, "OpenPipe", (panel_x + 16, panel_y + 34),
                    font_scale=0.85, color=colors.accent_cyan, thickness=2)
    put_text_shadow(frame, "Gesture Launcher", (panel_x + 150, panel_y + 34),
                    font_scale=0.45, color=colors.text_dim, thickness=1)

    # Thin separator
    sep_y = panel_y + 50
    cv2.line(frame, (panel_x + 12, sep_y), (panel_x + panel_w - 12, sep_y),
             colors.panel_border, 1, cv2.LINE_AA)

    # ── Stats rows ───────────────────────────────────────────────────
    row_x = panel_x + 20
    row_y = sep_y + 30
    line_h = 32

    # FPS
    put_text_shadow(frame, "FPS", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    fps_color = colors.accent_green if fps >= 24 else colors.accent_orange
    put_text_shadow(frame, f"{fps:.0f}", (row_x + 200, row_y),
                    font_scale=0.55, color=fps_color, thickness=2)

    # Raw Fingers
    row_y += line_h
    put_text_shadow(frame, "Detected Fingers", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    put_text_shadow(frame, str(raw_finger_count) if raw_finger_count is not None else "-", (row_x + 200, row_y),
                    font_scale=0.55, color=colors.text_primary, thickness=2)

    # Stable Fingers
    row_y += line_h
    put_text_shadow(frame, "Stable Fingers", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    put_text_shadow(frame, str(stable_finger_count) if stable_finger_count is not None else "-", (row_x + 200, row_y),
                    font_scale=0.55, color=colors.accent_cyan, thickness=2)

    # Confidence
    row_y += line_h
    put_text_shadow(frame, "Confidence Status", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    conf_color = colors.accent_green if confidence > 0.6 else colors.accent_orange
    put_text_shadow(frame, f"{confidence * 100:.0f}%", (row_x + 200, row_y),
                    font_scale=0.55, color=conf_color, thickness=2)

    # Current Gesture
    row_y += line_h
    gesture_label = gesture.label if gesture else "—"
    put_text_shadow(frame, "Gesture", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    gesture_color = colors.accent_cyan if gesture else colors.text_dim
    put_text_shadow(frame, gesture_label, (row_x + 200, row_y),
                    font_scale=0.55, color=gesture_color, thickness=2)

    # Last Action
    row_y += line_h
    put_text_shadow(frame, "Last Action", (row_x, row_y),
                    font_scale=0.5, color=colors.text_secondary)
    action_color = colors.accent_green if controller.last_action != "None" else colors.text_dim
    put_text_shadow(frame, controller.last_action, (row_x + 200, row_y),
                    font_scale=0.45, color=action_color, thickness=1)

    # ── Progress / Cooldown bar ──────────────────────────────────────
    bar_y = row_y + 24
    bar_x = panel_x + 20
    bar_w = panel_w - 40
    bar_h = 10

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  colors.progress_bar_bg, -1, cv2.LINE_AA)

    if controller.in_cooldown:
        # Cooldown bar (red → fades)
        fill = int(bar_w * (1.0 - controller.cooldown_progress))
        if fill > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                          colors.cooldown_bar_fill, -1, cv2.LINE_AA)
        put_text_shadow(frame, f"Cooldown {controller.cooldown_remaining:.1f}s",
                        (bar_x, bar_y + bar_h + 18),
                        font_scale=0.4, color=colors.accent_orange)
    else:
        # Hold progress bar
        fill = int(bar_w * controller.hold_progress)
        if fill > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                          colors.progress_bar_fill, -1, cv2.LINE_AA)
        if controller.hold_progress > 0:
            put_text_shadow(frame, f"Hold {controller.hold_progress * 100:.0f}%",
                            (bar_x, bar_y + bar_h + 18),
                            font_scale=0.4, color=colors.accent_cyan)

    # ── Bottom-right help hint ───────────────────────────────────────
    hint = "Press Q to quit"
    put_text_shadow(frame, hint, (w - 200, h - 20),
                    font_scale=0.45, color=colors.text_dim)

    # ── Gesture guide (bottom-left) ──────────────────────────────────
    guide_y = h - 120
    guide_x = 30
    draw_rounded_rect(
        frame,
        (guide_x - 10, guide_y - 20),
        (guide_x + 260, guide_y + 94),
        colors.panel,
        radius=10,
        border_color=colors.panel_border,
    )
    put_text_shadow(frame, "0 fingers ->  Close Tab", (guide_x, guide_y),
                    font_scale=0.42, color=colors.text_secondary)
    put_text_shadow(frame, "1 finger  ->  YouTube", (guide_x, guide_y + 24),
                    font_scale=0.42, color=colors.text_secondary)
    put_text_shadow(frame, "2 fingers ->  Google", (guide_x, guide_y + 48),
                    font_scale=0.42, color=colors.text_secondary)
    put_text_shadow(frame, "3 fingers ->  Instagram", (guide_x, guide_y + 72),
                    font_scale=0.42, color=colors.text_secondary)


# ─────────────────────────────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Entry point — initialises components and runs the capture loop."""

    # ── Configs ──────────────────────────────────────────────────────
    cam_cfg = CameraConfig()
    mp_cfg = MediaPipeConfig()
    timing_cfg = TimingConfig()
    ui_colors = UIColors()

    # ── Components ───────────────────────────────────────────────────
    tracker = HandTracker(mp_cfg)
    detector = GestureDetector()
    stabilizer = GestureStabilizer(window_size=15)
    controller = ActionController(timing_cfg)
    fps_counter = FPSCounter()

    # ── Camera ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(cam_cfg.device_index)
    if not cap.isOpened():
        print("[OpenPipe] ERROR: Cannot open webcam. Check your camera and try again.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.frame_height)

    print("[OpenPipe] Camera opened. Show your hand to begin!")
    print("[OpenPipe] Press Q to quit.\n")

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[OpenPipe] WARNING: Failed to grab frame — retrying…")
                continue

            # Mirror the frame so gestures feel natural
            frame = cv2.flip(frame, 1)

            fps_counter.tick()

            # ── Detect ───────────────────────────────────────────────
            hand_found = tracker.process(frame)
            raw_finger_count: Optional[int] = None
            gesture: Optional[GestureMapping] = None

            if hand_found:
                landmarks = tracker.landmarks()
                if landmarks:
                    handedness = tracker.handedness()
                    raw_finger_count = detector.count_fingers(landmarks, handedness)

                # Draw custom landmarks
                tracker.draw_landmarks(frame, ui_colors)
                
            # Stabilize the detection across the last N frames
            stabilizer.update(raw_finger_count)
            stable_count = stabilizer.get_stable_gesture()
            
            if stable_count is not None:
                gesture = detector.classify(stable_count)

            # ── Act ──────────────────────────────────────────────────
            controller.update(gesture)

            # ── Render HUD ───────────────────────────────────────────
            _draw_hud(frame, fps_counter.fps, raw_finger_count, stable_count, stabilizer.confidence,
                      gesture, controller, ui_colors)

            cv2.imshow(WINDOW_TITLE, frame)

            # ── Quit on Q ────────────────────────────────────────────
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        print("\n[OpenPipe] Goodbye!")


if __name__ == "__main__":
    main()
