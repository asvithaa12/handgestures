# OpenPipe 🖐️➜🌐

**Real-time hand-gesture webcam launcher.** Hold up fingers and OpenPipe opens the matching website — no clicks needed.

| Fingers | Action           |
|---------|------------------|
| 1       | Open **YouTube**   |
| 2       | Open **Google**    |
| 3       | Open **Instagram** |

---

## ✨ Features

- **MediaPipe Hands** — accurate 21-landmark hand tracking at 30+ FPS.
- **Hold-to-trigger** — gesture must be held for 1 second to avoid accidental launches.
- **3-second cooldown** — prevents tab spam while the same gesture is held.
- **Dark-themed HUD** — translucent overlay shows FPS, finger count, gesture, last action, and a progress / cooldown bar.
- **Mirror mode** — the webcam feed is flipped so gestures feel natural.

---

## 📁 Project Structure

```
openpipeinantigravity/
├── main.py               # Entry point — capture loop & HUD
├── hand_tracker.py       # MediaPipe Hands wrapper
├── gesture_detector.py   # Finger counting & gesture classification
├── action_controller.py  # Hold timing, cooldown, browser launch
├── utils.py              # FPS counter, drawing helpers
├── config.py             # All tuneable parameters
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Clone & enter the project

```bash
git clone <repo-url>
cd openpipeinantigravity
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
python main.py
```

> Press **Q** to quit the webcam window.

---

## ⚙️ Configuration

All tuneable knobs live in [`config.py`](config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hold_duration` | 1.0 s | How long a gesture must be held to trigger |
| `cooldown_duration` | 3.0 s | Cooldown after triggering an action |
| `min_detection_confidence` | 0.7 | MediaPipe detection threshold |
| `min_tracking_confidence` | 0.6 | MediaPipe tracking threshold |
| `frame_width` / `frame_height` | 1280 × 720 | Requested webcam resolution |

To add more gestures, edit `DEFAULT_GESTURES` in `config.py`:

```python
DEFAULT_GESTURES = {
    1: GestureMapping(label="YouTube",   url="https://www.youtube.com"),
    2: GestureMapping(label="Google",    url="https://www.google.com"),
    3: GestureMapping(label="Instagram", url="https://www.instagram.com"),
    4: GestureMapping(label="GitHub",    url="https://github.com"),
    5: GestureMapping(label="ChatGPT",   url="https://chat.openai.com"),
}
```

---

## 🛠 Tech Stack

- **Python 3.10+**
- **OpenCV** — webcam capture & rendering
- **MediaPipe** — hand landmark detection
- **NumPy** — array operations
- **webbrowser** (stdlib) — opening URLs

---

## 📜 License

MIT — use it, hack it, demo it.
