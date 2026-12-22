# AI Virtual Mouse

Control your computer's mouse with hand gestures in front of a webcam. Built with **OpenCV**, **MediaPipe Hands** (21 landmarks per hand) and **PyAutoGUI**.

## How it works
```
webcam frame → MediaPipe hand landmarks (21 points) → gesture classifier → PyAutoGUI mouse actions
```
1. **Detection:** MediaPipe returns 21 landmarks for the hand in every frame (converted to pixel coordinates).
2. **Cursor control:** the index fingertip (landmark 8) is mapped from a smaller *active area* in the camera frame to the full screen (`np.interp`), then smoothed with an exponential moving average (`--smooth`) to remove jitter. Using an inset active area means you can reach the screen edges without leaving the camera view.
3. **Gesture classification** (`gestures.py`, pure Python):
   - A finger is "up" if its tip is farther from the wrist than its PIP joint (works for tilted or rotated hands).
   - A pinch is a thumb-tip to finger-tip distance below 30% of the hand size (wrist → middle knuckle), so thresholds scale with distance from the camera.
4. **Debouncing:** a gesture must be seen for 3 consecutive frames before it counts, and one-shot actions fire only when a gesture *starts*, with a 0.35 s cooldown, to avoid accidental repeated clicks.

## Gestures
| Gesture | Action |
|---|---|
| Index finger up (others folded) | Move cursor |
| Thumb + index pinch | Left click |
| Thumb + middle pinch | Right click |
| Index + middle up (V sign), move hand up / down | Scroll |
| Index + middle + ring up | Double click |
| Fist / open palm | Rest (no action; the cursor also freezes while pinching so clicks stay accurate) |

## Install & run
Python 3.9+ and a webcam.
```bash
pip install -r requirements.txt
python virtual_mouse.py
```
Options: `--camera 1`, `--smooth 8`, `--margin 120`, `--scroll-gain 1.0`, `--dry-run` (show gestures without moving the real mouse; good for testing).
Keys in the preview window: `q` quit, `p` pause / resume. PyAutoGUI's fail-safe is on: slam the real mouse into a screen corner to abort.

The newer MediaPipe releases use the **Hand Landmarker** (Tasks API), which needs a ~8 MB model file. The app downloads `hand_landmarker.task` automatically the first time it runs (internet required once). Older MediaPipe versions with `mp.solutions.hands` are also supported automatically.

### Platform notes
- **macOS:** allow your terminal under *System Settings → Privacy & Security → Camera* and *Accessibility* (required for mouse control).
- **Linux:** PyAutoGUI needs an X11 session (Wayland is not supported) and `python3-tk`, `python3-dev`.
- **Windows:** works out of the box.

## Tests
`gestures.py` has no camera dependency, so it is unit-tested with synthetic hands:
```bash
python test_gestures.py
```
11 checks: every gesture, rotated and distant hands, finger-state map, and the debouncer.

## Tips
- Use good, even lighting and keep your hand 30-70 cm from the camera.
- If the cursor feels laggy, lower `--smooth`; if it jitters, raise it.

## Web simulator
`virtual-mouse-demo.html` runs the same classification logic in the browser on a synthetic hand, driving a virtual cursor on a mock screen. A web page cannot control your real OS cursor, so use the Python app for actual control.
