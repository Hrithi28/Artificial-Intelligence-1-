"""
AI Virtual Mouse - control your computer's cursor with hand gestures.

Pipeline (per frame):
  webcam frame -> MediaPipe Hands (21 landmarks) -> gesture classifier -> PyAutoGUI mouse actions

Controls (see gestures.py for the full gesture map):
  Index finger up ........ move cursor        Thumb+Index pinch ..... left click
  Thumb+Middle pinch ..... right click        Index+Middle (V) ...... scroll (move hand up/down)
  Index+Middle+Ring ...... double click       Fist / open palm ...... rest (no action)
Keys in the preview window:  q = quit   p = pause / resume
"""

import argparse
import os
import time
import urllib.request

import cv2
import numpy as np
import pyautogui

from gestures import (GestureDebouncer, classify, INDEX_TIP, MIDDLE_TIP,
                      MOVE, LEFT_CLICK, RIGHT_CLICK, SCROLL, DOUBLE_CLICK, IDLE)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                    (17, 18), (18, 19), (19, 20)]

COLORS = {MOVE: (0, 200, 0), LEFT_CLICK: (0, 140, 255), RIGHT_CLICK: (255, 100, 0),
          SCROLL: (200, 0, 200), DOUBLE_CLICK: (0, 0, 255), IDLE: (160, 160, 160)}


# ------------------------------------------------------------------ hand tracking
class HandTracker:
    """
    Wraps MediaPipe so the rest of the app only sees: frame in -> 21 (x, y) pixel points out.
    Uses the classic `mp.solutions.hands` API when available, otherwise the newer
    Hand Landmarker (Tasks API), which needs a small model file that is downloaded once.
    """

    def __init__(self, model_path="hand_landmarker.task"):
        import mediapipe as mp
        self.mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        if self.legacy:
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=1, model_complexity=0,
                min_detection_confidence=0.7, min_tracking_confidence=0.6)
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            if not os.path.exists(model_path):
                print("Downloading hand landmark model (one time)...")
                urllib.request.urlretrieve(MODEL_URL, model_path)
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=0.7, min_tracking_confidence=0.6)
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ts = 0

    def process(self, bgr, timestamp_ms):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.legacy:
            res = self.hands.process(rgb)
            points = res.multi_hand_landmarks[0].landmark if res.multi_hand_landmarks else None
        else:
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = max(timestamp_ms, self.last_ts + 1)     # VIDEO mode needs strictly increasing timestamps
            self.last_ts = timestamp_ms
            res = self.landmarker.detect_for_video(image, timestamp_ms)
            points = res.hand_landmarks[0] if res.hand_landmarks else None
        if points is None:
            return None
        return [(p.x * w, p.y * h) for p in points]       # pixel coordinates


def draw_hand(img, lm, color):
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(map(int, lm[a])), tuple(map(int, lm[b])), color, 2)
    for x, y in lm:
        cv2.circle(img, (int(x), int(y)), 4, (255, 255, 255), -1)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="AI Virtual Mouse")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--smooth", type=float, default=5.0, help="cursor smoothing (higher = smoother but laggier)")
    ap.add_argument("--margin", type=int, default=100, help="active-area margin in pixels inside the camera frame")
    ap.add_argument("--scroll-gain", type=float, default=0.8, help="scroll speed multiplier")
    ap.add_argument("--dry-run", action="store_true", help="show gestures but do not control the real mouse")
    args = ap.parse_args()

    pyautogui.PAUSE = 0                    # no built-in delay after each call -> smooth motion
    pyautogui.FAILSAFE = True              # slam the real mouse into a screen corner to abort
    screen_w, screen_h = pyautogui.size()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1 or check permissions.")

    tracker = HandTracker()
    debounce = GestureDebouncer(frames=3)

    cur_x, cur_y = pyautogui.position()    # smoothed cursor position
    last_gesture, last_action = IDLE, 0.0
    scroll_prev_y = None
    paused, prev_time = False, time.time()
    message = ""

    print("Virtual mouse running. Press 'q' in the preview window to quit, 'p' to pause.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                         # mirror view feels natural
        h, w = frame.shape[:2]
        m = args.margin
        cv2.rectangle(frame, (m, m), (w - m, h - m), (255, 0, 255), 2)   # active area

        lm = tracker.process(frame, int(time.time() * 1000))
        gesture = IDLE
        if lm is not None:
            gesture = debounce.update(classify(lm))
            draw_hand(frame, lm, COLORS[gesture])
            ix, iy = lm[INDEX_TIP]
            now = time.time()

            if not paused:
                # ---- MOVE: map the active camera area to the full screen, then smooth
                if gesture == MOVE:
                    tx = np.interp(ix, (m, w - m), (0, screen_w))
                    ty = np.interp(iy, (m, h - m), (0, screen_h))
                    cur_x += (tx - cur_x) / args.smooth
                    cur_y += (ty - cur_y) / args.smooth
                    cur_x = float(np.clip(cur_x, 2, screen_w - 3))
                    cur_y = float(np.clip(cur_y, 2, screen_h - 3))
                    if not args.dry_run:
                        pyautogui.moveTo(cur_x, cur_y)

                # ---- one-shot actions fire when a gesture STARTS (with a cooldown)
                if gesture != last_gesture and now - last_action > 0.35:
                    action = {LEFT_CLICK: ("Left click", pyautogui.click),
                              RIGHT_CLICK: ("Right click", pyautogui.rightClick),
                              DOUBLE_CLICK: ("Double click", pyautogui.doubleClick)}.get(gesture)
                    if action:
                        message, fn = action
                        if not args.dry_run:
                            fn()
                        last_action = now

                # ---- SCROLL: vertical movement of the two raised fingertips
                if gesture == SCROLL:
                    y = (lm[INDEX_TIP][1] + lm[MIDDLE_TIP][1]) / 2
                    if scroll_prev_y is not None and abs(scroll_prev_y - y) > 4:     # dead zone
                        amount = int((scroll_prev_y - y) * args.scroll_gain)
                        if amount and not args.dry_run:
                            pyautogui.scroll(amount)
                        message = "Scroll " + ("up" if amount > 0 else "down")
                    scroll_prev_y = y
                else:
                    scroll_prev_y = None
            last_gesture = gesture
        else:
            debounce.update(IDLE)
            last_gesture, scroll_prev_y = IDLE, None

        fps = 1.0 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()
        cv2.putText(frame, f"{'PAUSED' if paused else gesture}   FPS {fps:.0f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS.get(gesture, (255, 255, 255)), 2)
        cv2.putText(frame, message, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("AI Virtual Mouse", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
