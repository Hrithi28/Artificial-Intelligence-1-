"""
Gesture recognition from the 21 MediaPipe hand landmarks.

This module is pure Python (no OpenCV / MediaPipe / PyAutoGUI), so it can be
unit-tested without a camera. Landmarks are a list of 21 (x, y) points in PIXEL
coordinates (so distances are not distorted by the frame's aspect ratio).

Landmark indices (MediaPipe Hands):
    0 wrist
    1-4   thumb   (CMC, MCP, IP, TIP)
    5-8   index   (MCP, PIP, DIP, TIP)
    9-12  middle  (MCP, PIP, DIP, TIP)
    13-16 ring    (MCP, PIP, DIP, TIP)
    17-20 pinky   (MCP, PIP, DIP, TIP)

Gesture map
    MOVE          index finger up, others folded      -> cursor follows index tip
    LEFT_CLICK    thumb + index pinch                  -> click
    RIGHT_CLICK   thumb + middle pinch                 -> right click
    SCROLL        index + middle up (V sign)           -> move hand up/down to scroll
    DOUBLE_CLICK  index + middle + ring up (3 fingers) -> double click
    IDLE          anything else (fist, open palm...)   -> no action
"""

import math

MOVE, LEFT_CLICK, RIGHT_CLICK = "MOVE", "LEFT_CLICK", "RIGHT_CLICK"
SCROLL, DOUBLE_CLICK, IDLE = "SCROLL", "DOUBLE_CLICK", "IDLE"

WRIST, THUMB_TIP = 0, 4
INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 8, 9, 12
# finger name -> (PIP joint, TIP) landmark indices
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}

PINCH_RATIO = 0.30     # pinch if thumb-tip to finger-tip distance < 30% of hand size


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm):
    """Wrist -> middle-finger knuckle. Used to make thresholds scale with distance to the camera."""
    return max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def fingers_up(lm):
    """
    {finger: bool}. A finger is 'up' when its tip is farther from the wrist than
    its PIP joint. Comparing distances (instead of y-coordinates) keeps this
    working even if the hand is tilted or rotated.
    """
    return {name: dist(lm[tip], lm[WRIST]) > dist(lm[pip], lm[WRIST])
            for name, (pip, tip) in FINGERS.items()}


def pinch_ratio(lm, finger):
    tip = FINGERS[finger][1]
    return dist(lm[THUMB_TIP], lm[tip]) / hand_size(lm)


def classify(lm, pinch=PINCH_RATIO):
    """Return one gesture constant for a single frame."""
    # Pinches are checked first: while pinching, the other finger states are unreliable.
    if pinch_ratio(lm, "index") < pinch:
        return LEFT_CLICK
    if pinch_ratio(lm, "middle") < pinch:
        return RIGHT_CLICK

    up = fingers_up(lm)
    pattern = (up["index"], up["middle"], up["ring"], up["pinky"])
    if pattern == (True, False, False, False):
        return MOVE
    if pattern == (True, True, False, False):
        return SCROLL
    if pattern == (True, True, True, False):
        return DOUBLE_CLICK
    return IDLE


class GestureDebouncer:
    """
    Only reports a gesture after it has been seen for `frames` consecutive frames,
    which removes single-frame flicker (a major cause of accidental clicks).
    """

    def __init__(self, frames=3):
        self.frames = frames
        self.candidate = IDLE
        self.count = 0
        self.stable = IDLE

    def update(self, gesture):
        if gesture == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = gesture, 1
        if self.count >= self.frames:
            self.stable = self.candidate
        return self.stable
