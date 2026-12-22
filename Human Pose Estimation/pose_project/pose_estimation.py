"""
Human Pose Estimation with MediaPipe Pose Landmarker
----------------------------------------------------
* Detects 33 body landmarks (incl. shoulders, elbows, wrists, hips, knees, ankles)
* Draws the connected skeleton in real time over the video feed
* Computes joint angles (elbows, shoulders, hips, knees) every frame
* Tracks movement across frames: angle history graph, joint speed, rep counter
* Optional CSV export of landmark coordinates + angles

Usage
    python pose_estimation.py                       # webcam
    python pose_estimation.py --video clip.mp4 --save
    python pose_estimation.py --image person.jpg
    python pose_estimation.py --exercise squat      # counts squats using knee angle
    python pose_estimation.py --csv motion.csv      # log landmarks + angles

Keys: q quit | s snapshot | g toggle angle graph | a toggle angle labels
"""
import argparse
import csv
import math
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")

# ---- landmark indices (MediaPipe Pose, 33 points) ------------------------------------------
NAMES = {0: "nose", 11: "l_shoulder", 12: "r_shoulder", 13: "l_elbow", 14: "r_elbow",
         15: "l_wrist", 16: "r_wrist", 23: "l_hip", 24: "r_hip", 25: "l_knee", 26: "r_knee",
         27: "l_ankle", 28: "r_ankle"}
ALL_NAMES = [
    "nose", "l_eye_inner", "l_eye", "l_eye_outer", "r_eye_inner", "r_eye", "r_eye_outer",
    "l_ear", "r_ear", "mouth_l", "mouth_r", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel",
    "l_foot_index", "r_foot_index"]

# skeleton connections (index pairs) -> drawn as bones, grouped for colouring
BONES = {
    "torso": [(11, 12), (11, 23), (12, 24), (23, 24)],
    "left":  [(11, 13), (13, 15), (23, 25), (25, 27), (15, 17), (15, 19), (15, 21), (17, 19),
              (27, 29), (29, 31), (27, 31)],
    "right": [(12, 14), (14, 16), (24, 26), (26, 28), (16, 18), (16, 20), (16, 22), (18, 20),
              (28, 30), (30, 32), (28, 32)],
    "face":  [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)],
}
BONE_COLOURS = {"torso": (255, 200, 0), "left": (0, 200, 255), "right": (80, 80, 255),
                "face": (200, 200, 200)}

# joint angles: name -> (point A, vertex B, point C); angle measured at B
ANGLES = {
    "L elbow":    (11, 13, 15), "R elbow":    (12, 14, 16),
    "L shoulder": (13, 11, 23), "R shoulder": (14, 12, 24),
    "L hip":      (11, 23, 25), "R hip":      (12, 24, 26),
    "L knee":     (23, 25, 27), "R knee":     (24, 26, 28),
}
VIS_MIN = 0.5   # ignore landmarks the model is not confident are visible


# ---- geometry ------------------------------------------------------------------------------
def angle_between(a, b, c):
    """Angle ABC in degrees, from three (x, y) points. Returns None if degenerate."""
    ba, bc = np.asarray(a, float) - b, np.asarray(c, float) - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if n < 1e-9:
        return None
    cosang = np.clip(np.dot(ba, bc) / n, -1.0, 1.0)
    return math.degrees(math.acos(cosang))


def compute_angles(pts, vis):
    """pts: (33,2) pixel coords, vis: (33,) visibility -> {name: degrees or None}."""
    out = {}
    for name, (i, j, k) in ANGLES.items():
        if min(vis[i], vis[j], vis[k]) < VIS_MIN:
            out[name] = None
        else:
            out[name] = angle_between(pts[i], pts[j], pts[k])
    return out


# ---- tracking helpers ----------------------------------------------------------------------
class Smoother:
    """Exponential moving average to reduce landmark jitter between frames."""
    def __init__(self, alpha=0.6):
        self.alpha, self.prev = alpha, None

    def __call__(self, pts):
        self.prev = pts if self.prev is None else self.alpha * pts + (1 - self.alpha) * self.prev
        return self.prev

    def reset(self):
        self.prev = None


class RepCounter:
    """Counts repetitions with a down/up state machine on one joint angle."""
    PRESETS = {  # exercise: (angle names, 'down' below this, 'up' above this)
        "squat": (("L knee", "R knee"), 100, 160),
        "curl":  (("L elbow", "R elbow"), 60, 150),
        "pushup": (("L elbow", "R elbow"), 90, 160),
    }

    def __init__(self, exercise):
        self.joints, self.low, self.high = self.PRESETS[exercise]
        self.exercise, self.count, self.stage = exercise, 0, "up"

    def update(self, angles):
        vals = [angles[j] for j in self.joints if angles.get(j) is not None]
        if not vals:
            return
        a = float(np.mean(vals))
        if a < self.low:
            self.stage = "down"
        elif a > self.high and self.stage == "down":
            self.stage, self.count = "up", self.count + 1


# ---- model ---------------------------------------------------------------------------------
def ensure_model(variant):
    path = MODEL_DIR / f"pose_landmarker_{variant}.task"
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    MODEL_DIR.mkdir(exist_ok=True)
    url = MODEL_URL.format(v=variant)
    print(f"[setup] Downloading pose_landmarker_{variant}.task ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:
        sys.exit(f"Could not download the model: {exc}\nDownload it manually:\n  {url}\n"
                 f"and save it as {path}")
    return str(path)


def make_landmarker(variant, mode):
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(variant)),
        running_mode=mode, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    return vision.PoseLandmarker.create_from_options(opts)


def extract(result, w, h):
    """First detected person -> (pts (33,2) pixels, vis (33,)) or (None, None)."""
    if not result.pose_landmarks:
        return None, None
    lm = result.pose_landmarks[0]
    pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=float)
    vis = np.array([getattr(p, "visibility", 1.0) or 0.0 for p in lm], dtype=float)
    return pts, vis


# ---- drawing -------------------------------------------------------------------------------
def draw_skeleton(frame, pts, vis, angles=None, show_angles=True):
    for group, pairs in BONES.items():
        for a, b in pairs:
            if vis[a] >= VIS_MIN and vis[b] >= VIS_MIN:
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)),
                         BONE_COLOURS[group], 3, cv2.LINE_AA)
    for i, (p, v) in enumerate(zip(pts, vis)):
        if v >= VIS_MIN:
            key = i in NAMES
            cv2.circle(frame, tuple(p.astype(int)), 6 if key else 3,
                       (0, 255, 0) if key else (255, 255, 255), -1, cv2.LINE_AA)
    if show_angles and angles:
        for name, (i, j, k) in ANGLES.items():
            a = angles.get(name)
            if a is not None:
                x, y = pts[j].astype(int)
                cv2.putText(frame, f"{a:.0f}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, f"{a:.0f}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 0), 1, cv2.LINE_AA)


def draw_graph(frame, history, title, rect=(10, None, 260, 110)):
    """Mini line graph of an angle history (0-180 deg) in the bottom-left corner."""
    x, y, w, h = rect
    y = frame.shape[0] - h - 10 if y is None else y
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    pts = [(x + int(i * w / max(1, history.maxlen - 1)), y + h - int(v / 180 * h))
           for i, v in enumerate(history) if v is not None]
    for p, q in zip(pts, pts[1:]):
        cv2.line(frame, p, q, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, title + " (deg)", (x + 6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def hud(frame, fps, counter, speed):
    lines = [f"FPS {fps:.0f}"]
    if speed is not None:
        lines.append(f"Wrist speed {speed:.0f} px/s")
    if counter:
        lines.append(f"{counter.exercise.capitalize()} reps: {counter.count} ({counter.stage})")
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2, cv2.LINE_AA)


# ---- main ----------------------------------------------------------------------------------
def run_image(args):
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Cannot read {args.image}")
    lm = make_landmarker(args.model, vision.RunningMode.IMAGE)
    h, w = img.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    pts, vis = extract(res, w, h)
    if pts is None:
        sys.exit("No person detected.")
    angles = compute_angles(pts, vis)
    draw_skeleton(img, pts, vis, angles)
    print("Key joint coordinates (pixels) and angles:")
    for i, n in NAMES.items():
        print(f"  {n:11s} x={pts[i][0]:7.1f} y={pts[i][1]:7.1f} vis={vis[i]:.2f}")
    for n, a in angles.items():
        print(f"  {n:11s} {'n/a' if a is None else f'{a:.1f} deg'}")
    cv2.imwrite("pose_result.jpg", img)
    print("Saved pose_result.jpg")
    cv2.imshow("Pose", img); cv2.waitKey(0)


def run_stream(args):
    src = args.video if args.video else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit("Cannot open video source.")
    lm = make_landmarker(args.model, vision.RunningMode.VIDEO)
    smoother = Smoother(args.smooth)
    counter = RepCounter(args.exercise) if args.exercise != "none" else None
    graph_joint = args.graph_joint
    history = deque(maxlen=150)
    writer, csv_f, csv_w = None, None, None
    if args.save and args.video:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter("pose_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
                                 (int(cap.get(3)), int(cap.get(4))))
    if args.csv:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["t_sec"] + [f"{n}_{c}" for n in ALL_NAMES for c in "xy"] + list(ANGLES))

    show_graph, show_angles = True, True
    t0 = prev_t = time.time()
    prev_wrists, fps = None, 0.0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        now = time.time()
        ts_ms = int((now - t0) * 1000)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts_ms)
        pts, vis = extract(res, w, h)
        speed = None
        if pts is not None:
            pts = smoother(pts)
            angles = compute_angles(pts, vis)
            draw_skeleton(frame, pts, vis, angles, show_angles)
            history.append(angles.get(graph_joint))
            if counter:
                counter.update(angles)
            wr = pts[[15, 16]]                       # movement tracking: wrist speed
            dt = max(now - prev_t, 1e-3)
            if prev_wrists is not None:
                speed = float(np.mean(np.linalg.norm(wr - prev_wrists, axis=1)) / dt)
            prev_wrists = wr
            if csv_w:
                row = [f"{now - t0:.3f}"] + [f"{v:.1f}" for p in pts for v in p]
                row += ["" if angles[k] is None else f"{angles[k]:.1f}" for k in ANGLES]
                csv_w.writerow(row)
        else:
            smoother.reset(); prev_wrists = None; history.append(None)

        fps = 0.9 * fps + 0.1 / max(now - prev_t, 1e-3)
        prev_t = now
        if show_graph:
            draw_graph(frame, history, graph_joint)
        hud(frame, fps, counter, speed)
        if writer:
            writer.write(frame)
        cv2.imshow("Human Pose Estimation (q quit)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            cv2.imwrite("pose_snapshot.jpg", frame); print("saved pose_snapshot.jpg")
        elif k == ord("g"):
            show_graph = not show_graph
        elif k == ord("a"):
            show_angles = not show_angles
    cap.release()
    if writer: writer.release()
    if csv_f: csv_f.close()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="MediaPipe human pose estimation")
    ap.add_argument("--image"); ap.add_argument("--video")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="lite")
    ap.add_argument("--exercise", choices=["none", *RepCounter.PRESETS], default="none")
    ap.add_argument("--graph-joint", default="R elbow", choices=list(ANGLES))
    ap.add_argument("--smooth", type=float, default=0.6, help="EMA factor (1 = no smoothing)")
    ap.add_argument("--csv", help="write landmarks + angles per frame to this CSV")
    ap.add_argument("--save", action="store_true", help="save annotated video (video mode)")
    args = ap.parse_args()
    run_image(args) if args.image else run_stream(args)


if __name__ == "__main__":
    main()
