"""
Real-time emotion detection from a webcam (or image / video file).

    python realtime_emotion.py                    # webcam
    python realtime_emotion.py --image face.jpg
    python realtime_emotion.py --video clip.mp4

Pipeline: capture frame -> Haar face detection -> crop, grayscale, resize 48x48
-> CNN -> label + confidence % drawn on the video stream.
Keys: q = quit, s = save snapshot.
"""
import argparse
import json
from collections import deque

import cv2
import numpy as np
from tensorflow import keras

COLOURS = {"happy": (0, 200, 0), "sad": (200, 120, 0), "angry": (0, 0, 230),
           "surprise": (0, 200, 230), "neutral": (200, 200, 200),
           "fear": (180, 0, 180), "disgust": (0, 140, 90)}


def load_cascade():
    """Use OpenCV's bundled Haar file, or download it if this install lacks it."""
    import os, urllib.request
    bundled = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.exists(bundled):
        return bundled
    local = "haarcascade_frontalface_default.xml"
    if not os.path.exists(local):
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + local, local)
    return local


def preprocess(gray_face):
    face = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    return face.astype("float32").reshape(1, 48, 48, 1)   # model rescales internally


def annotate(frame, model, labels, cascade, history):
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    boxes = cascade.detectMultiScale(gray, 1.1, 6, minSize=(60, 60))
    for i, (x, y, w, h) in enumerate(boxes):
        probs = model.predict(preprocess(gray[y:y + h, x:x + w]), verbose=0)[0]
        history.setdefault(i, deque(maxlen=5)).append(probs)   # smooth over last 5 frames
        probs = np.mean(history[i], axis=0)
        k = int(probs.argmax())
        label, conf = labels[k], probs[k] * 100
        colour = COLOURS.get(label, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        text = f"{label.capitalize()} {conf:.0f}%"
        cv2.rectangle(frame, (x, y - 28), (x + 10 + 11 * len(text), y), colour, -1)
        cv2.putText(frame, text, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 2, cv2.LINE_AA)
        # per-emotion bars next to the face
        for j, (lab, p) in enumerate(zip(labels, probs)):
            by = y + 16 * j
            cv2.rectangle(frame, (x + w + 6, by), (x + w + 6 + int(p * 90), by + 10), colour, -1)
            cv2.putText(frame, lab[:4], (x + w + 100, by + 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return frame, len(boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotion_model.keras")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--image"); ap.add_argument("--video")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    model = keras.models.load_model(a.model)
    labels = json.load(open(a.labels))
    cascade = cv2.CascadeClassifier(load_cascade())
    if cascade.empty():
        raise SystemExit("Haar cascade not found in your OpenCV install.")

    if a.image:
        img = cv2.imread(a.image)
        out, n = annotate(img, model, labels, cascade, {})
        cv2.imwrite("emotion_result.jpg", out)
        print(f"{n} face(s); saved emotion_result.jpg")
        cv2.imshow("Emotion", out); cv2.waitKey(0); return

    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    history, tick, fps = {}, cv2.getTickCount(), 0.0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame, n = annotate(frame, model, labels, cascade, history)
        if n == 0:
            history.clear()
        now = cv2.getTickCount()
        fps = 0.9 * fps + 0.1 * cv2.getTickFrequency() / (now - tick); tick = now
        cv2.putText(frame, f"FPS {fps:.0f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 0), 2)
        cv2.imshow("Emotion Detection (q quit, s snapshot)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            cv2.imwrite("emotion_snapshot.jpg", frame); print("saved emotion_snapshot.jpg")
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
