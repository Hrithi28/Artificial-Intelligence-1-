"""
Face Detection & Recognition System
-----------------------------------
Pipeline
  1. Detect faces        -> YuNet (DNN)  or  Haar Cascade  (choose with --detector)
  2. Extract embeddings  -> SFace (128-d feature vector per face)
  3. Recognise           -> cosine similarity against embeddings of known people
  4. Display             -> bounding boxes + identity labels (+ confidence)

Commands
  python face_app.py enroll                       # build database from known_faces/<name>/*.jpg
  python face_app.py image  --input photo.jpg     # recognise faces in an image
  python face_app.py webcam                       # real-time recognition from webcam
  python face_app.py video  --input clip.mp4      # recognise faces in a video file
"""

import argparse
import pickle
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
KNOWN_DIR = BASE_DIR / "known_faces"
OUTPUT_DIR = BASE_DIR / "output"
DB_PATH = BASE_DIR / "embeddings.pkl"

MODEL_URLS = {
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    "haar": (
        "haarcascade_frontalface_default.xml",
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
        "haarcascade_frontalface_default.xml",
    ),
    "sface": (
        "face_recognition_sface_2021dec.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Cosine-similarity threshold recommended by the OpenCV SFace authors.
DEFAULT_THRESHOLD = 0.363


# --------------------------------------------------------------------------- #
# Model handling
# --------------------------------------------------------------------------- #
def ensure_model(key: str) -> str:
    """Download an ONNX model on first use and return its local path."""
    filename, url = MODEL_URLS[key]
    path = MODEL_DIR / filename
    if path.exists() and path.stat().st_size > 10_000:
        return str(path)
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"[setup] Downloading {filename} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # network problems
        sys.exit(
            f"Could not download {filename}: {exc}\n"
            f"Download it manually from:\n  {url}\nand place it in {MODEL_DIR}/"
        )
    return str(path)


# --------------------------------------------------------------------------- #
# Face engine: detection + embedding
# --------------------------------------------------------------------------- #
class FaceEngine:
    def __init__(self, detector: str = "yunet", score_threshold: float = 0.8):
        self.detector_name = detector
        self.recognizer = cv2.FaceRecognizerSF.create(ensure_model("sface"), "")

        if detector == "yunet":
            self.yunet = cv2.FaceDetectorYN.create(
                ensure_model("yunet"), "", (320, 320), score_threshold, 0.3, 5000
            )
        elif detector == "haar":
            bundled = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            cascade = str(bundled) if bundled.exists() else ensure_model("haar")
            self.haar = cv2.CascadeClassifier(cascade)
            if self.haar.empty():
                sys.exit("Failed to load Haar cascade file.")
        else:
            raise ValueError("detector must be 'yunet' or 'haar'")

    # ---- detection -------------------------------------------------------- #
    def detect(self, frame: np.ndarray):
        """Return a list of dicts: {'box': (x, y, w, h), 'raw': yunet_row|None}."""
        faces = []
        if self.detector_name == "yunet":
            h, w = frame.shape[:2]
            self.yunet.setInputSize((w, h))
            _, rows = self.yunet.detect(frame)
            if rows is not None:
                for row in rows:
                    x, y, bw, bh = row[:4].astype(int)
                    faces.append({"box": (x, y, bw, bh), "raw": row})
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            boxes = self.haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
            )
            for (x, y, bw, bh) in boxes:
                faces.append({"box": (int(x), int(y), int(bw), int(bh)), "raw": None})
        return faces

    # ---- embedding -------------------------------------------------------- #
    def embed(self, frame: np.ndarray, face: dict) -> np.ndarray:
        """128-d L2-normalised embedding for one detected face."""
        if face["raw"] is not None:
            aligned = self.recognizer.alignCrop(frame, face["raw"])  # landmark alignment
        else:  # Haar gives no landmarks -> plain crop, resized to SFace input size
            x, y, w, h = face["box"]
            x, y = max(x, 0), max(y, 0)
            crop = frame[y : y + h, x : x + w]
            aligned = cv2.resize(crop, (112, 112))
        feat = self.recognizer.feature(aligned).flatten()
        return feat / (np.linalg.norm(feat) + 1e-10)


# --------------------------------------------------------------------------- #
# Face database
# --------------------------------------------------------------------------- #
def build_database(engine: FaceEngine) -> dict:
    """Scan known_faces/<person>/* and store embeddings per person."""
    if not KNOWN_DIR.exists():
        sys.exit(f"Folder '{KNOWN_DIR}' not found. Create it with one sub-folder per person.")

    db = {}
    for person_dir in sorted(p for p in KNOWN_DIR.iterdir() if p.is_dir()):
        embeddings = []
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [skip] cannot read {img_path.name}")
                continue
            faces = engine.detect(img)
            if not faces:
                print(f"  [skip] no face found in {person_dir.name}/{img_path.name}")
                continue
            # use the largest face in an enrolment photo
            face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
            embeddings.append(engine.embed(img, face))
        if embeddings:
            db[person_dir.name] = np.stack(embeddings)
            print(f"[enroll] {person_dir.name}: {len(embeddings)} image(s)")
        else:
            print(f"[enroll] {person_dir.name}: no usable images")

    if not db:
        sys.exit("No faces enrolled. Add images to known_faces/<name>/ and retry.")

    with open(DB_PATH, "wb") as fh:
        pickle.dump({"detector": engine.detector_name, "people": db}, fh)
    print(f"[enroll] Saved {len(db)} identities to {DB_PATH.name}")
    return db


def load_database(engine: FaceEngine) -> dict:
    if not DB_PATH.exists():
        print("[info] No embeddings database found - every face will be 'Unknown'. "
              "Run 'enroll' first.")
        return {}
    with open(DB_PATH, "rb") as fh:
        data = pickle.load(fh)
    if data.get("detector") != engine.detector_name:
        print(f"[warn] Database was built with '{data.get('detector')}' but you are "
              f"using '{engine.detector_name}'. Re-run enroll with the same --detector.")
    return data["people"]


def identify(embedding: np.ndarray, db: dict, threshold: float):
    """Best-matching identity by cosine similarity, or ('Unknown', best_score)."""
    best_name, best_score = "Unknown", -1.0
    for name, embs in db.items():
        score = float(np.max(embs @ embedding))
        if score > best_score:
            best_name, best_score = name, score
    if best_score < threshold:
        return "Unknown", best_score
    return best_name, best_score


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def annotate(frame, engine, db, threshold):
    faces = engine.detect(frame)
    for face in faces:
        x, y, w, h = face["box"]
        name, score = identify(engine.embed(frame, face), db, threshold) if db else ("Unknown", 0.0)
        known = name != "Unknown"
        colour = (0, 200, 0) if known else (0, 0, 230)
        label = f"{name} ({score:.2f})" if db else name

        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y - th - base - 6, 0)
        cv2.rectangle(frame, (x, top), (x + tw + 8, top + th + base + 6), colour, -1)
        cv2.putText(frame, label, (x + 4, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame, len(faces)


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_image(engine, db, args):
    img = cv2.imread(args.input)
    if img is None:
        sys.exit(f"Cannot read image: {args.input}")
    out, n = annotate(img, engine, db, args.threshold)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"result_{Path(args.input).stem}.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"[image] {n} face(s) detected -> saved {out_path}")
    if not args.no_display:
        cv2.imshow("Face Recognition (press any key)", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(engine, db, args, source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit("Cannot open video source.")
    writer = None
    if args.save and source != 0:
        OUTPUT_DIR.mkdir(exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(OUTPUT_DIR / "result_video.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    print("[stream] Press 'q' to quit, 's' to save a snapshot.")
    tick = cv2.getTickCount()
    fps_txt = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, n = annotate(frame, engine, db, args.threshold)

        now = cv2.getTickCount()
        fps_txt = 0.9 * fps_txt + 0.1 * (cv2.getTickFrequency() / (now - tick))
        tick = now
        cv2.putText(frame, f"Faces: {n}  FPS: {fps_txt:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        if writer:
            writer.write(frame)
        cv2.imshow("Face Detection & Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            OUTPUT_DIR.mkdir(exist_ok=True)
            p = OUTPUT_DIR / f"snapshot_{cv2.getTickCount()}.jpg"
            cv2.imwrite(str(p), frame)
            print(f"[stream] saved {p}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Face detection & recognition")
    parser.add_argument("mode", choices=["enroll", "image", "webcam", "video"])
    parser.add_argument("--input", help="image/video path (for image & video modes)")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="cosine similarity needed to accept a match (default 0.363)")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--save", action="store_true", help="save annotated video output")
    parser.add_argument("--no-display", action="store_true", help="don't open a window")
    args = parser.parse_args()

    engine = FaceEngine(args.detector)

    if args.mode == "enroll":
        build_database(engine)
        return

    db = load_database(engine)
    if args.mode == "image":
        if not args.input:
            sys.exit("--input is required for image mode")
        run_image(engine, db, args)
    elif args.mode == "video":
        if not args.input:
            sys.exit("--input is required for video mode")
        run_stream(engine, db, args, args.input)
    else:
        run_stream(engine, db, args, args.camera)


if __name__ == "__main__":
    main()
