# Human Pose Estimation (MediaPipe Pose Landmarker)

Detects 33 body landmarks from an image, video or webcam, draws the connected skeleton
live, computes joint angles and tracks movement across frames.

## Pipeline
1. **Capture**: webcam / video / image frame (OpenCV).
2. **Pose estimation**: MediaPipe Pose Landmarker (Tasks API) returns 33 landmarks with
   x, y, z and a visibility score. Model auto-downloads on first run (`--model lite|full|heavy`).
3. **Key points**: shoulders (11, 12), elbows (13, 14), wrists (15, 16), hips (23, 24),
   knees (25, 26), ankles (27, 28), plus face, hands and feet.
4. **Joint angles**: angle at the middle point of 3 landmarks, e.g. knee = hip-knee-ankle.
   `angle = acos( (BA . BC) / (|BA||BC|) )`. Low-visibility points are ignored.
5. **Tracking over frames**: EMA smoothing of landmarks, angle-history graph, wrist speed
   (px/s), and a rep counter (`--exercise squat|curl|pushup`) using a down/up state machine.
6. **Visualisation**: colour-coded skeleton (left / right / torso / face), angle labels,
   HUD with FPS, reps and graph. Optional CSV log of every landmark + angle per frame.

## Setup
    pip install -r requirements.txt
(Needs internet on first run to download the model, about 5-30 MB depending on variant.)

## Run
    python pose_estimation.py                          # webcam
    python pose_estimation.py --video clip.mp4 --save  # writes pose_output.mp4
    python pose_estimation.py --image person.jpg       # prints coordinates + angles
    python pose_estimation.py --exercise squat --graph-joint "R knee"
    python pose_estimation.py --csv motion.csv
Keys: q quit, s snapshot, g toggle graph, a toggle angle labels.

## Real-camera browser demo
Open `pose_live_mediapipe.html` (needs internet). Allow camera access, and if the
camera is blocked when opening the file directly, serve the folder with
`python -m http.server` and open http://localhost:8000/pose_live_mediapipe.html.

## Report notes
- Lite model = fastest, Heavy = most accurate. Visibility/presence scores handle occlusion.
- Landmarks are normalised (0-1); multiply by frame width/height for pixels.
- 2D angles change with camera angle; `world_landmarks` (metres, 3D) give viewpoint-independent angles.
- Smoothing trades jitter for lag (`--smooth 1.0` disables it).
- Applications: fitness rep counting, physiotherapy, sports analysis, gesture control.
