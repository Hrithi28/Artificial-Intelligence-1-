# Face Detection & Recognition (OpenCV)

Detects faces in images / video / webcam, recognises them by comparing 128-d
embeddings against a database of known people, and draws bounding boxes with
identity labels.

## How it works
1. **Detection**: YuNet (DNN, default) or Haar Cascade (`--detector haar`) finds face bounding boxes.
2. **Embedding**: SFace converts each (aligned) face into a 128-d feature vector.
3. **Recognition**: the cosine similarity between the new embedding and every stored
   embedding is computed. Best match >= threshold (0.363) -> that person's name, else `Unknown`.
4. **Display**: green box = known person, red box = unknown, with name + similarity score.

## Setup
    pip install -r requirements.txt
ONNX models (YuNet, SFace) download automatically into `models/` on first run.

## Usage
1. Add 3-5 clear photos per person:  `known_faces/<Person_Name>/photo1.jpg ...`
   (delete the placeholder .txt files)
2. Build the database:
       python face_app.py enroll
3. Recognise:
       python face_app.py image  --input group.jpg
       python face_app.py webcam            # q = quit, s = snapshot
       python face_app.py video  --input clip.mp4 --save

Options: `--detector yunet|haar`, `--threshold 0.363`, `--camera 0`, `--no-display`.
If you enroll with one detector, use the same one when recognising.

## Notes for your report
- Haar Cascades are fast but sensitive to angle/lighting; YuNet (DNN) is more robust and gives
  landmarks, which enable face alignment and noticeably better recognition accuracy.
- Raise `--threshold` to reduce false matches, lower it to reduce missed matches.
- More enrollment photos (different angles/lighting) improve accuracy.
