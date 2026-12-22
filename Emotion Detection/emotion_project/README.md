# Emotion Detection (FER2013 + CNN + real-time webcam)

Classifies facial expressions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
and shows the label with a confidence percentage on a live video stream.

## Pipeline
1. **Capture / preprocess**: webcam frame -> Haar cascade face detection -> grayscale crop -> 48x48.
2. **Model**: 3-block CNN (Conv-BN-ReLU x2 + MaxPool + Dropout), GlobalAvgPool, Dense(256), softmax.
   Augmentation (flip, rotation, zoom) and rescaling are layers inside the model.
3. **Prediction**: softmax probabilities -> top class + confidence %, smoothed over 5 frames.
4. **Display**: coloured box, "Happy 87%" label and per-emotion bars on the stream.

## Setup
    pip install -r requirements.txt
Download FER2013 (Kaggle: "FER2013", image-folder version) and arrange as:
    fer2013/train/<emotion>/*.jpg   and   fer2013/test/<emotion>/*.jpg

## Train
    python train_fer2013.py --data fer2013 --epochs 40
    python train_fer2013.py --data fer2013 --five     # Angry/Happy/Neutral/Sad/Surprise only
Produces emotion_model.keras, labels.json, training_curves.png, confusion_matrix.png.
A CNN like this typically reaches roughly 60-68% test accuracy on 7 classes (FER2013 labels are noisy;
human agreement is only ~65%). Fewer classes (--five) scores higher.

## Run live
    python realtime_emotion.py
    python realtime_emotion.py --image face.jpg
Keys: q quit, s snapshot.

## Report notes
- Imbalance: "disgust" has very few samples; consider class weights or dropping it (--five).
- Common confusions: fear<->sad, angry<->sad, neutral<->sad (see confusion_matrix.png).
- Improvements: transfer learning (MobileNetV2 on 96x96), more augmentation, face alignment.
