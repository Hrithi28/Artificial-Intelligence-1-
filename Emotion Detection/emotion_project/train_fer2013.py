"""
Train a CNN emotion classifier on FER2013.

Expected dataset layout (the common Kaggle "FER2013" image-folder version):
    fer2013/
        train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
        test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

Usage:
    python train_fer2013.py --data fer2013 --epochs 40
    python train_fer2013.py --data fer2013 --five      # only Angry, Happy, Neutral, Sad, Surprise
Outputs: emotion_model.keras, labels.json, training_curves.png, confusion_matrix.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

ALL = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
FIVE = ["angry", "happy", "neutral", "sad", "surprise"]


def load(data_dir, classes, batch, val_split):
    common = dict(color_mode="grayscale", image_size=(48, 48), label_mode="categorical",
                  class_names=classes, batch_size=batch, seed=42)
    train = keras.utils.image_dataset_from_directory(
        Path(data_dir) / "train", validation_split=val_split, subset="training", **common)
    val = keras.utils.image_dataset_from_directory(
        Path(data_dir) / "train", validation_split=val_split, subset="validation", **common)
    test = keras.utils.image_dataset_from_directory(
        Path(data_dir) / "test", shuffle=False, **{**common, "seed": None})
    ap = tf.data.AUTOTUNE
    return train.prefetch(ap), val.prefetch(ap), test.prefetch(ap)


def build_model(n_classes):
    """Input: raw 48x48 grayscale (0-255). Rescaling is inside the model."""
    def block(x, f):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    inp = keras.Input((48, 48, 1))
    x = layers.Rescaling(1 / 255.0)(inp)
    x = layers.RandomFlip("horizontal")(x)          # augmentation (active only in training)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    for f in (64, 128, 256):
        x = block(x, f)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fer2013")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--five", action="store_true", help="use only 5 emotions")
    a = ap.parse_args()

    classes = FIVE if a.five else ALL
    train, val, test = load(a.data, classes, a.batch, a.val_split)
    model = build_model(len(classes))
    model.summary()

    cbs = [
        keras.callbacks.ModelCheckpoint("emotion_model.keras", monitor="val_accuracy",
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, verbose=1),
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    ]
    hist = model.fit(train, validation_data=val, epochs=a.epochs, callbacks=cbs)
    json.dump(classes, open("labels.json", "w"))

    # curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, m in enumerate(("accuracy", "loss")):
        ax[i].plot(hist.history[m], label="train")
        ax[i].plot(hist.history["val_" + m], label="val")
        ax[i].set_title(m); ax[i].legend()
    fig.tight_layout(); fig.savefig("training_curves.png", dpi=120)

    # test evaluation
    loss, acc = model.evaluate(test, verbose=0)
    print(f"\nTest accuracy: {acc:.3f}")
    y_true = np.concatenate([y.numpy().argmax(1) for _, y in test])
    y_pred = model.predict(test, verbose=0).argmax(1)
    print(classification_report(y_true, y_pred, target_names=classes))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=45); plt.yticks(range(len(classes)), classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120)
    print("Saved emotion_model.keras, labels.json, training_curves.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
