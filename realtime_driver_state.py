import argparse
import json
import os
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

try:
    from tensorflow.keras.models import load_model
except ModuleNotFoundError:
    from keras.models import load_model


DEFAULT_CLASS_NAMES = ["open", "closed", "yawn", "no_yawn"]
DROWSY_CLASSES = {"closed", "yawn"}


def parse_args():
    """Parse command-line options for easy tuning without code edits."""
    parser = argparse.ArgumentParser(description="Real-time driver state detection")
    parser.add_argument("--model", default="drowsiness_model.h5", help="Path to trained .h5 model")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--alert-frames",
        type=int,
        default=12,
        help="Consecutive drowsy frames before alert is shown",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=7,
        help="Prediction smoothing window size",
    )
    return parser.parse_args()


def load_cascades():
    """Load Haar cascades from OpenCV's built-in data folder."""
    face_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    eye_path = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")

    face_cascade = cv2.CascadeClassifier(face_path)
    eye_cascade = cv2.CascadeClassifier(eye_path)

    if face_cascade.empty() or eye_cascade.empty():
        raise RuntimeError("Failed to load Haar cascades from OpenCV data directory.")

    return face_cascade, eye_cascade


def load_model_class_names():
    """Load class names in model output order from preprocess metadata if available."""
    metadata_path = Path("outputs") / "preprocess" / "preprocess_metadata.json"
    if not metadata_path.exists():
        return DEFAULT_CLASS_NAMES

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    class_indices = metadata.get("class_indices", {})
    if not class_indices:
        return DEFAULT_CLASS_NAMES

    ordered = [
        class_name.lower()
        for class_name, _idx in sorted(class_indices.items(), key=lambda item: int(item[1]))
    ]
    return ordered


def largest_box(boxes):
    """Pick the largest detected box for stable tracking."""
    if len(boxes) == 0:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def extract_eye_region(frame_bgr, gray_frame, face_box, eye_cascade):
    """Detect eyes inside the face and return a combined eye ROI."""
    x, y, w, h = face_box

    face_gray = gray_frame[y : y + h, x : x + w]
    face_color = frame_bgr[y : y + h, x : x + w]

    eyes = eye_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(20, 20),
    )

    if len(eyes) == 0:
        return None, None

    # Use the two largest eye detections when possible.
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

    ex_min = min(e[0] for e in eyes)
    ey_min = min(e[1] for e in eyes)
    ex_max = max(e[0] + e[2] for e in eyes)
    ey_max = max(e[1] + e[3] for e in eyes)

    # Add small padding for stability.
    pad_x = int((ex_max - ex_min) * 0.15)
    pad_y = int((ey_max - ey_min) * 0.25)

    ex_min = max(0, ex_min - pad_x)
    ey_min = max(0, ey_min - pad_y)
    ex_max = min(w, ex_max + pad_x)
    ey_max = min(h, ey_max + pad_y)

    roi = face_color[ey_min:ey_max, ex_min:ex_max]

    if roi.size == 0:
        return None, None

    # Return ROI and ROI box in full-frame coordinates for drawing.
    roi_box = (x + ex_min, y + ey_min, ex_max - ex_min, ey_max - ey_min)
    return roi, roi_box


def preprocess_eye_roi(eye_roi):
    """Resize to 64x64 and normalize pixel values to [0, 1]."""
    eye_rgb = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2RGB)
    eye_resized = cv2.resize(eye_rgb, (64, 64), interpolation=cv2.INTER_AREA)
    eye_norm = eye_resized.astype("float32") / 255.0
    return np.expand_dims(eye_norm, axis=0)


def main():
    args = parse_args()

    model_candidates = [
        Path(args.model),
        Path("outputs") / "models" / "drowsiness_model.h5",
    ]
    model_path = next((path for path in model_candidates if path.exists()), None)
    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Checked: " + ", ".join(str(path) for path in model_candidates)
        )

    model = load_model(str(model_path))
    face_cascade, eye_cascade = load_cascades()
    class_names = load_model_class_names()

    print(f"Using model: {model_path.resolve()}")
    print(f"Using class order: {class_names}")

    cv2.setUseOptimized(True)

    # CAP_DSHOW helps reduce webcam initialization lag on many Windows setups.
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    history = deque(maxlen=max(1, args.smooth_window))
    drowsy_streak = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: Failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80),
        )

        predicted_label = "no_yawn"
        confidence = 0.0
        eye_box = None

        face_box = largest_box(faces)
        if face_box is not None:
            x, y, w, h = face_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 180, 255), 2)

            eye_roi, eye_box = extract_eye_region(frame, gray, face_box, eye_cascade)
            if eye_roi is not None:
                model_input = preprocess_eye_roi(eye_roi)
                probs = model.predict(model_input, verbose=0)[0]
                class_idx = int(np.argmax(probs))
                if 0 <= class_idx < len(class_names):
                    predicted_label = class_names[class_idx]
                else:
                    predicted_label = "no_yawn"
                confidence = float(probs[class_idx])

                history.append(predicted_label)
            else:
                # No eye ROI in this frame: gradually reduce streak instead of hard reset.
                drowsy_streak = max(0, drowsy_streak - 1)
        else:
            # No face: reset smoothing history to avoid stale labels.
            history.clear()
            drowsy_streak = 0

        stable_label = predicted_label
        if history:
            stable_label = Counter(history).most_common(1)[0][0]

        if stable_label in DROWSY_CLASSES:
            drowsy_streak += 1
        else:
            drowsy_streak = max(0, drowsy_streak - 1)

        alert_active = drowsy_streak >= max(1, args.alert_frames)

        if eye_box is not None:
            ex, ey, ew, eh = eye_box
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (60, 255, 60), 2)

        state_text = f"State: {stable_label} ({confidence:.2f})"
        cv2.putText(
            frame,
            state_text,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (30, 255, 30),
            2,
        )

        streak_text = f"Drowsy streak: {drowsy_streak}"
        cv2.putText(
            frame,
            streak_text,
            (12, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 220, 0),
            2,
        )

        if alert_active:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 255), -1)
            cv2.putText(
                frame,
                "DROWSY ALERT",
                (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3,
            )

        cv2.imshow("Driver State Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
