
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from collections import deque
from ultralytics import YOLO

# Add ClassSense project root to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cv_modules.attention import AttentionEstimator, class_attention
from cv_modules.mp_pitch import MediaPipePitch


# ==============================
# CONFIGURATION
# ==============================

FACE_MODEL = "cv_modules/models/face_detection_yunet_2023mar.onnx"
HAND_MODEL = "cv_modules/models/hand_landmarker.task"

ACTIVITY_MODEL = "models/activity_classifier/activity_model_two_hand.joblib"
OBJECT_MODEL = "models/object_detection/yolo26n_3class_wallet_v2.pt"

CAMERA_ID = 0

YOLO_CONFIDENCE = 0.35
YOLO_IMAGE_SIZE = 640
YOLO_INTERVAL = 3

WINDOW_SECONDS = 1.0

# ==============================
# LOAD TRAINED MODELS
# ==============================

print("Loading activity classifier...")

activity_bundle = joblib.load(ACTIVITY_MODEL)

activity_classifier = activity_bundle["model"]
FEATURE_COLUMNS = activity_bundle["features"]
ACTIVITY_CLASSES = activity_bundle["classes"]

print("Activity classes:", ACTIVITY_CLASSES)
print("Activity features:", len(FEATURE_COLUMNS))

print("Loading YOLO26...")

object_detector = YOLO(OBJECT_MODEL)

print("Object classes:", object_detector.names)

# ==============================
# INITIALIZE MEDIAPIPE HANDS
# ==============================

mp_vision = mp.tasks.vision

hand_options = mp_vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=HAND_MODEL
    ),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

print("Model initialization section ready.")


# ==============================
# ACTIVITY FEATURE EXTRACTION
# ==============================

def movement_features(points, timestamps):
    points = np.asarray(points, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    result = {
        "mean_speed": 0.0,
        "std_speed": 0.0,
        "max_speed": 0.0,
        "movement_range": 0.0,
        "mean_x": 0.0,
        "mean_y": 0.0,
        "std_x": 0.0,
        "std_y": 0.0,
    }

    if len(points) == 0:
        return result

    result.update({
        "mean_x": points[:, 0].mean(),
        "mean_y": points[:, 1].mean(),
        "std_x": points[:, 0].std(),
        "std_y": points[:, 1].std(),
    })

    if len(points) > 1:
        distances = np.linalg.norm(
            np.diff(points, axis=0), axis=1
        )

        time_diff = np.diff(timestamps) / 1000.0

        valid = (
            (time_diff > 0) &
            (time_diff <= 0.100)
        )

        speeds = distances[valid] / time_diff[valid]

        if len(speeds):
            result.update({
                "mean_speed": speeds.mean(),
                "std_speed": speeds.std(),
                "max_speed": speeds.max(),
            })

        result["movement_range"] = np.linalg.norm(
            points.max(axis=0) - points.min(axis=0)
        )

    return result


def grip_features(points):
    points = np.asarray(points, dtype=float)

    if len(points) == 0:
        return 0.0, 0.0

    distances = np.linalg.norm(
        points[:, 0:2] - points[:, 2:4],
        axis=1
    )

    return distances.mean(), distances.std()


def extract_live_features(frames):
    result = {}

    total_frames = len(frames)

    if total_frames == 0:
        return None

    hand_a = []
    hand_b = []
    grip_a = []
    grip_b = []

    two_hand_distances = []
    two_hand_timestamps = []

    one_hand_frames = 0
    two_hand_frames = 0

    for frame in frames:
        a, b = frame["hands"]

        if a is not None:
            hand_a.append(a["values"])
            grip_a.append(a["values"][2:6])

        if b is not None:
            hand_b.append(b["values"])
            grip_b.append(b["values"][2:6])

        if a is not None and b is not None:
            two_hand_frames += 1

            distance = np.linalg.norm(
                a["values"][:2] - b["values"][:2]
            )

            two_hand_distances.append(distance)
            two_hand_timestamps.append(frame["timestamp"])

        elif a is not None or b is not None:
            one_hand_frames += 1

    result["hand_visibility"] = (
        (one_hand_frames + two_hand_frames) / total_frames
    )

    result["one_hand_frames"] = one_hand_frames
    result["two_hand_frames"] = two_hand_frames

    result["two_hand_visibility"] = (
        two_hand_frames / total_frames
    )

    # Individual hand features

    for name, hand_data, grip_data, hand_index in [
        ("hand_a", hand_a, grip_a, 0),
        ("hand_b", hand_b, grip_b, 1)
    ]:

        hand_timestamps = [
            frame["timestamp"]
            for frame in frames
            if frame["hands"][hand_index] is not None
        ]

        if hand_data:
            hand_data = np.asarray(hand_data, dtype=float)

            features = movement_features(
                hand_data[:, :2],
                hand_timestamps
            )

            grip_mean, grip_std = grip_features(grip_data)

        else:
            features = movement_features([], [])
            grip_mean, grip_std = 0.0, 0.0

        for feature_name, value in features.items():
            result[f"{name}_{feature_name}"] = value

        result[f"{name}_mean_grip_distance"] = grip_mean
        result[f"{name}_std_grip_distance"] = grip_std

    # Combined movement: midpoint between both wrists

    combined_points = []
    combined_timestamps = []

    for frame in frames:
        a, b = frame["hands"]

        if a is not None and b is not None:
            midpoint = (
                a["values"][:2] + b["values"][:2]
            ) / 2.0

            combined_points.append(midpoint)
            combined_timestamps.append(frame["timestamp"])

    combined = movement_features(
        combined_points,
        combined_timestamps
    )

    for feature_name, value in combined.items():
        result[f"combined_{feature_name}"] = value

    # Wrist coordination

    distances = np.asarray(two_hand_distances)

    if len(distances):
        result["wrist_distance_mean"] = distances.mean()
        result["wrist_distance_std"] = distances.std()
        result["wrist_distance_min"] = distances.min()
        result["wrist_distance_max"] = distances.max()

        result["wrist_distance_range"] = (
            distances.max() - distances.min()
        )

        if len(distances) > 1:
            distance_changes = np.abs(np.diff(distances))

            time_diff = (
                np.diff(np.asarray(two_hand_timestamps))
                / 1000.0
            )

            valid = (
                (time_diff > 0) &
                (time_diff <= 0.100)
            )

            rates = distance_changes[valid] / time_diff[valid]

            result["wrist_distance_change"] = (
                rates.mean() if len(rates) else 0.0
            )
        else:
            result["wrist_distance_change"] = 0.0

    else:
        for feature in [
            "wrist_distance_mean",
            "wrist_distance_std",
            "wrist_distance_min",
            "wrist_distance_max",
            "wrist_distance_range",
            "wrist_distance_change"
        ]:
            result[feature] = 0.0

    return result


print("Activity feature extraction functions ready.")


# ==============================
# LIVE HAND TRACKER
# ==============================

class LiveHandTracker:

    def __init__(self):
        self.previous = [None, None]
        self.initialized = False

    def update(self, detections):

        detections = detections[:2]

        assigned = [None, None]

        # Initialize A/B when both hands are visible.
        if len(detections) == 2:

            detections.sort(
                key=lambda d: d["values"][0]
            )

            assigned = detections
            self.initialized = True

        # Assign one visible hand to its nearest previous position.
        elif len(detections) == 1 and self.initialized:

            detection = detections[0]

            distances = [
                np.linalg.norm(
                    detection["values"][:2] -
                    self.previous[i][:2]
                ) if self.previous[i] is not None
                else float("inf")
                for i in range(2)
            ]

            nearest = int(np.argmin(distances))
            assigned[nearest] = detection

        # Update previous positions.
        for hand_id, detection in enumerate(assigned):

            if detection is not None:
                self.previous[hand_id] = (
                    detection["values"].copy()
                )

        return assigned


def detect_live_hands(hand_detector, frame, timestamp_ms):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = hand_detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    detections = []

    for landmarks in result.hand_landmarks:

        wrist = landmarks[0]
        index_tip = landmarks[8]
        thumb_tip = landmarks[4]

        values = np.array([
            wrist.x,
            wrist.y,
            index_tip.x,
            index_tip.y,
            thumb_tip.x,
            thumb_tip.y
        ], dtype=float)

        detections.append({
            "values": values,
            "landmarks": landmarks,
            "timestamp": timestamp_ms
        })

    return detections


def draw_live_hands(frame, assigned):

    height, width = frame.shape[:2]

    for hand_id, detection in enumerate(assigned):

        if detection is None:
            continue

        values = detection["values"]

        color = (
            (0, 255, 0)
            if hand_id == 0
            else (255, 100, 0)
        )

        # Draw wrist, index tip, and thumb tip.
        for x_norm, y_norm in [
            values[0:2],
            values[2:4],
            values[4:6]
        ]:

            point = (
                int(x_norm * width),
                int(y_norm * height)
            )

            cv2.circle(
                frame,
                point,
                6,
                color,
                -1
            )

        label = "Hand A" if hand_id == 0 else "Hand B"

        x = int(values[0] * width)
        y = int(values[1] * height)

        cv2.putText(
            frame,
            label,
            (x + 10, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )


print("Live hand tracker ready.")


# ==============================
# FACE TRACKER
# ==============================

class SimpleTracker:

    def __init__(
        self,
        max_dist=80,
        max_age=45,
        min_hits=8,
        min_size=40
    ):
        self.max_dist = max_dist
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_size = min_size

        self.next_id = 1
        self.next_key = 0
        self.tracks = {}

    def update(self, detections):

        faces = []
        used = set()

        for row in detections:

            size = max(row[2], row[3])

            if size < self.min_size:
                continue

            cx = row[0] + row[2] / 2
            cy = row[1] + row[3] / 2

            best = None
            best_distance = None

            for key, track in self.tracks.items():

                distance = np.hypot(
                    cx - track["cx"],
                    cy - track["cy"]
                )

                if (
                    key not in used
                    and distance < max(
                        self.max_dist,
                        0.8 * track["size"]
                    )
                    and (
                        best_distance is None
                        or distance < best_distance
                    )
                ):
                    best = key
                    best_distance = distance

            if best is None:

                best = self.next_key
                self.next_key += 1

                self.tracks[best] = {
                    "hits": 0,
                    "pid": None
                }

            track = self.tracks[best]

            track.update(
                cx=cx,
                cy=cy,
                size=size,
                age=0,
                hits=track["hits"] + 1
            )

            used.add(best)

            if (
                track["pid"] is None
                and track["hits"] >= self.min_hits
            ):
                track["pid"] = self.next_id
                self.next_id += 1

            if track["pid"] is not None:

                faces.append({
                    "id": track["pid"],
                    "box": tuple(
                        int(v) for v in row[0:4]
                    ),
                    "landmarks": np.asarray(
                        row[4:14],
                        dtype=np.float64
                    ).reshape(5, 2)
                })

        for key in list(self.tracks):

            if key in used:
                continue

            track = self.tracks[key]
            track["age"] = track.get("age", 0) + 1

            if (
                track["pid"] is None
                or track["age"] > self.max_age
            ):
                del self.tracks[key]

        return faces


print("Face tracker ready.")


# ==============================
# YOLO26 OBJECT DETECTION
# ==============================

def detect_objects(frame):

    results = object_detector.predict(
        frame,
        imgsz=YOLO_IMAGE_SIZE,
        conf=YOLO_CONFIDENCE,
        verbose=False,
        device="cpu"
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            class_name = object_detector.names[class_id]

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            detections.append({
                "class": class_name,
                "confidence": confidence,
                "box": (x1, y1, x2, y2)
            })

    return detections


def draw_objects(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        name = detection["class"]
        confidence = detection["confidence"]

        color = (0, 165, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"{name}: {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )


print("YOLO26 detection functions ready.")


# ==============================
# INITIALIZE FACE AND ATTENTION
# ==============================

def initialize_attention(frame):

    height, width = frame.shape[:2]

    face_detector = cv2.FaceDetectorYN.create(
        FACE_MODEL,
        "",
        (width, height),
        0.5,
        0.3,
        5000
    )

    face_tracker = SimpleTracker()

    attention_estimator = AttentionEstimator(
        down_hold_frames=90
    )

    try:
        pitch_estimator = MediaPipePitch()
        print("MediaPipe pitch initialized.")

    except Exception as error:
        print("MediaPipe pitch unavailable:", error)
        pitch_estimator = None

    print("Face detection initialized.")

    return (
        face_detector,
        face_tracker,
        attention_estimator,
        pitch_estimator
    )


def process_attention(
    frame,
    face_detector,
    face_tracker,
    attention_estimator,
    pitch_estimator
):

    height, width = frame.shape[:2]

    _, raw_faces = face_detector.detect(frame)

    if raw_faces is None:
        raw_faces = []

    faces = face_tracker.update(raw_faces)

    if pitch_estimator is not None:

        for face in faces:

            try:
                face["mp_pitch"] = pitch_estimator.pitch(
                    frame,
                    face["box"]
                )

            except Exception:
                face["mp_pitch"] = None

    attention_results = attention_estimator.update(
        faces,
        (width, height)
    )

    for face in attention_results:

        x, y, w, h = face["box"]

        state = face["state"]

        color = {
            "attentive": (0, 255, 0),
            "looking away": (0, 165, 255),
            "head down": (0, 0, 255),
            "writing": (255, 165, 0),
            "unknown": (180, 180, 180)
        }.get(state, (180, 180, 180))

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        label = f"Student {face['id']}: {state}"

        cv2.putText(
            frame,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return attention_results


print("Attention processing functions ready.")


# ==============================
# MAIN WEBCAM PIPELINE
# ==============================

def main():

    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    ret, first_frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam.")
        cap.release()
        return

    face_detector, face_tracker, attention_estimator, pitch_estimator = (
        initialize_attention(first_frame)
    )

    hand_tracker = LiveHandTracker()

    hand_buffer = []
    latest_activity = "WAITING"
    activity_confidence = 0.0

    latest_objects = []

    frame_count = 0
    last_timestamp = 0
    last_yolo_frame = -YOLO_INTERVAL

    print("\nClassSense full pipeline started.")
    print("Press Q or ESC to stop.\n")

    try:

        with mp_vision.HandLandmarker.create_from_options(
            hand_options
        ) as hand_detector:

            while True:

                ret, frame = cap.read()

                if not ret:
                    print("Camera frame unavailable.")
                    break

                frame_count += 1

                height, width = frame.shape[:2]

                # ------------------------------
                # 1. TIMESTAMP
                # ------------------------------

                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    last_timestamp + 1
                )

                last_timestamp = timestamp_ms

                # ------------------------------
                # 2. FACE AND ATTENTION
                # ------------------------------

                attention_results = process_attention(
                    frame,
                    face_detector,
                    face_tracker,
                    attention_estimator,
                    pitch_estimator
                )

                attention_percentage = class_attention(
                    attention_results
                )

                # ------------------------------
                # 3. HAND DETECTION
                # ------------------------------

                hand_detections = detect_live_hands(
                    hand_detector,
                    frame,
                    timestamp_ms
                )

                assigned_hands = hand_tracker.update(
                    hand_detections
                )

                draw_live_hands(
                    frame,
                    assigned_hands
                )

                hand_buffer.append({
                    "timestamp": timestamp_ms,
                    "hands": assigned_hands
                })

                # ------------------------------
                # 4. ACTIVITY CLASSIFICATION
                # ------------------------------

                window_ms = int(WINDOW_SECONDS * 1000)

                while (
                    hand_buffer
                    and timestamp_ms - hand_buffer[0]["timestamp"] >= window_ms
                ):

                    window_frames = hand_buffer

                    features = extract_live_features(
                        window_frames
                    )

                    if features is not None:

                        X = pd.DataFrame(
                            [[features[column] for column in FEATURE_COLUMNS]],
                            columns=FEATURE_COLUMNS
                        )

                        prediction = activity_classifier.predict(X)[0]

                        probabilities = activity_classifier.predict_proba(X)[0]

                        activity_confidence = float(
                            np.max(probabilities)
                        )

                        latest_activity = str(prediction)

                    hand_buffer = []

                # ------------------------------
                # 5. YOLO26 OBJECT DETECTION
                # ------------------------------

                if (
                    frame_count - last_yolo_frame
                    >= YOLO_INTERVAL
                ):

                    latest_objects = detect_objects(frame)

                    last_yolo_frame = frame_count

                draw_objects(
                    frame,
                    latest_objects
                )

                # ------------------------------
                # 6. DASHBOARD OVERLAY
                # ------------------------------

                cv2.rectangle(
                    frame,
                    (10, 10),
                    (420, 115),
                    (25, 25, 25),
                    -1
                )

                attention_text = (
                    f"Attention: {attention_percentage}"
                )

                activity_text = (
                    f"Activity: {latest_activity} "
                    f"({activity_confidence:.2f})"
                )

                object_text = (
                    f"Objects detected: {len(latest_objects)}"
                )

                for index, text_line in enumerate([
                    "CLASSSENSE FULL PIPELINE",
                    attention_text,
                    activity_text,
                    object_text
                ]):

                    cv2.putText(
                        frame,
                        text_line,
                        (20, 35 + index * 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2
                    )

                cv2.imshow(
                    "ClassSense Full Pipeline",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

    except Exception as error:

        print("\nPIPELINE ERROR:", error)
        raise

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("\nClassSense pipeline stopped.")


if __name__ == "__main__":
    main()

