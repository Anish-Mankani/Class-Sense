
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

VIDEO_PATH = Path(
    "data/writing_activity_dataset/WRITING/20261127_014858_558787.mp4"
)

MODEL_PATH = "cv_modules/models/hand_landmarker.task"

OUTPUT_PATH = Path("data/activity_features/hand_tracking_test.mp4")

mp_vision = mp.tasks.vision

options = mp_vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

previous = [None, None]
previous_time = [None, None]

frame_number = 0
timestamp_ms = -1

counts = {
    "zero": 0,
    "one": 0,
    "two": 0
}

try:
    with mp_vision.HandLandmarker.create_from_options(options) as detector:

        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp_ms += max(1, int(1000 / fps))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            detections = []

            for hand_id, landmarks in enumerate(result.hand_landmarks):
                wrist = landmarks[0]
                thumb = landmarks[4]
                index = landmarks[8]

                values = np.array([
                    wrist.x,
                    wrist.y
                ])

                detections.append({
                    "wrist": values,
                    "landmarks": landmarks
                })

            detections.sort(
                key=lambda d: d["wrist"][0]
            )

            assigned = [None, None]

            if len(detections) == 2:
                assigned = detections

            elif len(detections) == 1:
                if previous[0] is not None and previous[1] is not None:
                    distances = [
                        np.linalg.norm(detections[0]["wrist"] - previous[i])
                        for i in range(2)
                    ]

                    assigned[int(np.argmin(distances))] = detections[0]
                elif previous[0] is not None:
                    assigned[0] = detections[0]
                elif previous[1] is not None:
                    assigned[1] = detections[0]
                else:
                    assigned[0] = detections[0]

            if len(detections) == 0:
                counts["zero"] += 1
            elif len(detections) == 1:
                counts["one"] += 1
            else:
                counts["two"] += 1

            for hand_id, detection in enumerate(assigned):

                if detection is None:
                    continue

                landmarks = detection["landmarks"]
                wrist = detection["wrist"]

                speed = 0.0

                if previous[hand_id] is not None:
                    dt = (
                        timestamp_ms - previous_time[hand_id]
                    ) / 1000.0

                    if 0 < dt <= 0.100:
                        speed = (
                            np.linalg.norm(wrist - previous[hand_id]) / dt
                        )

                previous[hand_id] = wrist.copy()
                previous_time[hand_id] = timestamp_ms

                color = (0, 255, 0) if hand_id == 0 else (255, 100, 0)

                for landmark_id in [0, 4, 8]:
                    point = landmarks[landmark_id]

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        6,
                        color,
                        -1
                    )

                x = int(wrist[0] * width)
                y = int(wrist[1] * height)

                label = "A" if hand_id == 0 else "B"

                cv2.putText(
                    frame,
                    f"{label} | Speed: {speed:.3f}",
                    (x + 10, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

            cv2.putText(
                frame,
                f"Frame: {frame_number} | Detected: {len(detections)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            writer.write(frame)

            cv2.imshow("ClassSense Hand Tracking Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_number += 1

finally:
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

print("\n========== TRACKING SUMMARY ==========")
print("Frames processed:", frame_number)
print("Zero hands:", counts["zero"])
print("One hand:", counts["one"])
print("Two hands:", counts["two"])
print("Annotated video:", OUTPUT_PATH)
