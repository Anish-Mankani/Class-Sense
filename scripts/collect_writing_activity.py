
import cv2
import mediapipe as mp
import csv
import time
from pathlib import Path
from datetime import datetime

# ---------------- CONFIGURATION ----------------

CAMERA_ID = 0
CLIP_SECONDS = 30
CLIPS_PER_ACTIVITY = 10
FPS = 20

OUTPUT_DIR = Path("data/writing_activity_dataset")
MODEL_PATH = "cv_modules/models/hand_landmarker.task"

ACTIVITIES = [
    "WRITING",
    "PEN_PLAYING",
    "READING",
    "RESTING",
    "UNCERTAIN"
]

# ------------------------------------------------

for activity in ACTIVITIES:
    (OUTPUT_DIR / activity).mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(CAMERA_ID)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

mp_vision = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions

options = mp_vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

last_timestamp_ms = -1

try:
    with mp_vision.HandLandmarker.create_from_options(options) as detector:

        for activity in ACTIVITIES:

            print(f"\n{'=' * 45}")
            print(f"ACTIVITY: {activity}")
            print(f"Record {CLIPS_PER_ACTIVITY} clips.")
            print(f"{'=' * 45}")

            for clip_number in range(1, CLIPS_PER_ACTIVITY + 1):

                print(f"\n{activity} | Clip {clip_number}/{CLIPS_PER_ACTIVITY}")
                input("Prepare yourself, then press ENTER to start...")

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                folder = OUTPUT_DIR / activity

                video_path = folder / f"{timestamp}.mp4"
                csv_path = folder / f"{timestamp}.csv"

                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    FPS,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Could not create video file")

                columns = [
                    "frame",
                    "timestamp_ms",
                    "activity",
                    "hand_count",
                    "hand_index",
                    "handedness",
                    "wrist_x",
                    "wrist_y",
                    "index_tip_x",
                    "index_tip_y",
                    "thumb_tip_x",
                    "thumb_tip_y"
                ]

                frame_number = 0
                start_time = time.monotonic()

                with open(csv_path, "w", newline="") as file:

                    csv_writer = csv.DictWriter(file, fieldnames=columns)
                    csv_writer.writeheader()

                    # Countdown
                    for remaining in [3, 2, 1]:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        frame = cv2.flip(frame, 1)

                        cv2.putText(
                            frame,
                            f"Starting in {remaining}",
                            (40, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.5,
                            (0, 255, 0),
                            3
                        )

                        cv2.imshow("ClassSense Data Collection", frame)
                        cv2.waitKey(1000)

                    start_time = time.monotonic()

                    while time.monotonic() - start_time < CLIP_SECONDS:

                        ret, frame = cap.read()
                        if not ret:
                            break

                        frame = cv2.flip(frame, 1)

                        timestamp_ms = max(
                            time.monotonic_ns() // 1_000_000,
                            last_timestamp_ms + 1
                        )
                        last_timestamp_ms = timestamp_ms

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )

                        result = detector.detect_for_video(
                            mp_image,
                            timestamp_ms
                        )

                        hand_count = len(result.hand_landmarks)

                        # Save clean video frame before drawing landmarks
                        writer.write(frame)

                        display = frame.copy()

                        cv2.putText(
                            display,
                            f"{activity} | Clip {clip_number} | "
                            f"{int(time.monotonic() - start_time)}s",
                            (25, 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

                        if hand_count == 0:
                            csv_writer.writerow({
                                "frame": frame_number,
                                "timestamp_ms": timestamp_ms,
                                "activity": activity,
                                "hand_count": 0
                            })

                        for hand_index, landmarks in enumerate(
                            result.hand_landmarks
                        ):

                            handedness = "UNKNOWN"

                            if result.handedness[hand_index]:
                                handedness = (
                                    result.handedness[hand_index][0].category_name
                                )

                            wrist = landmarks[0]
                            thumb = landmarks[4]
                            index_tip = landmarks[8]

                            csv_writer.writerow({
                                "frame": frame_number,
                                "timestamp_ms": timestamp_ms,
                                "activity": activity,
                                "hand_count": hand_count,
                                "hand_index": hand_index,
                                "handedness": handedness,
                                "wrist_x": wrist.x,
                                "wrist_y": wrist.y,
                                "index_tip_x": index_tip.x,
                                "index_tip_y": index_tip.y,
                                "thumb_tip_x": thumb.x,
                                "thumb_tip_y": thumb.y
                            })

                            for landmark_id in [0, 4, 8]:
                                point = landmarks[landmark_id]

                                x = int(point.x * width)
                                y = int(point.y * height)

                                cv2.circle(
                                    display,
                                    (x, y),
                                    5,
                                    (0, 255, 0),
                                    -1
                                )

                        elapsed = time.monotonic() - start_time
                        remaining = max(0, int(CLIP_SECONDS - elapsed))

                        cv2.putText(
                            display,
                            f"Remaining: {remaining}s",
                            (25, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )

                        cv2.imshow("ClassSense Data Collection", display)

                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            raise KeyboardInterrupt

                        frame_number += 1

                writer.release()

                print(f"Saved video: {video_path}")
                print(f"Saved CSV:   {csv_path}")
                print(f"Frames: {frame_number}")

        print("\nDATASET COLLECTION COMPLETED!")

except KeyboardInterrupt:
    print("\nCollection stopped by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
