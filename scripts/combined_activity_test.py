import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2
import mediapipe as mp
import time
import csv
from pathlib import Path
from collections import defaultdict

from cv_modules.phone_detection import PhoneDetector, draw_phones
from cv_modules.face_detection_yunet import YuNetFaceDetector


# Paths
ROOT = Path(__file__).resolve().parent.parent
HAND_MODEL = ROOT / "cv_modules/models/hand_landmarker.task"
OUTPUT_DIR = ROOT / "data/combined_activity_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Use your trained 3-class model.
PHONE_MODEL = "yolo26n_3class_best.pt"

# Test settings
PREPARATION_SECONDS = 5
TEST_SECONDS = 10

ACTIVITIES = [
    ("RESTING", "Keep hands still on notebook"),
    ("WRITING", "Write normally with your pen"),
    ("PEN_PLAYING", "Move pen in air without writing"),
    ("PHONE_USAGE", "Use your mobile phone normally"),
]

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)


def main():

    if not HAND_MODEL.exists():
        print("Hand model missing:", HAND_MODEL)
        return

    print("Loading phone detector...")
    phone_detector = PhoneDetector(model_name=PHONE_MODEL)

    print("Loading face detector...")
    face_detector = YuNetFaceDetector()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera unavailable")
        return

    csv_path = OUTPUT_DIR / "measurements.csv"

    previous_points = {}
    activity_index = 0
    phase_start = time.monotonic()
    start_time = time.monotonic()

    activity_data = defaultdict(list)

    try:
        with HandLandmarker.create_from_options(options) as hand_detector, \
             open(csv_path, "w", newline="") as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "activity",
                "time",
                "face_count",
                "phone_count",
                "hand_count",
                "left_movement",
                "right_movement"
            ])

            while activity_index < len(ACTIVITIES):

                success, frame = cap.read()
                if not success:
                    break

                # Mirror camera image.
                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )

                hand_result = hand_detector.detect_for_video(
                    mp_image, timestamp
                )

                faces = face_detector.detect(frame)
                phones = phone_detector.detect(frame)

                activity, instruction = ACTIVITIES[activity_index]

                elapsed = time.monotonic() - phase_start

                left_movement = 0.0
                right_movement = 0.0
                active_hands = set()

                # Hand tracking
                if hand_result.hand_landmarks:

                    for i, hand in enumerate(hand_result.hand_landmarks):

                        # Correct labels for the mirrored camera.
                        name = hand_result.handedness[i][0].category_name
                        name = "Right" if name == "Left" else "Left"

                        active_hands.add(name)

                        selected = [hand[0], hand[8], hand[4]]
                        points = [(p.x, p.y) for p in selected]

                        movement = 0.0

                        if name in previous_points:
                            movement = sum(
                                ((a[0] - b[0]) ** 2 +
                                 (a[1] - b[1]) ** 2) ** 0.5
                                for a, b in zip(
                                    points, previous_points[name]
                                )
                            ) / len(points)

                        previous_points[name] = points

                        if name == "Left":
                            left_movement = movement
                        else:
                            right_movement = movement

                        for landmark in hand:
                            x = int(landmark.x * frame.shape[1])
                            y = int(landmark.y * frame.shape[0])
                            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

                for name in list(previous_points):
                    if name not in active_hands:
                        previous_points.pop(name)

                # Face boxes
                for face in faces:
                    x, y, w, h = face["box"]
                    cv2.rectangle(
                        frame, (x, y), (x + w, y + h),
                        (255, 0, 0), 2
                    )
                    cv2.putText(
                        frame, f"Face {face['score']:.2f}",
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 0), 2
                    )

                # Phone boxes
                draw_phones(frame, phones)

                # Display information
                info = [
                    f"ACTIVITY: {activity}",
                    instruction,
                    f"Face count: {len(faces)}",
                    f"Phone count: {len(phones)}",
                    f"Hands: {len(active_hands)}",
                    f"Left movement: {left_movement:.5f}",
                    f"Right movement: {right_movement:.5f}"
                ]

                for i, line in enumerate(info):
                    cv2.putText(
                        frame, line, (20, 35 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2
                    )

                if elapsed < PREPARATION_SECONDS:
                    countdown = PREPARATION_SECONDS - int(elapsed)
                    status = f"GET READY: {countdown}s"
                else:
                    remaining = max(
                        0,
                        TEST_SECONDS - int(elapsed - PREPARATION_SECONDS)
                    )
                    status = f"TEST: {remaining}s"

                    row = [
                        activity,
                        round(elapsed - PREPARATION_SECONDS, 2),
                        len(faces),
                        len(phones),
                        len(active_hands),
                        round(left_movement, 6),
                        round(right_movement, 6)
                    ]

                    writer.writerow(row)
                    activity_data[activity].append(row)

                cv2.putText(
                    frame, status, (20, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

                cv2.imshow("ClassSense - Combined Detection Test", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Test stopped.")
                    break

                if elapsed >= PREPARATION_SECONDS + TEST_SECONDS:

                    screenshot = OUTPUT_DIR / f"{activity.lower()}.jpg"
                    cv2.imwrite(str(screenshot), frame)

                    print(f"\nCompleted: {activity}")
                    print("Face detections:", sum(
                        r[2] for r in activity_data[activity]
                    ))
                    print("Phone detections:", sum(
                        r[3] for r in activity_data[activity]
                    ))

                    activity_index += 1
                    phase_start = time.monotonic()
                    previous_points.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nExperiment finished.")
    print("CSV:", csv_path)
    print("Results folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
