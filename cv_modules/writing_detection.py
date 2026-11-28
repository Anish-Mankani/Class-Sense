
import cv2
import mediapipe as mp
import time
from pathlib import Path
from collections import defaultdict

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "activity_samples"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# Each activity: name, instruction, filename
ACTIVITIES = [
    ("RESTING", "Keep both hands still on the notebook", "resting.jpg"),
    ("WRITING", "Write normally with your pen", "writing.jpg"),
    ("PEN PLAYING", "Move your pen in the air without writing", "pen_playing.jpg")
]

PREPARATION_SECONDS = 5
TEST_SECONDS = 10


def main():

    if not MODEL_PATH.exists():
        print("Hand model missing:", MODEL_PATH)
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera could not open")
        return

    previous_points = {}
    activity_index = 0
    phase_start = time.monotonic()
    samples = defaultdict(list)
    start_time = time.monotonic()

    try:
        with HandLandmarker.create_from_options(options) as detector:

            while activity_index < len(ACTIVITIES):

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int((time.monotonic() - start_time) * 1000)
                result = detector.detect_for_video(mp_image, timestamp)

                activity, instruction, filename = ACTIVITIES[activity_index]

                elapsed = time.monotonic() - phase_start
                remaining = max(0, TEST_SECONDS - int(elapsed - PREPARATION_SECONDS))

                active_hands = set()
                current_movements = {}

                if result.hand_landmarks:

                    for i, hand in enumerate(result.hand_landmarks):

                        name = result.handedness[i][0].category_name
                        active_hands.add(name)

                        selected = [hand[0], hand[8], hand[4]]
                        points = [(p.x, p.y) for p in selected]

                        movement = 0.0

                        if name in previous_points:
                            movement = sum(
                                ((a[0] - b[0]) ** 2 +
                                 (a[1] - b[1]) ** 2) ** 0.5
                                for a, b in zip(points, previous_points[name])
                            ) / len(points)

                        previous_points[name] = points
                        current_movements[name] = movement

                        for landmark in hand:
                            x = int(landmark.x * frame.shape[1])
                            y = int(landmark.y * frame.shape[0])
                            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

                        if elapsed >= PREPARATION_SECONDS:
                            samples[name].append(movement)

                for name in list(previous_points):
                    if name not in active_hands:
                        previous_points.pop(name)

                cv2.putText(
                    frame, activity, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2
                )

                cv2.putText(
                    frame, instruction, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2
                )

                if elapsed < PREPARATION_SECONDS:
                    countdown = PREPARATION_SECONDS - int(elapsed)
                    message = f"GET READY: {countdown}s"
                else:
                    message = f"TEST IN PROGRESS: {remaining}s"

                cv2.putText(
                    frame, message, (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2
                )

                for index, name in enumerate(["Left", "Right"]):
                    movement = current_movements.get(name, 0.0)
                    cv2.putText(
                        frame,
                        f"{name} hand movement: {movement:.5f}",
                        (20, 165 + index * 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2
                    )

                cv2.imshow("ClassSense - Activity Data Collection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Test stopped by user.")
                    break

                if elapsed >= PREPARATION_SECONDS + TEST_SECONDS:

                    averages = {
                        name: sum(values) / len(values)
                        for name, values in samples.items()
                        if values
                    }

                    summary = " | ".join(
                        f"{name}: {value:.5f}"
                        for name, value in averages.items()
                    )

                    cv2.putText(
                        frame, "CAPTURED: " + activity,
                        (20, frame.shape[0] - 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )

                    output_path = OUTPUT_DIR / filename
                    cv2.imwrite(str(output_path), frame)

                    print(f"\n{activity} screenshot: {output_path}")
                    print("Average movement:", summary or "No hand samples")

                    activity_index += 1
                    phase_start = time.monotonic()
                    samples = defaultdict(list)
                    previous_points = {}

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if activity_index == len(ACTIVITIES):
        print("\nAll three activities captured successfully!")
        print("Saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
