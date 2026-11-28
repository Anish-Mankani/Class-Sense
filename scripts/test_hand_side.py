
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "cv_modules/models/hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera unavailable")
    exit()

print("Raise ONLY your physical RIGHT hand.")
print("Press Q to quit.")

import time
start_time = time.monotonic()

try:
    with HandLandmarker.create_from_options(options) as detector:

        while True:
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

            if result.hand_landmarks:
                for i, hand in enumerate(result.hand_landmarks):

                    label = result.handedness[i][0].category_name
                    confidence = result.handedness[i][0].score

                    cv2.putText(
                        frame,
                        f"{label} ({confidence:.2f})",
                        (20, 50 + i * 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    for point in hand:
                        x = int(point.x * frame.shape[1])
                        y = int(point.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            cv2.imshow("ClassSense - Hand Side Verification", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
