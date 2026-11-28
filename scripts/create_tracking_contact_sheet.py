
import cv2

video_path = "data/activity_features/hand_tracking_test.mp4"
output_path = "/tmp/classesense_tracking_check.jpg"

cap = cv2.VideoCapture(video_path)

frames = []

for seconds in [22, 24, 26, 28]:
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)

    success, frame = cap.read()

    if success:
        frame = cv2.resize(frame, (640, 360))

        cv2.putText(
            frame,
            f"{seconds}s",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        frames.append(frame)

cap.release()

if frames:
    contact_sheet = cv2.vconcat(frames)
    cv2.imwrite(output_path, contact_sheet)
    print("Saved:", output_path)
else:
    print("No frames extracted")
