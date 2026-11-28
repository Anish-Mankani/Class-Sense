
import cv2
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera unavailable")
    exit()

print("Sit naturally and start writing.")
print("Screenshot will be saved automatically after 10 seconds.")

start_time = time.time()

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    elapsed = time.time() - start_time
    remaining = max(0, 10 - int(elapsed))

    cv2.putText(
        frame,
        f"Automatic screenshot in: {remaining}s",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Write naturally - keep both hands visible",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.imshow("ClassSense Camera Test", frame)

    if elapsed >= 10:
        cv2.imwrite("data/activity_camera_test.jpg", frame)
        print("Screenshot saved: data/activity_camera_test.jpg")
        break

    cv2.waitKey(1)

cap.release()
cv2.destroyAllWindows()
