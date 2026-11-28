
import sys
import cv2
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cv_modules.phone_detection import PhoneDetector

# Configuration
MODEL_PATH = "yolo26n_3class_best.pt"
OUTPUT_DIR = ROOT / "data" / "phone_pen_samples"

DURATION = 15
SAVE_INTERVAL = 0.5
CAMERA_INDEX = 0

ACTIVITIES = [
    ("phone_vertical", "Hold your phone vertically"),
    ("phone_horizontal", "Hold your phone horizontally"),
    ("phone_partial", "Hold your phone partially covered"),
    ("pen_vertical", "Hold your pen vertically"),
    ("pen_horizontal", "Hold your pen horizontally"),
    ("pen_air", "Move your pen in the air"),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detector = PhoneDetector(
        model_name=MODEL_PATH,
        min_confidence=0.25,
        image_size=640
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    csv_path = OUTPUT_DIR / "detection_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "activity",
            "image",
            "phone_count",
            "max_confidence"
        ])

        
    try:
        for activity, instruction in ACTIVITIES:

            activity_dir = OUTPUT_DIR / activity
            activity_dir.mkdir(parents=True, exist_ok=True)

            input(
                f"\nPrepare: {instruction}\n"
                "Press ENTER when ready..."
            )

            print(f"\nStarting {activity} in 3 seconds...")
            time.sleep(3)

            start_time = time.time()
            last_save = 0
            frame_number = 0

            while time.time() - start_time < DURATION:

                success, frame = cap.read()

                if not success:
                    print("Camera frame unavailable.")
                    break

                frame = cv2.flip(frame, 1)
                phones = detector.detect(frame)

                max_confidence = max(
                    [p["score"] for p in phones],
                    default=0
                )

                display = frame.copy()

                for phone in phones:
                    x, y, w, h = map(int, phone["box"])
                    confidence = phone["score"]

                    cv2.rectangle(
                        display,
                        (x, y),
                        (x + w, y + h),
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        display,
                        f"Phone {confidence:.2f}",
                        (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                remaining = max(
                    0,
                    int(DURATION - (time.time() - start_time))
                )

                cv2.putText(
                    display,
                    f"{activity} | {remaining}s",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("Phone and Pen Data Collection", display)

                now = time.time()

                if now - last_save >= SAVE_INTERVAL:
                    filename = f"{activity}_{frame_number:04d}.jpg"
                    image_path = activity_dir / filename

                    cv2.imwrite(str(image_path), frame)

                    writer.writerow([
                        activity,
                        filename,
                        len(phones),
                        round(max_confidence, 4)
                    ])

                    file.flush()

                    frame_number += 1
                    last_save = now

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Collection stopped by user.")
                    return

            print(
                f"Completed {activity}: "
                f"{frame_number} images saved."
            )

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nCollection completed!")
    print(f"Images: {OUTPUT_DIR}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
