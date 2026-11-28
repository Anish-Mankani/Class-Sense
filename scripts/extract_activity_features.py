
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- CONFIGURATION ----------------

DATASET_DIR = Path("data/writing_activity_dataset")
OUTPUT_DIR = Path("data/activity_features")

WINDOW_SECONDS = 1.0
MIN_HAND_FRAMES = 5

ACTIVITIES = [
    "WRITING",
    "PEN_PLAYING",
    "READING",
    "RESTING",
    "UNCERTAIN"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def movement_features(values, timestamps):
    """Calculate movement statistics from normalized coordinates."""

    values = np.asarray(values, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    if len(values) < 2:
        return {
            "mean_speed": 0.0,
            "std_speed": 0.0,
            "max_speed": 0.0,
            "movement_range": 0.0
        }

    differences = np.diff(values, axis=0)
    time_differences = np.diff(timestamps)

    valid = time_differences > 0

    if not np.any(valid):
        speeds = np.array([0.0])
    else:
        distances = np.linalg.norm(differences[valid], axis=1)
        speeds = distances / time_differences[valid]

    displacement = np.linalg.norm(
        values[-1] - values[0]
    )

    return {
        "mean_speed": float(np.mean(speeds)),
        "std_speed": float(np.std(speeds)),
        "max_speed": float(np.max(speeds)),
        "movement_range": float(displacement)
    }


def extract_window(rows, activity, video_name, window_number):

    # Prefer the hand with the most observations in this window.
    hands = {}

    for row in rows:
        hand_index = row["hand_index"]

        if hand_index == "":
            continue

        hands.setdefault(hand_index, []).append(row)

    if not hands:
        return None

    selected_rows = max(hands.values(), key=len)

    if len(selected_rows) < MIN_HAND_FRAMES:
        return None

    selected_rows.sort(key=lambda r: float(r["timestamp_ms"]))

    timestamps = np.array([
        float(r["timestamp_ms"]) / 1000
        for r in selected_rows
    ])

    features = {
        "video": video_name,
        "window": window_number,
        "activity": activity,
        "hand_frames": len(selected_rows),
        "hand_visibility": len(selected_rows) / len(rows)
    }

    landmarks = {
        "wrist": ["wrist_x", "wrist_y"],
        "index": ["index_tip_x", "index_tip_y"],
        "thumb": ["thumb_tip_x", "thumb_tip_y"]
    }

    for name, columns in landmarks.items():

        points = []

        for row in selected_rows:
            try:
                point = [
                    float(row[columns[0]]),
                    float(row[columns[1]])
                ]

                if all(math.isfinite(v) for v in point):
                    points.append(point)

            except (ValueError, TypeError):
                continue

        if len(points) < MIN_HAND_FRAMES:
            return None

        stats = movement_features(points, timestamps)

        for key, value in stats.items():
            features[f"{name}_{key}"] = value

        points = np.asarray(points)

        features[f"{name}_mean_x"] = float(np.mean(points[:, 0]))
        features[f"{name}_mean_y"] = float(np.mean(points[:, 1]))
        features[f"{name}_std_x"] = float(np.std(points[:, 0]))
        features[f"{name}_std_y"] = float(np.std(points[:, 1]))

    # Distance between index tip and thumb tip.
    index_points = np.array([
        [float(r["index_tip_x"]), float(r["index_tip_y"])]
        for r in selected_rows
    ])

    thumb_points = np.array([
        [float(r["thumb_tip_x"]), float(r["thumb_tip_y"])]
        for r in selected_rows
    ])

    grip_distances = np.linalg.norm(
        index_points - thumb_points,
        axis=1
    )

    features["mean_grip_distance"] = float(
        np.mean(grip_distances)
    )

    features["std_grip_distance"] = float(
        np.std(grip_distances)
    )

    return features


# ---------------- MAIN PROCESS ----------------

all_features = []

for activity in ACTIVITIES:

    folder = DATASET_DIR / activity

    if not folder.exists():
        continue

    print(f"\nProcessing {activity}")

    for csv_file in sorted(folder.glob("*.csv")):

        try:
            df = pd.read_csv(csv_file)

            if df.empty:
                print(f"Skipping empty CSV: {csv_file.name}")
                continue

            required = [
                "frame", "timestamp_ms", "activity",
                "hand_count", "hand_index",
                "wrist_x", "wrist_y",
                "index_tip_x", "index_tip_y",
                "thumb_tip_x", "thumb_tip_y"
            ]

            if not all(col in df.columns for col in required):
                print(f"Invalid CSV: {csv_file.name}")
                continue

            df = df.dropna(subset=["timestamp_ms"])

            df["timestamp_ms"] = pd.to_numeric(
                df["timestamp_ms"], errors="coerce"
            )

            df = df.dropna(subset=["timestamp_ms"])

            if df.empty:
                continue

            start_time = df["timestamp_ms"].min()

            df["window"] = (
                (df["timestamp_ms"] - start_time)
                / 1000
                / WINDOW_SECONDS
            ).astype(int)

            video_windows = 0

            for window_number, window_df in df.groupby("window"):

                rows = window_df.to_dict("records")

                features = extract_window(
                    rows,
                    activity,
                    csv_file.stem,
                    int(window_number)
                )

                if features is not None:
                    all_features.append(features)
                    video_windows += 1

            print(
                f"{csv_file.name}: "
                f"{video_windows} valid windows"
            )

        except Exception as error:
            print(f"Error processing {csv_file.name}: {error}")


# ---------------- SAVE RESULTS ----------------

if not all_features:
    raise RuntimeError("No features extracted. Check the dataset.")

result = pd.DataFrame(all_features)

output_path = OUTPUT_DIR / "activity_features.csv"

result.to_csv(output_path, index=False)

print("\n================================")
print("FEATURE EXTRACTION COMPLETED")
print("================================")

print("Total windows:", len(result))
print("\nWindows per activity:")
print(result["activity"].value_counts())

print("\nSaved:", output_path)
print("\nFeature columns:", len(result.columns))
