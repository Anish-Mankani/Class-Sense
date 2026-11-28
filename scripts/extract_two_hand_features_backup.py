
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import permutations

BASE_DIR = Path("data/writing_activity_dataset")
OUTPUT_DIR = Path("data/activity_features")
OUTPUT_FILE = OUTPUT_DIR / "activity_features_two_hand.csv"

ACTIVITIES = [
    "WRITING",
    "PEN_PLAYING",
    "READING",
    "RESTING",
    "UNCERTAIN"
]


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

        time_diff = np.diff(timestamps)

        valid = time_diff > 0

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


def track_hands(df):
    """
    Track two hands using wrist positions.

    A and B are spatially initialized identities,
    not anatomical left/right labels.
    """

    tracked_frames = []

    previous = [None, None]

    for frame, group in df.groupby("frame", sort=True):

        detections = []

        for _, row in group.iterrows():
            values = [
                row["wrist_x"],
                row["wrist_y"],
                row["index_tip_x"],
                row["index_tip_y"],
                row["thumb_tip_x"],
                row["thumb_tip_y"],
            ]

            if not np.isfinite(values).all():
                continue

            detections.append({
                "values": np.array(values, dtype=float),
                "timestamp": float(row["timestamp_ms"])
            })

        if not detections:
            continue

        # A maximum of two hands is expected.
        detections = detections[:2]

        assigned = [None, None]

        if len(detections) == 2:

            if previous[0] is None or previous[1] is None:
                # Initialize identities from horizontal position.
                detections.sort(
                    key=lambda d: d["values"][0]
                )
                assigned = detections

            else:
                # Choose the assignment with minimum total
                # wrist displacement.
                best_cost = float("inf")
                best_assignment = None

                for order in permutations(range(2)):
                    cost = 0.0

                    for hand_id, detection_id in enumerate(order):
                        current = detections[detection_id]["values"][:2]
                        old = previous[hand_id][:2]

                        cost += np.linalg.norm(current - old)

                    if cost < best_cost:
                        best_cost = cost
                        best_assignment = order

                assigned = [
                    detections[best_assignment[0]],
                    detections[best_assignment[1]]
                ]

        else:
            detection = detections[0]

            if previous[0] is None and previous[1] is None:
                assigned[0] = detection

            elif previous[0] is None:
                assigned[1] = detection

            elif previous[1] is None:
                assigned[0] = detection

            else:
                distances = [
                    np.linalg.norm(
                        detection["values"][:2] - previous[i][:2]
                    )
                    for i in range(2)
                ]

                assigned[int(np.argmin(distances))] = detection

        frame_result = {
            "frame": frame,
            "timestamp": float(
                group["timestamp_ms"].iloc[0]
            ),
            "hands": assigned
        }

        for hand_id, detection in enumerate(assigned):
            if detection is not None:
                previous[hand_id] = detection["values"]

        tracked_frames.append(frame_result)

    return tracked_frames


def extract_window_features(frames, video, activity, window):

    result = {
        "video": video,
        "window": window,
        "activity": activity,
    }

    timestamps = np.array([
        frame["timestamp"] for frame in frames
    ])

    total_frames = len(frames)

    hand_a = []
    hand_b = []
    grip_a = []
    grip_b = []

    two_hand_distances = []

    one_hand_frames = 0
    two_hand_frames = 0

    for frame in frames:

        a, b = frame["hands"]

        if a is not None:
            hand_a.append(a["values"])
            grip_a.append([
                a["values"][2],
                a["values"][3],
                a["values"][4],
                a["values"][5]
            ])

        if b is not None:
            hand_b.append(b["values"])
            grip_b.append([
                b["values"][2],
                b["values"][3],
                b["values"][4],
                b["values"][5]
            ])

        if a is not None and b is not None:
            two_hand_frames += 1

            distance = np.linalg.norm(
                a["values"][:2] - b["values"][:2]
            )

            two_hand_distances.append(distance)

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

    # Features for each tracked hand.
    for name, hand_data, grip_data in [
        ("hand_a", hand_a, grip_a),
        ("hand_b", hand_b, grip_b)
    ]:

        hand_data = np.asarray(hand_data, dtype=float)

        if len(hand_data):
            hand_timestamps = np.array([
                frame["timestamp"]
                for frame in frames
                if frame["hands"][
                    0 if name == "hand_a" else 1
                ] is not None
            ])

            points = hand_data[:, :2]

            features = movement_features(
                points,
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

        # Combined movement.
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

    # Coordination between both wrists.
    distances = np.asarray(two_hand_distances)

    if len(distances):
        result["wrist_distance_mean"] = distances.mean()
        result["wrist_distance_std"] = distances.std()
        result["wrist_distance_min"] = distances.min()
        result["wrist_distance_max"] = distances.max()

        result["wrist_distance_range"] = (
            distances.max() - distances.min()
        )

        result["wrist_distance_change"] = (
            np.abs(np.diff(distances)).mean()
            if len(distances) > 1 else 0.0
        )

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


def process_recording(file, activity):

    try:
        df = pd.read_csv(file)

        if df.empty:
            print("Skipped empty:", file.name)
            return []

        required = {
            "frame",
            "timestamp_ms",
            "hand_index",
            "wrist_x",
            "wrist_y",
            "index_tip_x",
            "index_tip_y",
            "thumb_tip_x",
            "thumb_tip_y",
        }

        if not required.issubset(df.columns):
            print("Skipped old schema:", file.name)
            return []

        df = df.dropna(subset=[
            "frame",
            "timestamp_ms",
            "wrist_x",
            "wrist_y"
        ])

        if df.empty:
            return []

        df = df.sort_values(
            ["frame", "hand_index"]
        )

        tracked = track_hands(df)

        if not tracked:
            return []

        start_time = min(
            frame["timestamp"] for frame in tracked
        )

        windows = {}

        for frame in tracked:
            window = int(
                (frame["timestamp"] - start_time) // 1000
            )

            windows.setdefault(window, []).append(frame)

        features = []

        for window, frames in sorted(windows.items()):

            if len(frames) < 3:
                continue

            features.append(
                extract_window_features(
                    frames,
                    file.stem,
                    activity,
                    window
                )
            )

        print(
            file.name,
            "| Windows:",
            len(features)
        )

        return features

    except Exception as error:
        print("ERROR:", file.name, error)
        return []


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_features = []
    recording_counts = {}

    for activity in ACTIVITIES:

        folder = BASE_DIR / activity

        files = sorted(folder.glob("*.csv"))

        recording_counts[activity] = 0

        print("\n==========", activity, "==========")

        for file in files:

            features = process_recording(
                file,
                activity
            )

            if features:
                recording_counts[activity] += 1
                all_features.extend(features)

    if not all_features:
        print("No features extracted.")
        return

    result = pd.DataFrame(all_features)

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== SUMMARY ==========")

    print("Total windows:", len(result))
    print("Total features:", len(result.columns) - 3)

    print("\nRecordings per activity:")
    for activity, count in recording_counts.items():
        print(activity, ":", count)

    print("\nWindows per activity:")
    print(result["activity"].value_counts())

    print("\nMissing values:", result.isna().sum().sum())

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
