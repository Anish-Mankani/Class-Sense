
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Paths
DATA_PATH = "data/activity_features/activity_features.csv"
MODEL_DIR = Path("models/activity_classifier")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate features, labels, and recording groups
X = df.drop(columns=["video", "window", "activity"])
y = df["activity"]
groups = df["video"]

# Split by recording, not individual windows
# Stratified split by recording
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_videos = set(groups.iloc[train_idx])
test_videos = set(groups.iloc[test_idx])

assert train_videos.isdisjoint(test_videos)

print("Training recordings:", len(train_videos))
print("Testing recordings:", len(test_videos))

print("\nTest recordings per activity:")
print(
    df.iloc[test_idx]
    .groupby("activity")["video"]
    .nunique()
)

# Verify recording separation
train_videos = set(groups.iloc[train_idx])
test_videos = set(groups.iloc[test_idx])

assert train_videos.isdisjoint(test_videos)

print("Training recordings:", len(train_videos))
print("Testing recordings:", len(test_videos))
print("Training windows:", len(X_train))
print("Testing windows:", len(X_test))

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Confusion matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels,
)

print("\nConfusion Matrix:")
print(pd.DataFrame(cm, index=labels, columns=labels))

# Save model and feature names
joblib.dump(
    {
        "model": model,
        "features": X.columns.tolist(),
        "classes": model.classes_.tolist(),
    },
    MODEL_DIR / "activity_model.joblib",
)

print("\nModel saved:", MODEL_DIR / "activity_model.joblib")
