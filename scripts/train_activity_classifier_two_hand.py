
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

DATA_FILE = Path(
    "data/activity_features/activity_features_two_hand.csv"
)

MODEL_DIR = Path("models/activity_classifier")

MODEL_FILE = MODEL_DIR / "activity_model_two_hand.joblib"

# Load dataset
df = pd.read_csv(DATA_FILE)

X = df.drop(columns=["video", "window", "activity"])
y = df["activity"]
groups = df["video"]

print("Dataset shape:", df.shape)
print("Features:", len(X.columns))
print("\nActivity distribution:")
print(y.value_counts())

# Same grouped cross-validation strategy
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    cv.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

print("\nTraining windows:", len(X_train))
print("Testing windows:", len(X_test))

print("Training recordings:", train_groups.nunique())
print("Testing recordings:", test_groups.nunique())

print("\nTest recordings:")
for activity in sorted(y_test.unique()):
    recordings = sorted(
        groups.iloc[test_idx][
            y.iloc[test_idx] == activity
        ].unique()
    )

    print(activity, ":", recordings)

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n========== TWO-HAND MODEL RESULTS ==========")

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

labels = sorted(y.unique())

print("\nConfusion matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=labels
))

print("\nFeature importance:")
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(importance.head(15))

# Save separate model bundle
MODEL_DIR.mkdir(parents=True, exist_ok=True)

bundle = {
    "model": model,
    "features": list(X.columns),
    "classes": list(model.classes_),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "test_recordings": sorted(test_groups.unique())
}

joblib.dump(bundle, MODEL_FILE)

print("\nSaved model:", MODEL_FILE)
