
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv(
    "data/activity_features/activity_features.csv"
)

# All numerical features
all_features = df.drop(
    columns=["video", "window", "activity"]
).columns.tolist()

# Remove average coordinate features
position_features = [
    col for col in all_features
    if col.endswith("_mean_x")
    or col.endswith("_mean_y")
]

movement_features = [
    col for col in all_features
    if col not in position_features
]

y = df["activity"]
groups = df["video"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, y, groups=groups)
)

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

feature_sets = {
    "ALL FEATURES": all_features,
    "MOVEMENT + GRIP + VISIBILITY": movement_features,
}

for name, features in feature_sets.items():

    X_train = df.iloc[train_idx][features]
    X_test = df.iloc[test_idx][features]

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

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print(f"\n{name}")
    print("Features:", len(features))
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
