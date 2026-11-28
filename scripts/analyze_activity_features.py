
import joblib
import pandas as pd

model_path = "models/activity_classifier/activity_model.joblib"

saved = joblib.load(model_path)

model = saved["model"]
features = saved["features"]

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 15 Important Features:\n")
print(importance.head(15).to_string(index=False))

print("\nAll Feature Importances:\n")
print(importance.to_string(index=False))
