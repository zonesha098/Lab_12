
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv("data/hour.csv")

print("Original dataset shape:", df.shape)

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ==========================================
# 2. DATA CLEANING
# ==========================================

df = df.drop_duplicates().copy()

print("\nRows after cleaning:", len(df))

# Create classification target
CUTOFF = 100

df["alert"] = (df["cnt"] >= CUTOFF).astype(int)

# Select input features
features = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed"
]

X = df[features]
y_reg = df["cnt"]
y_class = df["alert"]

print("\nSelected features:")
print(features)

print("\nRental statistics:")
print(y_reg.describe())

print("\nClassification counts:")
print(y_class.value_counts().sort_index())

# ==========================================
# 3. DATA INVESTIGATION
# ==========================================

print("\nAverage rentals by hour:")
print(df.groupby("hr")["cnt"].mean().round(2))

# Save hourly demand graph
os.makedirs("figures", exist_ok=True)

hourly_demand = df.groupby("hr")["cnt"].mean()

plt.figure(figsize=(10, 5))
hourly_demand.plot(kind="bar")
plt.title("Average Bicycle Rentals by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Rentals")
plt.tight_layout()
plt.savefig("figures/hourly_demand.png")
plt.close()

# Save classification distribution graph
plt.figure(figsize=(7, 5))
y_class.value_counts().sort_index().plot(kind="bar")
plt.title("Rental Alert Class Distribution")
plt.xlabel("Class (0 = Below 100, 1 = 100 or More)")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/class_distribution.png")
plt.close()

# ==========================================
# 4. CHRONOLOGICAL DATA SPLIT
# ==========================================

print("\n========== DATA SPLITTING ==========")

# First 60% for training, remaining 40% temporarily
X_train, X_remaining, y_reg_train, y_reg_remaining, y_class_train, y_class_remaining = train_test_split(
    X,
    y_reg,
    y_class,
    test_size=0.40,
    shuffle=False
)

# Divide remaining data equally into validation and test
X_val, X_test, y_reg_val, y_reg_test, y_class_val, y_class_test = train_test_split(
    X_remaining,
    y_reg_remaining,
    y_class_remaining,
    test_size=0.50,
    shuffle=False
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining class counts:")
print(y_class_train.value_counts().sort_index())

print("\nValidation class counts:")
print(y_class_val.value_counts().sort_index())

print("\nTesting class counts:")
print(y_class_test.value_counts().sort_index())

for name, labels in [
    ("Training", y_class_train),
    ("Validation", y_class_val),
    ("Testing", y_class_test)
]:
    if labels.nunique() != 2:
        raise ValueError(name + " data does not contain both classes.")

# ==========================================
# 5. REGRESSION MODEL
# ==========================================

print("\n========== REGRESSION ==========")

regression_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])

regression_model.fit(X_train, y_reg_train)

# Median baseline
median_prediction = y_reg_train.median()

baseline_mae = mean_absolute_error(
    y_reg_val,
    [median_prediction] * len(y_reg_val)
)

# Linear Regression validation
regression_predictions = regression_model.predict(X_val)

regression_mae = mean_absolute_error(
    y_reg_val,
    regression_predictions
)

print("Training median baseline MAE:", round(baseline_mae, 2))
print("Linear Regression validation MAE:", round(regression_mae, 2))

# ==========================================
# 6. CLASSIFICATION MODELS
# ==========================================

print("\n========== CLASSIFICATION ==========")

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=12,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Support Vector Machine": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])
}

results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_class_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_class_val, predictions)
    precision = precision_score(
        y_class_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_class_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_class_val, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

# ==========================================
# 7. MODEL COMPARISON
# ==========================================

print("\n========== MODEL COMPARISON ==========")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Recall",
    ascending=False
)

print(results_df.to_string(index=False))

# Select model with highest validation recall
best_model_name = results_df.iloc[0]["Model"]
best_classifier = models[best_model_name]

print("\nSelected classifier:", best_model_name)
print("Selection metric: Validation Recall")

# ==========================================
# 8. FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

# Regression test evaluation
regression_test_predictions = regression_model.predict(X_test)

test_mae = mean_absolute_error(
    y_reg_test,
    regression_test_predictions
)

print("Linear Regression Test MAE:", round(test_mae, 2))

# Classification test evaluation
test_predictions = best_classifier.predict(X_test)

print("\nSelected classifier:", best_model_name)

print(
    "Test Accuracy:",
    round(accuracy_score(y_class_test, test_predictions), 4)
)

print(
    "Test Precision:",
    round(precision_score(
        y_class_test, test_predictions, zero_division=0
    ), 4)
)

print(
    "Test Recall:",
    round(recall_score(
        y_class_test, test_predictions, zero_division=0
    ), 4)
)

print(
    "Test F1 Score:",
    round(f1_score(
        y_class_test, test_predictions, zero_division=0
    ), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_class_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_class_test,
    test_predictions,
    zero_division=0
))

# ==========================================
# 9. SAVE MODELS
# ==========================================

print("\n========== SAVING MODELS ==========")

os.makedirs("model", exist_ok=True)

saved_data = {
    "regression_model": regression_model,
    "classifier_model": best_classifier,
    "regression_model_name": "Linear Regression",
    "classifier_model_name": best_model_name,
    "features": features,
    "cutoff": CUTOFF,
    "units": "rental bikes per hour",
    "class_labels": {
        0: "Below 100 rentals",
        1: "100 or more rentals"
    },
    "validation_results": results_df.to_dict(orient="records"),
    "test_mae": test_mae
}

joblib.dump(saved_data, "model/models.joblib")

results_df.to_csv("model/classification_results.csv", index=False)

print("Models saved successfully!")
print("Location: model/models.joblib")
print("Classification results saved successfully.")

print("\n========== PROJECT TRAINING COMPLETE ==========")
