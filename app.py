import os, random, numpy as np, pandas as pd, mlflow, mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# ================= CONFIG =================
DATA_PATH = "retail_black_friday.csv"
TARGET = "purchase_amount"
HIGH_CARDINALITY_LIMIT = 50
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE); random.seed(RANDOM_STATE)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("RegressionA1")

# ================= LOAD =================
df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET])
LEAK_COLS = ["final_price", "quantity", "discount_value", "price/unit"]  # algebraically determine the target -> drop
X = df.drop(columns=[TARGET] + [c for c in LEAK_COLS if c in df.columns])
y = df[TARGET].astype(float)

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X.select_dtypes(exclude=np.number).columns if X[c].nunique() <= HIGH_CARDINALITY_LIMIT]

def preprocessor():
    steps = []
    if num_cols:
        steps.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        steps.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                        ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    return ColumnTransformer(steps)

# ================= SPLIT 80:20 =================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

# ================= MODELS =================
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE, n_jobs=-1),
}

def metrics(y_true, pred):
    return {
        "MAPE": mean_absolute_percentage_error(y_true, pred),
        "R2": r2_score(y_true, pred),
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
    }

results, pipes = {}, {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor()), ("model", model)])
    pipe.fit(X_train, y_train)
    train_pred, test_pred = pipe.predict(X_train), pipe.predict(X_test)
    results[name] = {"train": metrics(y_train, train_pred), "test": metrics(y_test, test_pred)}
    pipes[name] = pipe
    print(f"\n{name}")
    print("  Train:", {k: round(v, 4) for k, v in results[name]["train"].items()})
    print("  Test :", {k: round(v, 4) for k, v in results[name]["test"].items()})

# ================= BEST MODEL (highest test R2) =================
best_name = max(results, key=lambda n: results[n]["test"]["R2"])
best_pipe = pipes[best_name]
print(f"\nBest model: {best_name}")

# ================= 5-FOLD CV ON BEST MODEL =================
cv_scores = cross_val_score(best_pipe, X_train, y_train, cv=5, scoring="r2")
print(f"5-Fold CV R2 ({best_name}): mean={cv_scores.mean():.4f}, std={cv_scores.std():.4f}, scores={np.round(cv_scores,4)}")

# ================= PREDICTIONS OUTPUT =================
out = X_test.copy()
out["actual_purchase_amount"] = y_test.values
out["predicted_purchase_amount"] = best_pipe.predict(X_test)
out.to_csv("predictions_with_actuals.csv", index=False)
print("\nSaved predictions_with_actuals.csv")

# ================= MLFLOW LOG =================
with mlflow.start_run(run_name=f"Best_{best_name}"):
    mlflow.log_param("model", best_name)
    for split in ["train", "test"]:
        mlflow.log_metrics({f"{split}_{k}": v for k, v in results[best_name][split].items()})
    mlflow.log_metric("cv_r2_mean", cv_scores.mean())
    mlflow.log_metric("cv_r2_std", cv_scores.std())
    mlflow.sklearn.log_model(best_pipe, name="model", serialization_format="cloudpickle", input_example=X_train.iloc[:5])

print("\nDone.")
