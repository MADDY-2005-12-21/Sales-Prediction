"""Train, compare and save sales regression models."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sales_data.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

NUMERIC = ["store_id", "price", "discount_pct", "promotion", "marketing_spend",
           "holiday", "temperature_c", "month", "day_of_week"]
CATEGORICAL = ["product_category"]
TARGET = "sales"

CYAN, PURPLE, PINK, BG = "#00f0ff", "#b026ff", "#ff2bd6", "#0b0b1a"


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = df.dropna(subset=[TARGET]).drop_duplicates()
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    return df


def preprocessor() -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#444")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color(CYAN)


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df = load()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Rows: {len(df)} | train: {len(X_tr)} | test: {len(X_te)}")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)])
        cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2").mean()
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        results[name] = {
            "MAE": float(mean_absolute_error(y_te, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
            "R2": float(r2_score(y_te, pred)),
            "CV_R2": float(cv_r2),
        }
        fitted[name] = pipe
        print(f"{name:18s} MAE={results[name]['MAE']:.2f} RMSE={results[name]['RMSE']:.2f} "
              f"R2={results[name]['R2']:.3f} CV_R2={cv_r2:.3f}")

    best = min(results, key=lambda k: results[k]["RMSE"])
    best_pipe = fitted[best]
    print(f"\nBest model (lowest RMSE): {best}")

    joblib.dump(best_pipe, MODELS / "best_model.joblib")
    meta = {"best_model": best, "metrics": results, "n_rows": int(len(df)),
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "categories": sorted(df["product_category"].unique().tolist())}
    (REPORTS / "metrics.json").write_text(json.dumps(meta, indent=2))

    # --- plots ---
    pred = best_pipe.predict(X_te)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
    ax.scatter(y_te, pred, s=8, alpha=.5, color=CYAN)
    lim = [0, max(y_te.max(), pred.max())]
    ax.plot(lim, lim, color=PINK, lw=1.5)
    ax.set(xlabel="Actual sales", ylabel="Predicted sales", title=f"Actual vs Predicted ({best})")
    style(ax)
    fig.tight_layout(); fig.savefig(REPORTS / "actual_vs_predicted.png", dpi=130, facecolor=BG); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    names = list(results)
    ax.bar(names, [results[n]["R2"] for n in names], color=[CYAN, PURPLE, PINK, CYAN])
    ax.set(ylabel="R2 (test)", title="Model comparison")
    ax.tick_params(axis="x", rotation=15)
    style(ax)
    fig.tight_layout(); fig.savefig(REPORTS / "model_comparison.png", dpi=130, facecolor=BG); plt.close(fig)

    imp = permutation_importance(best_pipe, X_te, y_te, n_repeats=5, random_state=42, scoring="r2")
    order = np.argsort(imp.importances_mean)
    feats = np.array(NUMERIC + CATEGORICAL)
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
    ax.barh(feats[order], imp.importances_mean[order], color=PURPLE)
    ax.set(xlabel="Drop in R2 when shuffled", title="Permutation feature importance")
    style(ax)
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=130, facecolor=BG); plt.close(fig)
    print("Saved model, metrics.json and plots.")


if __name__ == "__main__":
    main()
