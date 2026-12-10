"""
Model Training & Leakage-Free Hold-Out Evaluation Script (CRISP-DM Phase 4-5)
Access Number: B35465 | Random Seed: 42
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
ACCESS_NOS = "B35465"

def train_and_evaluate():
    df = pd.read_csv(f"{ACCESS_NOS}_hybrid_features.csv")
    train_idx = np.load(f"{ACCESS_NOS}_train_idx.npy")
    test_idx = np.load(f"{ACCESS_NOS}_test_idx.npy")

    top_methods = ["Modelled Estimates", "Survey", "Literature Review", "Controlled Experiment", "Case Study"]
    df["method_clean"] = df["method_data_collection"].where(df["method_data_collection"].isin(top_methods), "Other_Method")
    top_activities = df["activity"].value_counts().nlargest(12).index
    df["activity_clean"] = df["activity"].where(df["activity"].isin(top_activities), "Other_Activity")

    cat_cols = ["commodity_group", "food_supply_stage", "activity_clean", "country", "method_clean"]
    num_cols = [
        "is_post_harvest_stage", "is_uganda", "year_centered",
        "nmf_topic_0", "nmf_topic_1", "nmf_topic_2", "nmf_topic_3", "nmf_topic_4",
        "risk_mentions", "solution_mentions", "net_solution_index"
    ]

    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols)
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(
            n_estimators=150, max_depth=10, min_samples_split=20,
            min_samples_leaf=3, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
        ))
    ])
    model.fit(train_df[cat_cols + num_cols], train_df["loss_percentage"])
    preds = np.clip(model.predict(test_df[cat_cols + num_cols]), 0.01, 100.0)

    rmse = root_mean_squared_error(test_df["loss_percentage"], preds)
    mae = mean_absolute_error(test_df["loss_percentage"], preds)
    r2 = r2_score(test_df["loss_percentage"], preds)
    print(f"Hybrid Multimodal RF (seed={RANDOM_SEED}) -> Hold-Out RMSE: {rmse:.4f}% | MAE: {mae:.4f}% | R2: {r2:.4f}")
    joblib.dump(model, f"{ACCESS_NOS}_recommended_model.pkl")

if __name__ == "__main__":
    train_and_evaluate()