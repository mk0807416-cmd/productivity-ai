"""Safe, local auto-retraining for Productivity AI.
Uses only consented rows with self-reported actual scores. Never trains on predictions.
"""
from pathlib import Path
import json
import os
import tempfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from supabase import create_client

BASE = Path(__file__).parent
DATA_FILE = BASE / "social_media_vs_productivity_cleaned.csv"
STATE_FILE = BASE / "retraining_state.json"
MIN_REAL_ROWS = 50
NEW_ROWS_BETWEEN_RUNS = 25
MIN_MAE_GAIN = 0.02

NUMERIC = [
    "age", "daily_social_media_time", "number_of_notifications", "work_hours_per_day",
    "perceived_productivity_score", "stress_level", "sleep_hours", "screen_time_before_sleep",
    "breaks_during_work", "coffee_consumption_per_day", "days_feeling_burnout_per_month",
    "weekly_offline_hours", "job_satisfaction_score",
]
FLAGS = ["uses_focus_apps", "has_digital_wellbeing_enabled"]
CHOICES = {
    "gender": ["Female", "Male", "Other"],
    "job_type": ["Education", "Finance", "Health", "IT", "Student", "Unemployed", "Unknown"],
    "social_platform_preference": ["Facebook", "Instagram", "Telegram", "TikTok", "Twitter", "Unknown"],
}
FEATURES = NUMERIC + FLAGS


def _client():
    cfg = st.secrets.get("supabase", {})
    url = cfg.get("url", "")
    # Service-role key is used only by this local training process. Never use it in browser code.
    key = cfg.get("service_role_key", "")
    if not url or not key:
        raise RuntimeError("Add service_role_key under [supabase] in your LOCAL .streamlit/secrets.toml")
    if key == cfg.get("key", ""):
        raise RuntimeError("service_role_key must be the Supabase secret/service-role key, not the publishable/anon key")
    return create_client(url, key)


def _fetch_real_rows(client):
    rows, start, page_size = [], 0, 1000
    while True:
        response = (client.table("productivity_records").select("*")
                    .eq("consent_to_save", True)
                    .not_.is_("actual_productivity_score", "null")
                    .range(start, start + page_size - 1).execute())
        batch = response.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return pd.DataFrame(rows)


def _encode(df, cols):
    out = pd.DataFrame(0.0, index=df.index, columns=cols)
    for name in FEATURES:
        out[name] = pd.to_numeric(df[name], errors="coerce").astype(float)
    for name, categories in CHOICES.items():
        values = df[name].fillna(categories[0]).astype(str)
        for category in categories[1:]:  # first category is the dropped baseline, same as app preprocessing
            col = f"{name}_{category}"
            if col in out.columns:
                out[col] = (values == category).astype(float)
    if out.isna().any().any():
        raise ValueError("Missing or invalid feature values in training data")
    return out[cols]


def _state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_trained_count": 0, "last_attempt_count": 0}


def maybe_retrain():
    """Run after a new actual score is saved. Promote only after real holdout validation."""
    client = _client()
    real = _fetch_real_rows(client)
    count = len(real)
    state = _state()
    if count < MIN_REAL_ROWS:
        return {"status": "waiting", "needed": MIN_REAL_ROWS - count, "count": count}
    if count - int(state.get("last_trained_count", 0)) < NEW_ROWS_BETWEEN_RUNS:
        return {"status": "waiting", "needed": NEW_ROWS_BETWEEN_RUNS - (count - int(state.get("last_trained_count", 0))), "count": count}

    model_path = next((BASE / n for n in ("productivity_model.pkl", "productivity_model.joblib", "productivity_model_1.pkl") if (BASE / n).exists()), None)
    if model_path is None:
        raise FileNotFoundError("Could not find the current productivity model beside app.py")
    cols = list(joblib.load(BASE / "model_columns.pkl"))
    current_model = joblib.load(model_path)
    if list(current_model.feature_names_in_) != cols:
        raise ValueError("Current model and model_columns.pkl have different feature order")

    # Original cleaned training set + training portion of real feedback.
    original = pd.read_csv(DATA_FILE)
    needed = set(FEATURES + list(CHOICES) + ["actual_productivity_score"])
    missing = needed - set(original.columns)
    if missing:
        raise ValueError(f"Original dataset is missing columns: {sorted(missing)}")
    original = original.dropna(subset=list(needed)).copy()
    original_y = pd.to_numeric(original["actual_productivity_score"], errors="coerce")
    original = original.loc[original_y.notna()]
    original_y = original_y.loc[original_y.notna()].astype(float)

    real = real.dropna(subset=list(needed)).copy()
    real["actual_productivity_score"] = pd.to_numeric(real["actual_productivity_score"], errors="coerce")
    real = real.dropna(subset=["actual_productivity_score"])
    if len(real) < MIN_REAL_ROWS:
        return {"status": "waiting", "needed": MIN_REAL_ROWS - len(real), "count": len(real)}

    train_real, test_real = train_test_split(real, test_size=0.20, random_state=42)
    X_test = _encode(test_real, cols)
    y_test = test_real["actual_productivity_score"].astype(float)
    old_mae = mean_absolute_error(y_test, current_model.predict(X_test))

    X_base = _encode(original, cols)
    y_base = original["actual_productivity_score"].astype(float)
    X_feedback = _encode(train_real, cols)
    y_feedback = train_real["actual_productivity_score"].astype(float)
    X_train = pd.concat([X_base, X_feedback], ignore_index=True)
    y_train = pd.concat([y_base.reset_index(drop=True), y_feedback.reset_index(drop=True)], ignore_index=True)

    candidate = clone(current_model)
    candidate.fit(X_train, y_train)
    new_mae = mean_absolute_error(y_test, candidate.predict(X_test))

    state.update({"last_attempt_count": count, "last_attempt_at": datetime.now(timezone.utc).isoformat(),
                  "old_mae": float(old_mae), "candidate_mae": float(new_mae)})
    if new_mae + MIN_MAE_GAIN < old_mae:
        # Save atomically; retain a rollback copy before replacing the current model.
        backup = BASE / "productivity_model_before_auto_retrain.pkl"
        joblib.dump(current_model, backup)
        fd, temp_name = tempfile.mkstemp(prefix="productivity_model_", suffix=".tmp", dir=BASE)
        os.close(fd)
        try:
            joblib.dump(candidate, temp_name)
            os.replace(temp_name, model_path)
        finally:
            if os.path.exists(temp_name):
                os.remove(temp_name)
        state["last_trained_count"] = count
        state["last_trained_at"] = datetime.now(timezone.utc).isoformat()
        state["promoted_mae"] = float(new_mae)
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return {"status": "promoted", "old_mae": float(old_mae), "new_mae": float(new_mae), "count": count}

    # Don't retry the same dataset on every subsequent app rerun; wait for 25 new labels.
    state["last_trained_count"] = count
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {"status": "not_better", "old_mae": float(old_mae), "new_mae": float(new_mae), "count": count}
