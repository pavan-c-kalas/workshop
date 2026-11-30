"""Module 1: generate synthetic data, load and clean it."""
import numpy as np
import pandas as pd

SUBJECTS = ["Maths", "Physics", "Chemistry", "English", "Programming"]
COLUMNS = ["student_id", "subject", "test_no", "marks", "attendance"]


def generate_data(n_students=50, n_tests=4, n_risk=10, seed=42):
    """Synthetic marks. A known group is made at-risk -> ground truth for evaluation."""
    rng = np.random.default_rng(seed)
    ids = [f"S{i + 1:03d}" for i in range(n_students)]
    risky_ids = set(rng.choice(ids, n_risk, replace=False))
    rows = []
    for sid in ids:
        risky = sid in risky_ids
        base = rng.normal(35 if risky else 68, 8)
        attendance = float(np.clip(rng.normal(62 if risky else 88, 6), 0, 100))
        slope = rng.normal(-3 if risky else 1, 1)
        for subj in SUBJECTS:
            offset = rng.normal(0, 5)
            for t in range(1, n_tests + 1):
                m = base + offset + slope * (t - 1) + rng.normal(0, 4)
                rows.append((sid, subj, t, float(np.clip(m, 0, 100)), attendance, risky))
    return pd.DataFrame(rows, columns=COLUMNS + ["true_at_risk"])


def load_data(path):
    df = pd.read_csv(path)  # raises FileNotFoundError if missing
    if df.empty:
        raise ValueError("The CSV file is empty.")
    return df


def clean_data(df):
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.drop_duplicates().copy()
    df["marks"] = pd.to_numeric(df["marks"], errors="coerce")
    df["attendance"] = pd.to_numeric(df["attendance"], errors="coerce")
    # marks outside 0-100 are invalid -> treat as missing
    df.loc[(df["marks"] < 0) | (df["marks"] > 100), "marks"] = np.nan
    # fill missing marks with the subject mean, attendance with the student mean
    df["marks"] = df["marks"].fillna(df.groupby("subject")["marks"].transform("mean"))
    df["attendance"] = df["attendance"].fillna(df.groupby("student_id")["attendance"].transform("mean"))
    df = df.dropna(subset=["marks", "attendance"])
    if df.empty:
        raise ValueError("No valid rows left after cleaning.")
    return df
