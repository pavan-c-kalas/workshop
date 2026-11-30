"""Module 2: statistics, trend, at-risk flags, evaluation."""
import numpy as np
import pandas as pd
from scipy import stats

MARKS_LIMIT, ATTENDANCE_LIMIT, SLOPE_LIMIT = 40, 75, -2  # at-risk thresholds (put in SRS)


def subject_stats(df, conf=0.95):
    """Mean, variance and 95% CI of the mean per subject (unit = student's subject average)."""
    per = df.groupby(["student_id", "subject"])["marks"].mean().reset_index()
    out = []
    for subj, g in per.groupby("subject"):
        x = g["marks"].to_numpy()
        n = len(x)
        mean, var = x.mean(), x.var(ddof=1)
        lo, hi = stats.t.interval(conf, n - 1, loc=mean, scale=np.sqrt(var / n))
        out.append({"subject": subj, "n": n, "mean": mean, "variance": var, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out)


def student_summary(df):
    """Average marks, attendance, and linear-trend slope (marks per test) for each student."""
    rows = []
    for sid, g in df.groupby("student_id"):
        by_test = g.groupby("test_no")["marks"].mean()
        slope = np.polyfit(by_test.index, by_test.values, 1)[0] if len(by_test) > 1 else 0.0
        rows.append({"student_id": sid, "avg_marks": g["marks"].mean(),
                     "attendance": g["attendance"].iloc[0], "slope": slope})
    s = pd.DataFrame(rows)
    s["at_risk"] = (s["avg_marks"] < MARKS_LIMIT) | (s["attendance"] < ATTENDANCE_LIMIT) | (s["slope"] < SLOPE_LIMIT)
    return s


def attendance_correlation(summary):
    r, p = stats.pearsonr(summary["attendance"], summary["avg_marks"])
    return float(r), float(p)


def evaluate(summary, df):
    """Compare flags with ground truth (only available for synthetic data)."""
    if "true_at_risk" not in df.columns:
        return None
    truth = df.groupby("student_id")["true_at_risk"].first()
    y = summary.set_index("student_id").join(truth)
    tp = int((y["at_risk"] & y["true_at_risk"]).sum())
    fp = int((y["at_risk"] & ~y["true_at_risk"]).sum())
    fn = int((~y["at_risk"] & y["true_at_risk"]).sum())
    tn = int((~y["at_risk"] & ~y["true_at_risk"]).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "accuracy": (tp + tn) / (tp + fp + fn + tn)}
