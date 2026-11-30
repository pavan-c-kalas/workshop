"""Module 3: charts (saved as PNG for the README)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_charts(df, sub_stats, summary, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    # 1. subject-wise mean with 95% CI
    fig, ax = plt.subplots(figsize=(7, 4))
    err = [sub_stats["mean"] - sub_stats["ci_low"], sub_stats["ci_high"] - sub_stats["mean"]]
    ax.bar(sub_stats["subject"], sub_stats["mean"], yerr=err, capsize=5, color="#4C72B0")
    ax.set_ylabel("Mean marks"); ax.set_title("Subject-wise mean marks (95% CI)")
    fig.tight_layout(); fig.savefig(f"{out_dir}/subject_means.png", dpi=150); plt.close(fig)
    # 2. attendance vs marks
    fig, ax = plt.subplots(figsize=(6, 4))
    c = summary["at_risk"].map({True: "red", False: "green"})
    ax.scatter(summary["attendance"], summary["avg_marks"], c=c)
    ax.set_xlabel("Attendance (%)"); ax.set_ylabel("Average marks")
    ax.set_title("Attendance vs marks (red = at-risk)")
    fig.tight_layout(); fig.savefig(f"{out_dir}/attendance_vs_marks.png", dpi=150); plt.close(fig)
    # 3. trend: first at-risk student vs class average
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df.groupby("test_no")["marks"].mean(), marker="o", label="Class average")
    risky = summary[summary["at_risk"]]
    if not risky.empty:
        sid = risky.iloc[0]["student_id"]
        ax.plot(df[df.student_id == sid].groupby("test_no")["marks"].mean(), marker="s", label=sid)
    ax.set_xlabel("Test"); ax.set_ylabel("Marks"); ax.legend(); ax.set_title("Performance trend")
    fig.tight_layout(); fig.savefig(f"{out_dir}/trend.png", dpi=150); plt.close(fig)
