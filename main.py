"""Ties all modules together. Run:  python main.py   (add --no-llm to skip the API call)"""
import json
import sys
import os
import analysis
import data_loader as dl
import visuals


def main(use_llm=True):
    os.makedirs("outputs", exist_ok=True)
    df = dl.generate_data()
    df.to_csv("outputs/student_data.csv", index=False)
    df = dl.clean_data(dl.load_data("outputs/student_data.csv"))

    sub = analysis.subject_stats(df)
    summ = analysis.student_summary(df)
    r, p = analysis.attendance_correlation(summ)
    metrics = analysis.evaluate(summ, df)
    visuals.make_charts(df, sub, summ)

    print("\nSubject stats:\n", sub.round(2).to_string(index=False))
    print(f"\nAttendance vs marks: r = {r:.3f}, p = {p:.4g}")
    print("At-risk flagged:", int(summ['at_risk'].sum()), "students")
    print("Metrics vs ground truth:", {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()})

    stats_dict = {
        "subject_stats": sub.round(2).to_dict("records"),
        "correlation_attendance_marks": round(r, 3),
        "n_students": int(summ.shape[0]),
        "at_risk_students": summ.loc[summ.at_risk, "student_id"].tolist(),
    }
    if use_llm:
        try:
            import llm_module
            result = llm_module.get_ai_summary(stats_dict)
            json.dump(result, open("outputs/ai_summary.json", "w"), indent=2)
            print("\nAI summary:\n", json.dumps(result, indent=2))
        except RuntimeError as e:
            print("\n[LLM step skipped]", e)


if __name__ == "__main__":
    main(use_llm="--no-llm" not in sys.argv)
