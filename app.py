"""Streamlit web app for PS2. Run:  streamlit run app.py"""
import os
import pandas as pd
import streamlit as st

import analysis
import data_loader as dl
import visuals

st.set_page_config(page_title="Student Performance Analytics", page_icon="📊", layout="wide")

# Gemini key: Streamlit Cloud secrets first, otherwise the local .env file
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

st.title("📊 AI-Powered Student Performance Analytics")
st.caption("Synthetic data only. Statistics, at-risk flags, charts and an AI summary.")

# ---------- Sidebar ----------
st.sidebar.header("Dataset")
n_students = st.sidebar.slider("Number of students", 20, 200, 50, step=10)
n_risk = st.sidebar.slider("At-risk students (ground truth)", 2, 40, 10)
seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
st.sidebar.markdown(
    f"**At-risk rule:** avg marks < {analysis.MARKS_LIMIT}, attendance < "
    f"{analysis.ATTENDANCE_LIMIT}%, or trend slope < {analysis.SLOPE_LIMIT} per test."
)


@st.cache_data
def run_pipeline(n_students, n_risk, seed):
    df = dl.clean_data(dl.generate_data(n_students=n_students, n_risk=min(n_risk, n_students - 1), seed=int(seed)))
    sub = analysis.subject_stats(df)
    summ = analysis.student_summary(df)
    r, p = analysis.attendance_correlation(summ)
    metrics = analysis.evaluate(summ, df)
    visuals.make_charts(df, sub, summ, out_dir="outputs")
    return df, sub, summ, r, p, metrics


df, sub, summ, r, p, metrics = run_pipeline(n_students, n_risk, seed)

# ---------- Key numbers ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Students", int(summ.shape[0]))
c2.metric("Flagged at-risk", int(summ["at_risk"].sum()))
c3.metric("Correlation r", f"{r:.3f}")
c4.metric("p-value", f"{p:.2g}")

if metrics:
    m1, m2, m3 = st.columns(3)
    m1.metric("Precision", f"{metrics['precision']:.3f}")
    m2.metric("Recall", f"{metrics['recall']:.3f}")
    m3.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    st.caption(f"Confusion counts: TP={metrics['TP']}, FP={metrics['FP']}, FN={metrics['FN']}, TN={metrics['TN']}")

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["📈 Charts", "📋 Statistics", "⚠️ At-risk students", "🤖 AI summary"])

with tab1:
    a, b = st.columns(2)
    a.image("outputs/subject_means.png", caption="Subject-wise mean marks (95% CI)")
    b.image("outputs/attendance_vs_marks.png", caption="Attendance vs marks (red = at-risk)")
    st.image("outputs/trend.png", caption="Performance trend", width=500)

with tab2:
    st.subheader("Subject statistics")
    st.dataframe(sub.round(2), use_container_width=True, hide_index=True)
    st.subheader("Raw data (first 100 rows)")
    st.dataframe(df.drop(columns=["true_at_risk"], errors="ignore").head(100), use_container_width=True)
    st.download_button("Download dataset (CSV)", df.to_csv(index=False), "student_data.csv", "text/csv")

with tab3:
    risk = summ[summ["at_risk"]].sort_values("avg_marks").round(2)
    st.write(f"{len(risk)} students flagged.")
    st.dataframe(risk, use_container_width=True, hide_index=True)

with tab4:
    st.write("Sends the computed statistics (not raw data) to Gemini and shows its JSON summary.")
    if st.button("Generate AI summary"):
        stats_dict = {
            "subject_stats": sub.round(2).to_dict("records"),
            "correlation_attendance_marks": round(r, 3),
            "n_students": int(summ.shape[0]),
            "at_risk_students": summ.loc[summ.at_risk, "student_id"].tolist(),
        }
        with st.spinner("Asking Gemini..."):
            try:
                import llm_module
                result = llm_module.get_ai_summary(stats_dict)
                st.success("Done")
                st.json(result)
                st.caption("Check: the numbers above should match the Statistics tab.")
            except RuntimeError as e:
                st.error(str(e))
