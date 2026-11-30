# AI-Powered Student Performance Analytics (PS2)

A Python mini-project that combines *mathematics, data analytics and Generative AI*. It generates a synthetic marks and attendance dataset, computes statistics, flags at-risk students, draws charts, and asks an LLM (Google Gemini) for a structured JSON summary with recommendations.

> Only synthetic data is used. No real student data.

## Features
- Synthetic dataset: 50 students, 5 subjects, 4 tests, with attendance
- Data cleaning: duplicates, invalid marks (outside 0-100), missing values
- Statistics: mean, variance, 95% confidence interval, correlation, linear trend
- At-risk flagging with evaluation (precision, recall, accuracy)
- Charts: subject-wise means, attendance vs marks, performance trend
- LLM summary returned as JSON (weak subjects, at-risk students, recommendations)

## Mathematical formulation

*Inputs:* marks m_ij in [0, 100] for student i in subject j; attendance a_i in [0, 100] (%); test number t.

*Assumptions:* synthetic data; marks per subject are roughly normal; tests are equally spaced; no missing values after cleaning.

| Quantity | Formula |
|---|---|
| Mean (subject j) | x̄_j = (1/N) Σ m_ij |
| Variance | s_j² = (1/(N−1)) Σ (m_ij − x̄_j)² |
| 95% CI of the mean | x̄_j ± t* · s_j / √N |
| Correlation (attendance vs average marks) | r = Σ(a_i − ā)(m̄_i − m̄) / √[Σ(a_i − ā)² · Σ(m̄_i − m̄)²] |
| Linear trend (per student) | m_it = β₀ + β₁t + ε, with β₁ = Σ(t − t̄)(m_it − m̄_i) / Σ(t − t̄)² |

*At-risk rule:* a student is flagged if average marks < 40, *or* attendance < 75%, *or* trend slope β₁ < −2 marks per test.

*Evaluation metrics* (against the known at-risk group in the synthetic data):
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- Accuracy = (TP + TN) / N

Interpretation note: a high correlation shows an association, not proof that attendance causes higher marks.

## Project structure

workshop/
├── main.py            # runs the full pipeline
├── data_loader.py     # generate, load and clean data
├── analysis.py        # statistics, trend, at-risk flags, evaluation
├── visuals.py         # charts (Matplotlib)
├── llm_module.py      # Gemini call, JSON parsing, retry and error handling
├── requirements.txt
├── .env.example       # template for your API key
└── .gitignore         # keeps .env out of GitHub


## Setup
1. Install Python 3.9 or higher.
2. Clone the repo and open the folder:
   
   git clone https://github.com/pavan-c-kalas/workshop.git
   cd workshop
   
3. Install the libraries:
   
   pip install -r requirements.txt
   
4. Create a file named .env in the project folder with your own Gemini key (get one free from Google AI Studio):
   
   GEMINI_API_KEY=your_key_here
   
   Never commit this file.

## Usage
- Without the AI step (no key needed):
  
  python main.py --no-llm
  
- Full pipeline with the AI summary:
  
  python main.py
  

Outputs are saved in the outputs/ folder: student_data.csv, three PNG charts and ai_summary.json.

If the model name is not available for your key, add LLM_MODEL=model-name to your .env.

## Results (seed = 42)
| Metric | Value |
|---|---|
| Correlation, attendance vs average marks | r = 0.848 (p ≈ 7.3e-15) |
| Students flagged at-risk | 12 of 50 |
| Precision | 0.833 |
| Recall | 1.0 |
| Accuracy | 0.96 |

Two students were flagged although they were not in the at-risk group (false positives), while no at-risk student was missed.

### Screenshots
Add your images to a screenshots/ folder and keep these links:

![Subject means](screenshots/subject_means.png)
![Attendance vs marks](screenshots/attendance_vs_marks.png)
![Trend](screenshots/trend.png)

## Testing
Fill in the *Actual* and *Status* columns after running each test.

| ID | Input | Expected | Actual | Status |
|---|---|---|---|---|
| T1 | Empty CSV | Clear error message | | |
| T2 | Marks above 100 or below 0 | Treated as missing and filled | | |
| T3 | Missing marks | Filled with subject mean | | |
| T4 | Missing required column | Error naming the column | | |
| T5 | Wrong or missing API key | Friendly message, no crash | | |
| T6 | Invalid JSON from LLM | Retry, then clear error | | |
| T7 | --no-llm flag | Stats and charts only | | |
| T8 | LLM numbers vs computed values | Numbers match | | |

## Team
| Member | Branch | Module |
|---|---|---|
| A | feature/data | data_loader.py |
| B | feature/analysis | analysis.py |
| C | feature/charts | visuals.py |
| D | feature/llm | llm_module.py |

## Limitations
- Synthetic data only; real results depend on real data.
- At-risk thresholds are choices made by the team, not universal values.
- LLM output can vary between runs, so it is checked against the computed statistics.

**Live demo:** https://pavan-kalas-students-analytics.streamlit.app/
