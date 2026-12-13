# AI-Based Personalised Student Improvement Planner (P-1)

A Python + Machine Learning application that predicts student academic performance from historical factors and generates target-based personalised improvement scenarios and interactive what-if analyses.

## Features
- **Input Features**: `Hours_Studied`, `Attendance`, `Previous_Scores`, `Sleep_Hours`
- **Target Variable**: `Exam_Score`
- **Primary Algorithm**: Multiple Linear Regression
- **Comparative Algorithm**: Random Forest Regressor (cross-validated & compared against a mean baseline)
- **Innovative Contribution**:
  - **Student Login & Saved Profiles**: Local SQLite-backed student accounts (`data/students.db`) with salted PBKDF2 passwords, saved habit profiles, and a quick demo login (`alex_demo` / `student123`).
  - **Target-Based Improvement Planner**: Keeps immutable `Previous_Scores` fixed and searches realistic healthy bounds for actionable habits (`Hours_Studied`, `Attendance`, `Sleep_Hours`) to suggest Balanced, Study-Focused, and Attendance & Habit plans with practical weekly coaching tips and downloadable `.md` checklists.
  - **Interactive What-If Analysis & Progress Tracking**: Real-time habit simulation in Streamlit plus saved check-in snapshots and trend charts in **My Progress & Plans**.

## Setup (Windows PowerShell)

```powershell
cd student-improvement-planner
.\.venv\Scripts\pip install -r requirements.txt
```

## Using the Official Kaggle Dataset

1. Download **Student Performance Factors** from Kaggle (`StudentPerformanceFactors.csv`).
2. Place the CSV at `data/raw/StudentPerformanceFactors.csv`.
3. Train and compare models (use `--strict-real` to ensure the real dataset is loaded):
   ```powershell
   .\.venv\Scripts\python -m src.train --strict-real
   ```
   *(If no CSV is placed in `data/raw/`, running `.\.venv\Scripts\python -m src.train` generates a synthetic demo CSV in `data/sample/demo_student_performance.csv` for testing.)*

## Run the Application

```powershell
.\.venv\Scripts\python -m streamlit run app\streamlit_app.py
```

## Run Tests

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```
