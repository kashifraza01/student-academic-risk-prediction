# Student Academic Risk Prediction & Analytics System

An interactive Machine Learning and Data Science web application built with **Python** and **Streamlit** to identify students who may require early academic support based on attendance, academic scores, and behavioral factors.

---

## Key Features

- **Interactive Dashboard:** View total student metrics, at-risk counts, average attendance, final score summaries, and risk distribution charts.
- **Dataset Explorer:** Inspect statistical summaries, visualize attendance vs. final score correlations, and filter records by department or risk category.
- **Real-Time Risk Prediction:** Enter a student's academic and behavioral details to get an instant risk classification (`At Risk` / `Not At Risk`) along with probability score and recommendations.
- **Model Performance Comparison:** Compare Logistic Regression, Decision Tree, and Random Forest classifiers with evaluation metrics, confusion matrix, and top feature importances.

---

## Dataset Overview

- **File:** `student_performance.csv`
- **Records:** 1,000 students across 4 departments (`Computer Science`, `Business`, `Engineering`, `Social Sciences`)
- **Features (18 columns total; 14 used for prediction):**
  - **Academic:** `study_hours_per_week`, `attendance_percentage`, `assignment_average`, `midterm_score`, `previous_gpa`, `absences`
  - **Demographic & Behavioral:** `age`, `gender`, `department`, `semester`, `internet_access`, `extra_academic_support`, `part_time_job`, `extracurricular_hours_per_week`
  - **Target:** `at_risk` (`0` = Not At Risk, `1` = At Risk)

---

## Model Comparison

All models are trained using a `75% / 25%` stratified train-test split with `StandardScaler` for numerical features and `OneHotEncoder` for categorical features. The best model is automatically selected based on **F1-Score**.

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 78.40% | 40.00% | 76.92% | 0.5263 |
| **Decision Tree (Selected)** | **90.00%** | **70.59%** | **61.54%** | **0.6575** |
| Random Forest | 89.20% | 66.67% | 61.54% | 0.6400 |

---

## Project Structure

```text
student-academic-risk-prediction/
├── app.py                     # Main Streamlit web application & ML pipeline
├── student_performance.csv    # Student dataset (1,000 records)
├── requirements.txt           # Python dependencies
├── run.bat                    # One-click Windows launcher
└── README.md                  # Project documentation
```

---

## Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/kashifraza01/student-academic-risk-prediction.git](https://github.com/kashifraza01/student-academic-risk-prediction.git)
   cd student-academic-risk-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   *(On Windows, you can also double-click `run.bat` to install packages and start the app automatically.)*

---

## Tech Stack

- **Language:** Python
- **Web Framework:** Streamlit
- **Machine Learning:** Scikit-learn, Joblib
- **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib

---

> *Disclaimer: This system is designed as an academic decision-support tool and should complement—not replace—human advisor judgment.*
