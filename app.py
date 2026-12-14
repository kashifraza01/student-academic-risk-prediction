from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix)

BASE_DIR=Path(__file__).resolve().parent
DATA_FILE=BASE_DIR/"student_performance.csv"
MODEL_FILE=BASE_DIR/"student_risk_model.joblib"
METRICS_FILE=BASE_DIR/"model_metrics.json"
IMPORTANCE_FILE=BASE_DIR/"feature_importance.csv"

NUMERIC_COLS=["age","semester","study_hours_per_week","attendance_percentage","assignment_average","midterm_score","previous_gpa","extracurricular_hours_per_week","absences"]
CATEGORY_COLS=["gender","department","internet_access","extra_academic_support","part_time_job"]
ALL_FEATURES=NUMERIC_COLS+CATEGORY_COLS

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_FILE)

def train_and_save_model():
    df=pd.read_csv(DATA_FILE)
    X=df[ALL_FEATURES]
    y=df["at_risk"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    preprocessor=ColumnTransformer(transformers=[("num",StandardScaler(),NUMERIC_COLS),("cat",OneHotEncoder(handle_unknown="ignore"),CATEGORY_COLS)])
    models_to_try={
        "Logistic Regression":LogisticRegression(max_iter=1200,class_weight="balanced",random_state=42),
        "Decision Tree":DecisionTreeClassifier(max_depth=5,class_weight="balanced",random_state=42),
        "Random Forest":RandomForestClassifier(n_estimators=180,max_depth=8,min_samples_leaf=3,class_weight="balanced",random_state=42)
    }
    results=[]
    trained_pipelines={}
    for model_name,classifier in models_to_try.items():
        pipeline=Pipeline([("preprocessor",preprocessor),("model",classifier)])
        pipeline.fit(X_train,y_train)
        predictions=pipeline.predict(X_test)
        results.append({
            "model":model_name,
            "accuracy":round(accuracy_score(y_test,predictions),4),
            "precision":round(precision_score(y_test,predictions),4),
            "recall":round(recall_score(y_test,predictions),4),
            "f1_score":round(f1_score(y_test,predictions),4)
        })
        trained_pipelines[model_name]=pipeline
    best_entry=max(results,key=lambda item:item["f1_score"])
    best_model_name=best_entry["model"]
    best_pipeline=trained_pipelines[best_model_name]
    best_predictions=best_pipeline.predict(X_test)
    joblib.dump(best_pipeline,MODEL_FILE)
    metrics_data={
        "best_model":best_model_name,
        "metrics":results,
        "confusion_matrix":confusion_matrix(y_test,best_predictions).tolist(),
        "dataset_rows":len(df),
        "test_size":len(y_test)
    }
    METRICS_FILE.write_text(json.dumps(metrics_data,indent=2))
    final_model=best_pipeline.named_steps["model"]
    if hasattr(final_model,"feature_importances_"):
        encoder=best_pipeline.named_steps["preprocessor"].transformers_[1][1]
        encoded_cat_names=list(encoder.get_feature_names_out(CATEGORY_COLS))
        all_feature_names=NUMERIC_COLS+encoded_cat_names
        importance_df=pd.DataFrame({"feature":all_feature_names,"importance":final_model.feature_importances_})
        importance_df.to_csv(IMPORTANCE_FILE,index=False)

@st.cache_resource
def load_model_and_metrics():
    if not MODEL_FILE.exists() or not METRICS_FILE.exists():
        train_and_save_model()
    saved_model=joblib.load(MODEL_FILE)
    saved_metrics=json.loads(METRICS_FILE.read_text())
    return saved_model,saved_metrics

def show_dashboard(df):
    col1,col2,col3,col4=st.columns(4)
    col1.metric("Total Students",len(df))
    col2.metric("At Risk Students",int(df["at_risk"].sum()))
    col3.metric("Average Attendance",f"{df['attendance_percentage'].mean():.1f}%")
    col4.metric("Average Final Score",f"{df['final_score'].mean():.1f}")
    st.subheader("Risk Distribution")
    risk_counts=df["risk_label"].value_counts().reindex(["Not At Risk","At Risk"],fill_value=0)
    fig,ax=plt.subplots()
    risk_counts.plot(kind="bar",ax=ax,color=["steelblue","tomato"],rot=0)
    ax.set_ylabel("Number of Students")
    ax.set_xlabel("Risk Category")
    ax.set_title("Student Risk Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Sample Dataset Records")
    st.dataframe(df.head(12),use_container_width=True)

def show_dataset_explorer(df):
    st.subheader("Dataset Overview")
    st.write(f"The dataset contains **{len(df)} records** and **{len(df.columns)} columns**.")
    st.dataframe(df.describe(include="all").transpose(),use_container_width=True)
    st.subheader("Attendance vs Final Score")
    fig,ax=plt.subplots()
    point_colors=df["at_risk"].map({0:"steelblue",1:"tomato"})
    ax.scatter(df["attendance_percentage"],df["final_score"],alpha=0.45,c=point_colors)
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Final Score")
    ax.set_title("Attendance vs Final Score (Red = At Risk)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Filter Students")
    departments=["All"]+sorted(df["department"].unique().tolist())
    selected_dept=st.selectbox("Department",departments)
    selected_risk=st.selectbox("Risk Category",["All","At Risk","Not At Risk"])
    filtered_df=df.copy()
    if selected_dept!="All":
        filtered_df=filtered_df[filtered_df["department"]==selected_dept]
    if selected_risk!="All":
        filtered_df=filtered_df[filtered_df["risk_label"]==selected_risk]
    st.dataframe(filtered_df,use_container_width=True)

def show_prediction_page(model):
    st.subheader("Predict Risk for a New Student")
    with st.form("risk_form"):
        col_a,col_b,col_c=st.columns(3)
        age=col_a.number_input("Age",17,30,20)
        gender=col_a.selectbox("Gender",["Male","Female"])
        department=col_a.selectbox("Department",["Computer Science","Business","Engineering","Social Sciences"])
        semester=col_a.slider("Semester",1,8,3)
        study_hours=col_b.number_input("Study Hours Per Week",0.0,50.0,14.0)
        attendance=col_b.number_input("Attendance Percentage",0.0,100.0,75.0)
        assignment_avg=col_b.number_input("Assignment Average",0.0,100.0,70.0)
        midterm_score=col_b.number_input("Midterm Score",0.0,100.0,65.0)
        prev_gpa=col_c.number_input("Previous GPA",0.0,4.0,2.8)
        internet_access=col_c.selectbox("Internet Access",["Yes","No"])
        extra_support=col_c.selectbox("Extra Academic Support",["No","Yes"])
        part_time_job=col_c.selectbox("Part-Time Job",["No","Yes"])
        extra_hours=col_c.number_input("Extracurricular Hours/Week",0.0,30.0,4.0)
        absences=col_c.number_input("Absences",0,60,4)
        submitted=st.form_submit_button("Predict Risk")
    if submitted:
        student_data=pd.DataFrame([{
            "age":age,
            "gender":gender,
            "department":department,
            "semester":semester,
            "study_hours_per_week":study_hours,
            "attendance_percentage":attendance,
            "assignment_average":assignment_avg,
            "midterm_score":midterm_score,
            "previous_gpa":prev_gpa,
            "internet_access":internet_access,
            "extra_academic_support":extra_support,
            "part_time_job":part_time_job,
            "extracurricular_hours_per_week":extra_hours,
            "absences":absences
        }])
        risk_prob=float(model.predict_proba(student_data)[0][1])
        risk_status="At Risk" if risk_prob>=0.5 else "Not At Risk"
        res1,res2=st.columns(2)
        res1.metric("Prediction",risk_status)
        res2.metric("Risk Probability",f"{risk_prob*100:.2f}%")
        if risk_status=="At Risk":
            st.warning("Recommended: academic counselor review and a study-support plan.")
        else:
            st.success("Recommended: continue regular monitoring.")

def show_model_performance(metrics):
    st.subheader("Model Comparison")
    st.dataframe(pd.DataFrame(metrics["metrics"]),use_container_width=True)
    st.success(f"Best Selected Model: {metrics['best_model']}")
    st.subheader("Confusion Matrix")
    cm=np.array(metrics["confusion_matrix"])
    fig,ax=plt.subplots()
    ax.imshow(cm,cmap="Blues")
    labels=["Not At Risk","At Risk"]
    ax.set_xticks([0,1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0,1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    threshold=cm.max()/2
    for row in range(2):
        for col in range(2):
            text_color="white" if cm[row,col]>threshold else "black"
            ax.text(col,row,cm[row,col],ha="center",va="center",color=text_color,fontsize=14)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    if IMPORTANCE_FILE.exists():
        st.subheader("Top Feature Importances")
        imp_df=pd.read_csv(IMPORTANCE_FILE).nlargest(10,"importance").sort_values("importance")
        fig,ax=plt.subplots()
        ax.barh(imp_df["feature"],imp_df["importance"],color="steelblue")
        ax.set_xlabel("Importance Score")
        ax.set_title("Top 10 Features Influencing Risk Prediction")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

def show_about_page(df):
    st.subheader("About This Project")
    st.markdown(f"""
**Project Title:** Student Academic Risk Prediction and Performance Analytics System

**Purpose:**
Identify students who may require academic support using data analysis and machine learning.

**Dataset:**
{len(df):,} student records with {len(df.columns)} features covering demographics, academic scores, and behavioural habits.

**Models Compared:**
- Logistic Regression
- Decision Tree
- Random Forest

**Technology Stack:**
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit

**How to Run:**
Double-click `run.bat` and wait for the browser to open at `http://localhost:8501`.

---
*Note: This is a decision-support system. Real academic decisions should not rely solely on model predictions.*
""")

def main():
    st.set_page_config(page_title="Student Academic Risk Analytics",layout="wide")
    st.title("Student Academic Risk Prediction & Analytics System")
    st.caption("A Data Science project for identifying students who may require academic support.")
    if not DATA_FILE.exists():
        st.error("Dataset file 'student_performance.csv' was not found in the project folder.")
        st.stop()
    df=load_dataset()
    model,metrics=load_model_and_metrics()
    selected_page=st.sidebar.radio("Navigation",["Dashboard","Dataset Explorer","Predict Student Risk","Model Performance","About Project"])
    if selected_page=="Dashboard":
        show_dashboard(df)
    elif selected_page=="Dataset Explorer":
        show_dataset_explorer(df)
    elif selected_page=="Predict Student Risk":
        show_prediction_page(model)
    elif selected_page=="Model Performance":
        show_model_performance(metrics)
    else:
        show_about_page(df)

if __name__=="__main__":
    main()
