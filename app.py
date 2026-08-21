"""
Employee Attrition Prediction System
--------------------------------------
A production-ready Streamlit application that loads a pre-trained
Logistic Regression pipeline (attrition_model.joblib) and predicts
whether an employee is likely to leave the company.

IMPORTANT:
The trained pipeline expects a custom preprocessing function called
`binary_cleanup` (used inside a sklearn FunctionTransformer) to be
available in the namespace at unpickling time. It is redefined here,
identically to how it was defined in the original training notebook
(3-ml.ipynb), so that joblib can successfully deserialize the model.
No retraining or modification of model logic happens anywhere in this file.
"""

import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------------
# Must match the training notebook EXACTLY so the pickled pipeline can be loaded.
# --------------------------------------------------------------------------------
drop_cols = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]


def binary_cleanup(data):
    data = data.copy()
    data["Gender"] = data["Gender"].map({"Male": 1, "Female": 0})
    data["OverTime"] = data["OverTime"].map({"Yes": 1, "No": 0})
    return data.drop(columns=drop_cols)


# --------------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Prediction System",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "attrition_model.joblib"
DATA_PATH = "hr.csv"

# The exact feature columns the trained pipeline was fit on (Attrition excluded).
NUMERICAL_COLS = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

CATEGORICAL_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "JobRole",
    "MaritalStatus",
]

BINARY_COLS = ["Gender", "OverTime"]

# Columns present at training time but dropped inside the pipeline itself.
# They still must be supplied to the pipeline's `.predict()` call because the
# ColumnTransformer's `remainder="passthrough"` + the `cleanup` step reference
# the full original dataframe shape/column set before the drop happens.
PASSTHROUGH_DEFAULTS = {
    "EmployeeCount": 1,
    "Over18": "Y",
    "StandardHours": 80,
    "EmployeeNumber": 0,
}

ALL_FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS

CATEGORY_OPTIONS = {
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "EducationField": [
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree",
    ],
    "JobRole": [
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ],
    "MaritalStatus": ["Divorced", "Married", "Single"],
    "Gender": ["Male", "Female"],
    "OverTime": ["Yes", "No"],
}

EDUCATION_LABELS = {
    1: "1 - Below College",
    2: "2 - College",
    3: "3 - Bachelor",
    4: "4 - Master",
    5: "5 - Doctor",
}

SATISFACTION_LABELS = {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}

INVOLVEMENT_LABELS = {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}

WORKLIFE_LABELS = {1: "1 - Bad", 2: "2 - Good", 3: "3 - Better", 4: "4 - Best"}

PERFORMANCE_LABELS = {3: "3 - Excellent", 4: "4 - Outstanding"}


# --------------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    try:
        return pd.read_csv(DATA_PATH)
    except Exception:
        return None


model = load_model()
hr_df = load_data()


# --------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------
with st.sidebar:
    st.title("👥 Employee Attrition")
    st.markdown("### Project Details")
    st.markdown(
        """
- **Model:** Logistic Regression
- **Dataset:** HR Employee Dataset
- **Prediction Target:** `Attrition`
"""
    )
    st.divider()
    if model is not None:
        st.success("Model loaded successfully")
    else:
        st.error("Model not found or failed to load")

    if hr_df is not None:
        st.info(f"Dataset loaded: {hr_df.shape[0]} records")
    else:
        st.warning("Dataset not found")

    st.divider()
    st.caption(
        "This application uses a pre-trained machine learning pipeline. "
        "No retraining happens inside this app."
    )


# --------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------
st.title("Employee Attrition Prediction System")
st.markdown(
    "This application predicts employee attrition using a trained machine "
    "learning model. Fill in the employee details below and click "
    "**Predict Attrition** to see whether the employee is likely to leave "
    "or stay with the company."
)
st.divider()


# --------------------------------------------------------------------------------
# Guard clause: stop early if the model failed to load
# --------------------------------------------------------------------------------
if model is None:
    st.error(
        "The trained model file (`attrition_model.joblib`) could not be found "
        "or loaded. Please make sure it is present in the project root."
    )
    st.stop()


# --------------------------------------------------------------------------------
# Tabs: Prediction | Dashboard
# --------------------------------------------------------------------------------
tab_predict, tab_dashboard = st.tabs(["🔮 Prediction", "📊 Dashboard"])

# ================================================================================
# PREDICTION TAB
# ================================================================================
with tab_predict:
    st.subheader("Enter Employee Details")

    with st.form("attrition_form"):
        # ---------------- Employee Information ----------------
        with st.expander("👤 Employee Information", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Age", 18, 60, 30)
            with c2:
                gender = st.selectbox("Gender", CATEGORY_OPTIONS["Gender"])
            with c3:
                marital_status = st.selectbox(
                    "Marital Status", CATEGORY_OPTIONS["MaritalStatus"]
                )

            c4, c5 = st.columns(2)
            with c4:
                education = st.select_slider(
                    "Education Level",
                    options=list(EDUCATION_LABELS.keys()),
                    value=3,
                    format_func=lambda x: EDUCATION_LABELS[x],
                )
            with c5:
                education_field = st.selectbox(
                    "Education Field", CATEGORY_OPTIONS["EducationField"]
                )

        # ---------------- Job Information ----------------
        with st.expander("💼 Job Information", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                department = st.selectbox("Department", CATEGORY_OPTIONS["Department"])
            with c2:
                job_role = st.selectbox("Job Role", CATEGORY_OPTIONS["JobRole"])

            c3, c4, c5 = st.columns(3)
            with c3:
                job_level = st.slider("Job Level", 1, 5, 2)
            with c4:
                business_travel = st.selectbox(
                    "Business Travel", CATEGORY_OPTIONS["BusinessTravel"]
                )
            with c5:
                overtime = st.radio(
                    "OverTime", CATEGORY_OPTIONS["OverTime"], horizontal=True
                )

        # ---------------- Compensation ----------------
        with st.expander("💰 Compensation", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                monthly_income = st.number_input(
                    "Monthly Income ($)", min_value=1000, max_value=20000, value=5000, step=100
                )
                daily_rate = st.number_input(
                    "Daily Rate", min_value=100, max_value=1500, value=800, step=10
                )
            with c2:
                monthly_rate = st.number_input(
                    "Monthly Rate", min_value=2000, max_value=27000, value=14000, step=100
                )
                hourly_rate = st.number_input(
                    "Hourly Rate", min_value=30, max_value=100, value=65, step=1
                )

            c3, c4 = st.columns(2)
            with c3:
                percent_salary_hike = st.slider("Percent Salary Hike (%)", 11, 25, 14)
            with c4:
                stock_option_level = st.select_slider(
                    "Stock Option Level", options=[0, 1, 2, 3], value=1
                )

        # ---------------- Satisfaction & Work Environment ----------------
        with st.expander("😊 Satisfaction & Work Environment", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                environment_satisfaction = st.select_slider(
                    "Environment Satisfaction",
                    options=list(SATISFACTION_LABELS.keys()),
                    value=3,
                    format_func=lambda x: SATISFACTION_LABELS[x],
                )
            with c2:
                job_satisfaction = st.select_slider(
                    "Job Satisfaction",
                    options=list(SATISFACTION_LABELS.keys()),
                    value=3,
                    format_func=lambda x: SATISFACTION_LABELS[x],
                )
            with c3:
                relationship_satisfaction = st.select_slider(
                    "Relationship Satisfaction",
                    options=list(SATISFACTION_LABELS.keys()),
                    value=3,
                    format_func=lambda x: SATISFACTION_LABELS[x],
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                job_involvement = st.select_slider(
                    "Job Involvement",
                    options=list(INVOLVEMENT_LABELS.keys()),
                    value=3,
                    format_func=lambda x: INVOLVEMENT_LABELS[x],
                )
            with c5:
                work_life_balance = st.select_slider(
                    "Work Life Balance",
                    options=list(WORKLIFE_LABELS.keys()),
                    value=3,
                    format_func=lambda x: WORKLIFE_LABELS[x],
                )
            with c6:
                performance_rating = st.select_slider(
                    "Performance Rating",
                    options=list(PERFORMANCE_LABELS.keys()),
                    value=3,
                    format_func=lambda x: PERFORMANCE_LABELS[x],
                )

        # ---------------- Experience & Career ----------------
        with st.expander("📈 Experience & Career", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                total_working_years = st.slider("Total Working Years", 0, 40, 10)
            with c2:
                years_at_company = st.slider("Years At Company", 0, 40, 5)
            with c3:
                num_companies_worked = st.slider("Number of Companies Worked", 0, 9, 2)

            c4, c5, c6 = st.columns(3)
            with c4:
                years_in_current_role = st.slider("Years In Current Role", 0, 18, 3)
            with c5:
                years_since_last_promotion = st.slider(
                    "Years Since Last Promotion", 0, 15, 1
                )
            with c6:
                years_with_curr_manager = st.slider(
                    "Years With Current Manager", 0, 17, 3
                )

        # ---------------- Work Conditions ----------------
        with st.expander("🏢 Work Conditions", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                distance_from_home = st.slider("Distance From Home (km)", 1, 29, 7)
            with c2:
                training_times_last_year = st.slider(
                    "Training Times Last Year", 0, 6, 3
                )

        submitted = st.form_submit_button(
            "🔍 Predict Attrition", use_container_width=True, type="primary"
        )

    if submitted:
        input_dict = {
            "Age": age,
            "DailyRate": daily_rate,
            "DistanceFromHome": distance_from_home,
            "Education": education,
            "EnvironmentSatisfaction": environment_satisfaction,
            "Gender": gender,
            "HourlyRate": hourly_rate,
            "JobInvolvement": job_involvement,
            "JobLevel": job_level,
            "JobSatisfaction": job_satisfaction,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_companies_worked,
            "OverTime": overtime,
            "PercentSalaryHike": percent_salary_hike,
            "PerformanceRating": performance_rating,
            "RelationshipSatisfaction": relationship_satisfaction,
            "StockOptionLevel": stock_option_level,
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": training_times_last_year,
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_current_role,
            "YearsSinceLastPromotion": years_since_last_promotion,
            "YearsWithCurrManager": years_with_curr_manager,
            "BusinessTravel": business_travel,
            "Department": department,
            "EducationField": education_field,
            "JobRole": job_role,
            "MaritalStatus": marital_status,
            # Columns the trained pipeline expects to exist in the input frame,
            # even though it drops them internally before modeling.
            "EmployeeCount": PASSTHROUGH_DEFAULTS["EmployeeCount"],
            "Over18": PASSTHROUGH_DEFAULTS["Over18"],
            "StandardHours": PASSTHROUGH_DEFAULTS["StandardHours"],
            "EmployeeNumber": PASSTHROUGH_DEFAULTS["EmployeeNumber"],
        }

        input_df = pd.DataFrame([input_dict])

        try:
            prediction = model.predict(input_df)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]
        except Exception as exc:
            st.error(
                "Prediction could not be completed because the input data did "
                "not match what the trained model expects. Please verify the "
                "form values and try again."
            )
            st.stop()

        st.divider()
        st.subheader("Prediction Result")

        result_col, conf_col = st.columns([2, 1])

        with result_col:
            if prediction == 1:
                st.error("🚨 **Employee is likely to Leave**")
            else:
                st.success("✅ **Employee is likely to Stay**")

        with conf_col:
            if proba is not None:
                leave_prob = proba[1] * 100
                stay_prob = proba[0] * 100
                confidence = leave_prob if prediction == 1 else stay_prob
                st.metric("Prediction Confidence", f"{confidence:.1f}%")

        if proba is not None:
            st.markdown("#### Probability Breakdown")
            p1, p2 = st.columns(2)
            p1.metric("Probability of Staying", f"{proba[0] * 100:.1f}%")
            p2.metric("Probability of Leaving", f"{proba[1] * 100:.1f}%")

            prob_df = pd.DataFrame(
                {"Outcome": ["Stay", "Leave"], "Probability": [proba[0], proba[1]]}
            )
            fig = px.bar(
                prob_df,
                x="Outcome",
                y="Probability",
                color="Outcome",
                color_discrete_map={"Stay": "#2ecc71", "Leave": "#e74c3c"},
                text_auto=".1%",
                title="Prediction Probability",
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Submitted Employee Data"):
            display_df = input_df.drop(
                columns=["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
            )
            st.dataframe(display_df.T.rename(columns={0: "Value"}), use_container_width=True)


# ================================================================================
# DASHBOARD TAB
# ================================================================================
with tab_dashboard:
    st.subheader("HR Attrition Dashboard")

    if hr_df is None:
        st.warning("Dataset (`hr.csv`) not found, so the dashboard cannot be displayed.")
    else:
        df = hr_df.copy()

        total_employees = len(df)
        attrition_count = int((df["Attrition"] == "Yes").sum())
        stayed_count = total_employees - attrition_count
        attrition_rate = (attrition_count / total_employees * 100) if total_employees else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Employees", f"{total_employees:,}")
        m2.metric("Attrition Count", f"{attrition_count:,}")
        m3.metric("Employees Stayed", f"{stayed_count:,}")
        m4.metric("Attrition Rate", f"{attrition_rate:.1f}%")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Attrition Distribution")
            dist_df = df["Attrition"].value_counts().reset_index()
            dist_df.columns = ["Attrition", "Count"]
            fig1 = px.pie(
                dist_df,
                names="Attrition",
                values="Count",
                color="Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
                hole=0.45,
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.markdown("#### Department-wise Attrition")
            dept_df = (
                df.groupby(["Department", "Attrition"]).size().reset_index(name="Count")
            )
            fig2 = px.bar(
                dept_df,
                x="Department",
                y="Count",
                color="Attrition",
                barmode="group",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Job Role-wise Attrition")
        role_df = df.groupby(["JobRole", "Attrition"]).size().reset_index(name="Count")
        fig3 = px.bar(
            role_df,
            x="JobRole",
            y="Count",
            color="Attrition",
            barmode="group",
            color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
        )
        fig3.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig3, use_container_width=True)

        with st.expander("View Raw Dataset Sample"):
            st.dataframe(df.head(50), use_container_width=True)