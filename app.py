import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.graph_objects as go


# Dynamic Churn Probability Gauge
def create_churn_gauge(probability):

    percentage = float(probability) * 100

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=percentage,

        number={
            "suffix": "%",
            "valueformat": ".2f",
            "font": {"size": 42}
        },

        title={
            "text": "Churn Risk Analysis"
        },

        gauge={
            "axis": {"range": [0, 100]},

            "bar": {"color": "#CBD5E1"},

            "bgcolor": "#1E293B",
            "steps": [
                {
                    "range": [0, 30],
                    "color": "#16A34A"
                },
                {
                    "range": [30, 70],
                    "color": "#CA8A04"
                },
                {
                    "range": [70, 100],
                    "color": "#DC2626"
                }
            ]
        }
    ))

    fig.update_layout(
        paper_bgcolor="#0B1120",
        font={"color": "#F1F5F9"},
        height=330,
        margin=dict(l=30, r=30, t=65, b=20)
    )

    return fig

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Load trained machine learning pipeline
MODEL_PATH = Path(__file__).parent / "customer_churn_model.joblib"

@st.cache_resource
def load_customer_churn_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Saved model file not found.")
    st.stop()

model = load_customer_churn_model()

# Application header
st.title("Customer Churn Predictor")
st.caption(
    "Machine Learning | Predictive Analytics | Customer Retention"
)

# Dataset overview
k1, k2, k3 = st.columns(3)

k1.metric("Total Customers", "7,043")
k2.metric("Historical Churn Rate", "26.54%")
k3.metric("Input Features", "19")

st.divider()

# Customer information
st.subheader("Customer Profile")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("#### Personal Information")

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen", ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner", ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents", ["No", "Yes"]
    )

    tenure = st.slider(
        "Customer Tenure (Months)",
        0, 72, 5
    )

    phone = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    if phone == "Yes":
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )
    else:
        multiple_lines = "No phone service"


with col2:

    st.markdown("#### Service Information")

    internet = st.selectbox(
        "Internet Service",
        ["Fiber optic", "DSL", "No"]
    )

    services = {}

    service_columns = {
        "OnlineSecurity": "Online Security",
        "OnlineBackup": "Online Backup",
        "DeviceProtection": "Device Protection",
        "TechSupport": "Technical Support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming Movies"
    }

    for key, label in service_columns.items():

        if internet == "No":
            services[key] = "No internet service"
        else:
            services[key] = st.selectbox(
                label, ["No", "Yes"]
            )


with col3:

    st.markdown("#### Billing Information")

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=85.50,
        step=0.50
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=427.50,
        step=1.0
    )

st.divider()

# Prepare customer input
customer_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": int(senior == "Yes"),
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": services["OnlineSecurity"],
    "OnlineBackup": services["OnlineBackup"],
    "DeviceProtection": services["DeviceProtection"],
    "TechSupport": services["TechSupport"],
    "StreamingTV": services["StreamingTV"],
    "StreamingMovies": services["StreamingMovies"],
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}])

# Match training feature order
customer_data = customer_data[
    model.feature_names_in_
]

# Generate prediction
if st.button(
    "Predict Customer Churn",
    type="primary",
    use_container_width=True
):

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(
        customer_data
    )[0, 1]

    st.subheader("Prediction Results")

    result1, result2, result3 = st.columns(3)

    result1.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    result2.metric(
        "Retention Probability",
        f"{1 - probability:.2%}"
    )

    result3.metric(
        "Predicted Class",
        "Churn" if prediction == 1 else "No Churn"
    )

    st.plotly_chart(
    create_churn_gauge(probability),
    width="stretch",
    theme=None
)

    if prediction == 1:

        st.warning(
            "The model predicts that this customer "
            "may discontinue the service."
        )

        st.info(
            "Recommendation: Consider proactive "
            "customer support and retention offers."
        )

    else:

        st.success(
            "The model predicts that this customer "
            "may continue using the service."
        )

    st.caption(
        "Predictions are model-based estimates "
        "and are not guaranteed outcomes."
    )

    with st.expander("View Customer Input Data"):
        st.dataframe(customer_data)

# Footer
st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Python • Scikit-learn • Streamlit"
)

# Professional Dashboard Styling

st.markdown("""
<style>

/* Dashboard spacing */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* KPI Cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        135deg, #111C30, #1E293B
    );
    border: 1px solid #334155;
    border-left: 4px solid #14B8A6;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.2);
}

/* KPI Values */
[data-testid="stMetricValue"] {
    color: #2DD4BF;
    font-size: 32px;
    font-weight: 700;
}

/* KPI Labels */
[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

/* Dashboard Headings */
h1 {
    color: #F8FAFC;
    font-weight: 800;
    letter-spacing: -1px;
}

h3, h4 {
    color: #2DD4BF;
}

/* Prediction Button */
.stButton > button {
    background: linear-gradient(
        90deg, #0F766E, #14B8A6
    );
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 50px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #0D9488;
    color: white;
    box-shadow: 0 4px 18px #14B8A640;
}

/* Input Widgets */
[data-baseweb="select"] > div {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)
