# Customer Churn Prediction

### Machine Learning | Predictive Analytics | Customer Retention

## Project Overview

An end-to-end machine learning project designed to
predict customer churn in the telecommunications
industry using historical customer data.

The project combines data science, predictive
modeling, and an interactive Streamlit dashboard
to support customer retention strategies.

## Live Application

[Launch Customer Churn Predictor](https://customer-churn-prediction-attx8hjqnsbzxsowezpehv.streamlit.app/)

## Business Objective

Identify customers who may discontinue their
services and help businesses make proactive,
data-driven retention decisions.

## Dataset Overview

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Original Columns | 21 |
| Input Features | 19 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Historical Churn Rate | 26.54% |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Workflow

1. Data Understanding
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Selection
5. Stratified Train-Test Split
6. One-Hot Encoding
7. Feature Scaling
8. Machine Learning Pipeline
9. Classification Modeling
10. Model Evaluation
11. Model Serialization
12. Application Development

## Key Business Insights

- Month-to-month customers showed a historical
  churn rate of 42.71%.
- One-year contract customers showed a churn
  rate of 11.27%.
- Two-year contract customers showed a churn
  rate of 2.83%.
- Churned customers had an average tenure of
  17.98 months, compared with 37.57 months
  for retained customers.

These findings represent historical associations
and do not establish causation.

## Application Features

- Professional dark-themed dashboard
- Interactive customer profile with 19 features
- Customer churn probability
- Customer retention probability
- Predicted customer classification
- Dynamic Plotly probability gauge
- Customer retention recommendations
- Customer input data preview

## Sample Prediction

| Prediction Metric | Result |
|---|---:|
| Churn Probability | 83.61% |
| Retention Probability | 16.39% |
| Predicted Class | Churn |

This represents an individual customer prediction,
not the overall model accuracy.

## Project Structure

    Customer-Churn-Prediction/
    ├── .streamlit/
    │   └── config.toml
    ├── app.py
    ├── customer_churn_model.joblib
    ├── Customer_Churn_Prediction.ipynb
    ├── Telco-Customer-Churn.csv
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Business Value

The application demonstrates how predictive
analytics can support customer risk identification,
retention planning, and data-driven decision-making.

## Disclaimer

Predictions are model-based estimates and are
not guaranteed customer outcomes.

## Project Category

Data Science | Machine Learning |
Predictive Analytics | Customer Intelligence
