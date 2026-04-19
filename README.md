# Customer Churn Prediction (Telecom)
## Overview

This project predicts customer churn using the IBM Telco dataset through a structured two-phase machine learning pipeline: data understanding & preparation, followed by modeling & evaluation.

## First Phase: Data & Preparation
🔹 Problem Definition & Dataset Understanding
Goal: Predict whether a customer will churn (Yes/No)
Dataset: 7,043 telecom customers
Imbalance: ~26.5% churn vs 73.5% non-churn
Key feature groups:
Demographics
Account details (contract, tenure)
Services (internet, add-ons)
Billing (monthly & total charges)

🔹 Exploratory Data Analysis (EDA)
EDA identified strong churn drivers:

High churn for month-to-month contracts
New customers (low tenure) are high-risk
Higher monthly charges → higher churn
Lack of add-ons (tech support, security) increases churn

🔹 Preprocessing
Handled missing values (TotalCharges → median)
Encoded categorical variables (binary + one-hot)
Dropped irrelevant features (customerID)
Applied StandardScaler
Stratified train/test split (80/20)

🔹 Feature Engineering
avg_monthly_charges
services_count

These features improved model performance by capturing customer behavior patterns.

## Second Phase: Modeling & Evaluation
🔹 Model Implementation
Logistic Regression
SVM
XGBoost

All models optimized using GridSearchCV (5-fold stratified CV).

🔹 Evaluation & Comparison
Metrics used:

F1-Score (primary)
ROC-AUC
Precision / Recall

Best Model: Logistic Regression

F1: ~0.60
ROC-AUC: ~0.85

XGBoost performed competitively, especially in ranking (ROC-AUC).

## Discussion & Critical Analysis
Simpler models performed best → dataset likely has linear patterns
Literature reports higher accuracy (~93%+) mainly due to SMOTE / upsampling
Our approach preserves real-world imbalance → more realistic results
Class imbalance impacts recall (missed churners)

## Code Quality
Modular pipeline (preprocessing → training → evaluation)
Clear use of Scikit-learn workflows (GridSearchCV, pipelines)
Reproducible setup with stratified CV
Clean separation between EDA and modeling

## Conclusion
The project demonstrates that:

Proper preprocessing and feature engineering are critical
Simple models (Logistic Regression) can outperform complex ones
Evaluation strategy (imbalanced vs balanced data) strongly affects results