# Fraud Transaction Detection with Classical ML, Dimensionality Reduction & SHAP

This repository contains my coursework project on credit / payment fraud detection using classical machine learning, dimensionality reduction techniques, and SHAP-based model explainability.

The goal is to build an end-to-end pipeline that:

Cleans and balances a highly imbalanced transaction dataset

Compares 4 feature representations (no DR, UMAP, NCA, PLS-DA)

Benchmarks 10 different classifiers

Uses rich metrics (ROC-AUC, PR-AUC, specificity, etc.)

Explains model decisions with SHAP plots (summary, bar, dependence, force, waterfall)

1. Project Overview

Task: Binary classification – predict whether a transaction is Fraud (isFraud = 1) or Not Fraud (isFraud = 0).

Dataset: Large-scale synthetic transaction log (columns like step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud).

Challenge: Extremely imbalanced data (fraud ≪ non-fraud) and high volume.

Approach:

Outlier removal and feature preprocessing

Label encoding + standardisation

Two-stage balancing: undersampling majority + SMOTE oversampling

Dimensionality reduction (optional): UMAP / NCA / PLS-DA

Train and tune 10 classifiers with GridSearchCV

Evaluate with multiple metrics + learning curves

Interpret models with SHAP

Instruction:
1. Dowanload the dataset from kaggle website: https://www.kaggle.com/datasets/arunavakrchakraborty/financial-payment-services-fraud-data
2. Put the dataset under the root path of .ipynb file.
3. Explore the code happily!!!
