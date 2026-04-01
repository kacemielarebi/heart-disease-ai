# heart-disease-ai
Early Hypertension Prediction System - Setup Guide
Overview
This machine learning system predicts hypertension using the UCI Heart Disease Dataset. It employs generative AI (TVAE) for synthetic data generation and trains multiple ML models with PCA/LDA feature extraction.

Quick Start
1. Installation
bash
pip install pandas numpy scikit-learn matplotlib seaborn ucimlrepo xgboost imbalanced-learn sdv joblib
2. Run the Program
bash
python Early_Hypertension_Prediction.py
Requirements
Library	Purpose
pandas, numpy	Data manipulation
scikit-learn	ML models, preprocessing
xgboost	Gradient boosting
imbalanced-learn	SMOTE oversampling
sdv	Synthetic data generation (TVAE)
matplotlib, seaborn	Visualization
ucimlrepo	Dataset fetching
Pipeline Stages
Stage	Description
1-2	Data loading & cleaning
3	Feature engineering & encoding
4	TVAE synthetic data generation
5	Train/validation/test split (70/15/15)
6	RobustScaler normalization
7	PCA (95% variance) + LDA extraction
8	Train 5 models: RF, LR, SVM, GBM, XGBoost
9	Performance analysis & visualization
10	Grid Search optimization
Models Evaluated
Random Forest (n_estimators=200)

Logistic Regression

SVM

Gradient Boosting

XGBoost

Outputs
Models (saved to ml_models/)
best_model_[name].pkl - Best performing model with complete pipeline

Plots (saved to plots/)
class_distribution.png - BP category distribution

correlation_heatmap.png - Feature correlations

pca_loadings.png - PCA component weights

lda_scatter.png - LDA projection visualization

model_comparison_advanced.png - Performance comparison

cv_comprehensive_comparison.png - Real vs synthetic data comparison

confusion_matrix.png - Confusion matrix for best model

feature_importance.png - Feature importance ranking

Console Output
Class distribution statistics

Model performance metrics (accuracy, precision, recall, F1)

Cross-validation results (real vs synthetic data)

Grid Search optimization results

Classification reports

BP Classification Criteria
Category	Systolic BP
normal	< 120
pre_hypertension	120-139
stage1_hypertension	140-159
stage2_hypertension	160-179
hypertensive_crisis	≥ 180
Performance Metrics
Accuracy: Overall prediction correctness

Precision (macro): Precision averaged across classes

Recall (macro): Recall averaged across classes

F1-score (macro): Harmonic mean of precision and recall

Troubleshooting
Issue: Cannot download UCI dataset
python
# Check internet connection or manually download dataset
Issue: TVAE training takes too long
python
# Reduce epochs in line:
tvae = TVAESynthesizer(metadata, epochs=100)  # Default is 200
Issue: Memory error
python
# Reduce n_estimators or use fewer models
Issue: Missing plots in Jupyter
python
# Run this in first cell:
%matplotlib inline
File Structure
text
project/
├── Early_Hypertension_Prediction.py  # Main script
├── requirements.txt                  # Dependencies
├── ml_models/                        # Saved models
└── plots/                            # Generated visualizations
Expected Runtime
Training: 5-10 minutes (depending on hardware)

Dataset: ~300 samples after preprocessing

Memory: 2-4 GB RAM recommended

Key Features
Synthetic Data Generation: TVAE creates realistic synthetic samples

Dimensionality Reduction: PCA (95% variance) + LDA pipeline

Robust Scaling: Handles outliers effectively

Class Balancing: SMOTE for imbalanced classes

Grid Search Optimization: Hyperparameter tuning for best model

Comprehensive Visualization: 10+ plots for analysis

Results Summary
The script automatically:

Identifies the best performing model

Compares real vs synthetic data performance

Displays improvement percentage after optimization

Saves the complete pipeline for future predictions

License
For educational and research purposes only.
