# Heart Disease Prediction Using Machine Learning

## Project Overview

This project aims to develop a machine learning model to classify the presence of heart disease based on clinical features. The final model is integrated into an interactive web application using Streamlit.

This project was developed as a Machine Learning Bootcamp Capstone Project.

## Dataset

- Source: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- Dataset: Cleveland Heart Disease
- Total observations: 303
- Input features: 13
- Training data: 242 observations
- Testing data: 61 observations
- Task: Binary Classification

## Project Workflow

### Data Preparation & EDA

- Data understanding and cleaning
- Exploratory data analysis
- Missing value and outlier analysis
- Feature preprocessing
- Principal Component Analysis (PCA)

### Model Development

- Baseline model development
- Model selection using cross-validation
- Comparison of models with and without PCA
- Hyperparameter tuning using GridSearchCV
- Final model evaluation
- Model serialization using Joblib

### Model Deployment

- Streamlit application development
- Machine learning pipeline integration
- Application testing
- Cloud deployment

## Model Comparison

| Model | PCA | Validation ROC-AUC |
|---|---|---:|
| Logistic Regression | Yes | 0.9101 |
| Logistic Regression | No | 0.9069 |
| Random Forest | No | 0.8945 |
| Random Forest | Yes | 0.8845 |
| Neural Network (MLP) | No | 0.8454 |
| Neural Network (MLP) | Yes | 0.8340 |
| Decision Tree | No | 0.6998 |
| Decision Tree | Yes | 0.6996 |

## Final Model Performance

The selected model is Logistic Regression with PCA, retaining 95% of the explained variance.

| Metric | Validation | Testing |
|---|---:|---:|
| Accuracy | 84.28% | 88.52% |
| Precision | 86.14% | 83.87% |
| Recall | 79.21% | 92.86% |
| F1-score | 82.20% | 88.14% |
| ROC-AUC | 0.9101 | 0.9556 |

## Application Features

- Interactive input form for 13 clinical features
- Heart disease classification
- Model probability estimation
- Model performance dashboard
- Project methodology and information

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, and Streamlit.

## How to Run Locally

1. Clone this repository.
2. Install the required dependencies using `pip install -r requirements.txt`.
3. Run the application using `streamlit run app.py`.

## Disclaimer

This application is intended for educational and machine learning demonstration purposes only. It has not been clinically validated and should not be used as a substitute for professional medical diagnosis.

## Author

Jasmine Fathina Hakim

Information Systems — Institut Teknologi Sepuluh Nopember
