# Bengaluru House Price Predictor 🏠

A Machine Learning project that predicts Bengaluru house prices using property features such as location, square footage, bathrooms, balconies, and BHK configuration.

The project includes data preprocessing, feature engineering, categorical encoding, pipeline creation, model training, and model serialization using Scikit-learn.

---

## Features

- Data cleaning and preprocessing
- Missing value handling
- Feature engineering for BHK extraction
- Square feet range conversion into numerical values
- One-hot encoding for categorical features
- End-to-end ML pipeline
- House price prediction using Random Forest Regressor
- Model saving using Joblib

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## Machine Learning Concepts Used

- Regression
- Data Cleaning
- Feature Engineering
- Missing Value Imputation
- One-Hot Encoding
- Pipeline Building
- Model Serialization

---

## Dataset

Dataset: Bengaluru House Price Dataset

Features used:
- Location
- Total Square Feet
- Number of Bathrooms
- Balcony Count
- BHK
- Price

---

## Project Workflow

### 1. Data Loading
The dataset is loaded using Pandas.

### 2. Data Cleaning
- Removed unnecessary columns
- Removed rows with missing important values
- Extracted BHK values from the size column

### 3. Feature Engineering
Converted square footage ranges into numerical averages.

Example:
1200-1500 → 1350

### 4. Data Preprocessing
Used:
- SimpleImputer
- OneHotEncoder
- ColumnTransformer

### 5. Model Training
Trained a RandomForestRegressor model for house price prediction.

### 6. Pipeline Creation
Created an end-to-end Scikit-learn pipeline for preprocessing and prediction.

### 7. Model Saving
Saved the trained model using Joblib.

---

## Project Structure

```bash
bengaluru_house_predictor/
│
├── model_making.py
├── deployment.py
├── house_predictor_model.pkl
├── Bengaluru_House_Data.csv
├── requirements.txt
└── README.md