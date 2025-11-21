"""
Component for median imputation using SimpleImputer.
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from config import X_TRAIN_MEDIAN_IMPUTED_FILE, X_TEST_MEDIAN_IMPUTED_FILE

def apply_median_imputation(X_train: pd.DataFrame, X_test: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    """
    Performs median imputation on numerical columns, saves the results, and returns the imputed dataframes.
    """
    print("--- Starting Median Imputation ---")
    numerical_cols = X_train.select_dtypes(include=np.number).columns
    median_imputer = SimpleImputer(strategy='median')

    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()

    X_train_imputed[numerical_cols] = median_imputer.fit_transform(X_train[numerical_cols])
    X_test_imputed[numerical_cols] = median_imputer.transform(X_test[numerical_cols])

    print(f"Missing values after imputation (Train): {pd.DataFrame(X_train_imputed).isnull().sum().sum()}")
    
    X_train_imputed.to_csv(X_TRAIN_MEDIAN_IMPUTED_FILE, index=False)
    X_test_imputed.to_csv(X_TEST_MEDIAN_IMPUTED_FILE, index=False)
    print(f"Median imputed data saved. Train: {X_TRAIN_MEDIAN_IMPUTED_FILE}, Test: {X_TEST_MEDIAN_IMPUTED_FILE}")
    print("--- Median Imputation Complete ---\n")
    return X_train_imputed, X_test_imputed