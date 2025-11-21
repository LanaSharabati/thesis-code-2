"""
Component for KNN imputation.
"""
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

def apply_knn_imputation(X_train: pd.DataFrame, X_test: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    """
    Performs KNN imputation on numerical columns.
    """
    print("--- Starting KNN Imputation ---")
    numerical_cols = X_train.select_dtypes(include=np.number).columns
    knn_imputer = KNNImputer(n_neighbors=5)

    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()

    X_train_imputed[numerical_cols] = knn_imputer.fit_transform(X_train[numerical_cols])
    X_test_imputed[numerical_cols] = knn_imputer.transform(X_test[numerical_cols])
    print("--- KNN Imputation Complete ---\n")
    return X_train_imputed, X_test_imputed