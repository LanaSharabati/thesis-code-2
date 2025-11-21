"""
Component for data imputation and balancing.
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from collections import Counter
from config import X_TRAIN_MEDIAN_IMPUTED_FILE, X_TEST_MEDIAN_IMPUTED_FILE, BALANCED_TRAIN_FILE

def impute_and_balance(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame):
    """
    Performs median imputation and SMOTE balancing on the training data.
    """
    print("--- Starting Imputation and Balancing ---")

    # 1. Median Imputation
    print(f"Missing values before imputation (Train): {X_train.isnull().sum().sum()}")
    numerical_cols = X_train.select_dtypes(include=np.number).columns
    median_imputer = SimpleImputer(strategy='median')

    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()

    X_train_imputed[numerical_cols] = median_imputer.fit_transform(X_train[numerical_cols])
    X_test_imputed[numerical_cols] = median_imputer.transform(X_test[numerical_cols])

    print(f"Missing values after imputation (Train): {pd.DataFrame(X_train_imputed).isnull().sum().sum()}")
    X_train_imputed = pd.DataFrame(X_train_imputed, columns=X_train.columns)
    X_test_imputed = pd.DataFrame(X_test_imputed, columns=X_test.columns)
    X_train_imputed.to_csv(X_TRAIN_MEDIAN_IMPUTED_FILE, index=False)
    X_test_imputed.to_csv(X_TEST_MEDIAN_IMPUTED_FILE, index=False)
    print("Median imputation complete and files saved.")

    # 2. SMOTE Balancing (only on training data)
    print(f"Class distribution before SMOTE: {Counter(y_train)}")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train_imputed, y_train)
    print(f"Class distribution after SMOTE: {Counter(y_res)}")

    balanced_df = pd.concat([X_res, y_res], axis=1)
    balanced_df.to_csv(BALANCED_TRAIN_FILE, index=False)
    print(f"SMOTE-balanced training data saved to: {BALANCED_TRAIN_FILE}")
    print("--- Imputation and Balancing Complete ---\n")
    return X_res, y_res, X_test_imputed