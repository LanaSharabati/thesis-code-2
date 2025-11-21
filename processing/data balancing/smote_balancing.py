"""
Component for over-sampling using SMOTE.
"""
import pandas as pd
from imblearn.over_sampling import SMOTE
from collections import Counter
from config import BALANCED_TRAIN_FILE

def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> (pd.DataFrame, pd.Series):
    """
    Applies SMOTE to balance the training data.
    """
    print("--- Starting SMOTE Balancing ---")
    print(f"Class distribution before SMOTE: {Counter(y_train)}")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"Class distribution after SMOTE: {Counter(y_res)}")

    pd.concat([X_res, y_res], axis=1).to_csv(BALANCED_TRAIN_FILE, index=False)
    print(f"SMOTE-balanced training data saved to: {BALANCED_TRAIN_FILE}")
    print("--- SMOTE Balancing Complete ---\n")
    return X_res, y_res