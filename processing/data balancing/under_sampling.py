"""
Component for under-sampling the majority class.
"""
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter

def apply_random_under_sampling(X_train: pd.DataFrame, y_train: pd.Series) -> (pd.DataFrame, pd.Series):
    """
    Applies RandomUnderSampler to balance the training data.
    """
    print("--- Starting Random Under-sampling ---")
    print(f"Class distribution before under-sampling: {Counter(y_train)}")
    rus = RandomUnderSampler(random_state=42)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    print(f"Class distribution after under-sampling: {Counter(y_res)}")
    print("--- Random Under-sampling Complete ---\n")
    return X_res, y_res