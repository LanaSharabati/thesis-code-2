"""
Component for splitting the data into training and testing sets.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

def split_data(data_with_features: pd.DataFrame):
    """
    Splits the data into training and testing sets.

    Args:
        data_with_features (pd.DataFrame): The DataFrame containing features and the target.

    Returns:
        tuple: A tuple containing X_train, X_test, y_train, y_test.
    """
    print("--- Starting Data Splitting ---")
    X = data_with_features.select_dtypes(include=['number', 'bool']).drop(columns=['germline_classification_binary'])
    y = data_with_features['germline_classification_binary']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Testing set shape: X_test={X_test.shape}, y_test={y_test.shape}")
    print("--- Data Splitting Complete ---\n")
    return X_train, X_test, y_train, y_test