"""
Configuration file for storing file paths and constant values.
"""
from pathlib import Path

# Define the base directory of the project
BASE_DIR = Path(__file__).parent

# --- Input Data Paths ---
DATA_DIR = BASE_DIR / "data"
RAW_DATA_FILE = DATA_DIR / "fullData.csv"

# --- Intermediate (Processed) Data Paths ---
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True) # Create directory if it doesn't exist

PREPROCESSED_FILE = PROCESSED_DATA_DIR / "preprocessed_data.csv"
FEATURES_FILE = PROCESSED_DATA_DIR / "data_with_features.csv"
X_TRAIN_FILE, Y_TRAIN_FILE = PROCESSED_DATA_DIR / "X_train.csv", PROCESSED_DATA_DIR / "y_train.csv"
X_TEST_FILE, Y_TEST_FILE = PROCESSED_DATA_DIR / "X_test.csv", PROCESSED_DATA_DIR / "y_test.csv"
X_TRAIN_MEDIAN_IMPUTED_FILE = PROCESSED_DATA_DIR / "X_train_median_imputed.csv"
X_TEST_MEDIAN_IMPUTED_FILE = PROCESSED_DATA_DIR / "X_test_median_imputed.csv"
BALANCED_TRAIN_FILE = PROCESSED_DATA_DIR / "train_data_smote_balanced.csv"