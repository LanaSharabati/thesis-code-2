"""
Component for loading and preprocessing the raw data.
"""
import pandas as pd
from config import RAW_DATA_FILE, PREPROCESSED_FILE

def preprocess_data():
    """
    Loads raw data, maps classes to binary, and performs initial cleaning.
    Saves the preprocessed data to a new CSV file.
    """
    print("--- Starting Data Preprocessing ---")
    data = pd.read_csv(RAW_DATA_FILE)
    process_data = data.copy()

    # 1. Map classes to 'Benign/Likely benign' and 'Pathogenic/Likely pathogenic'
    class_mapping = {
        'Likely benign': 'Benign/Likely benign',
        'Benign': 'Benign/Likely benign',
        'Benign/Likely benign': 'Benign/Likely benign',
        'Likely pathogenic': 'Pathogenic/Likely pathogenic',
        'Pathogenic': 'Pathogenic/Likely pathogenic',
        'Pathogenic/Likely pathogenic': 'Pathogenic/Likely pathogenic',
        'Uncertain significance': 'Uncertain significance',
        'Conflicting classifications of pathogenicity': 'Conflicting classifications of pathogenicity'
    }
    process_data['germline_classification'] = process_data['germline_classification'].map(class_mapping)

    # 2. Filter to keep only the two main classes
    process_data_filtered = process_data[process_data['germline_classification'].isin(['Benign/Likely benign', 'Pathogenic/Likely pathogenic'])].copy()

    # 3. Create binary target column
    binary_mapping = {
        'Benign/Likely benign': 0,
        'Pathogenic/Likely pathogenic': 1
    }
    process_data_filtered['germline_classification_binary'] = process_data_filtered['germline_classification'].map(binary_mapping)
    print(f"Class distribution:\n{process_data_filtered['germline_classification_binary'].value_counts()}")

    # 4. Drop irrelevant identifier columns
    process_data_filtered.drop(columns=['VariationID', 'AlleleID(s)', 'entry_name', 'rs'], inplace=True)

    # 5. Drop rows with missing values in critical score columns
    columns_to_check_missing = ['flDPnn_score', 'DRNApredDNAscore', 'DRNApredRNAscore']
    process_data_filtered.dropna(subset=columns_to_check_missing, inplace=True)
    print(f"Shape after dropping rows with missing scores: {process_data_filtered.shape}")

    # 6. Drop columns with excessive missing values or low relevance
    columns_to_drop = ['SGDP_PRJ', 'TOMMO', 'AF_ESP', 'AF_1000G', 'AF_EXAC', 'Estonian', 'FINRISK']
    process_data_filtered.drop(columns=columns_to_drop, inplace=True)

    # 7. Save the preprocessed data
    process_data_filtered.to_csv(PREPROCESSED_FILE, index=False)
    print(f"Preprocessed data saved to: {PREPROCESSED_FILE}")
    print("--- Data Preprocessing Complete ---\n")

    return process_data_filtered