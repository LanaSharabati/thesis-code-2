"""
Component for selecting features and dropping redundant ones.
"""
import pandas as pd

def select_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Performs feature selection by dropping low-variance and highly correlated columns.

    Args:
        data (pd.DataFrame): The dataframe to perform feature selection on.

    Returns:
        pd.DataFrame: The dataframe with selected features.
    """
    print("--- Starting Feature Selection ---")
    
    # 1. Drop low-variance 'ptm_phosphorylation' column
    cols_to_drop_variance = ['ptm_phosphorylation']
    data = data.drop(columns=cols_to_drop_variance, errors='ignore')
    print(f"Dropped low-variance columns: {cols_to_drop_variance}")

    # 2. Drop highly correlated allele frequency columns
    allele_freq_cols_to_drop = [
        'ExAC', '1000Genomes_30X', 'GnomAD_exomes', 'TOPMED', 'GnomAD_genomes'
    ]
    data = data.drop(columns=allele_freq_cols_to_drop, errors='ignore')
    print(f"Dropped highly correlated allele frequency columns: {allele_freq_cols_to_drop}")

    print(f"Remaining features after selection: {data.shape[1]}")
    print("--- Feature Selection Complete ---\n")

    return data