"""
Component for creating new features.
"""
import pandas as pd
from Bio.Align import substitution_matrices
from sklearn.preprocessing import LabelEncoder
from config import FEATURES_FILE

def get_blosum_score(row, blosum_matrix):
    """Calculates the BLOSUM62 substitution score for a mutation."""
    aa1, aa2 = row["amino_acid"], row["mutation"]
    if not isinstance(aa1, str) or not isinstance(aa2, str):
        return 0
    try:
        return blosum_matrix[aa1.upper(), aa2.upper()]
    except KeyError:
        return 0  # Return 0 if the amino acid pair is not in the matrix

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers new features (BLOSUM score, one-hot encoding, integer encoding).
    Saves the data with new features to a CSV file.
    """
    print("--- Starting Feature Engineering ---")
    new_feature_data = data.copy()

    # 1. Add BLOSUM score
    blosum62 = substitution_matrices.load("BLOSUM62")
    new_feature_data["blosum_score"] = new_feature_data.apply(lambda row: get_blosum_score(row, blosum62), axis=1)
    print("BLOSUM score feature added.")

    # 2. One-hot encode 'amino_acid'
    amino_acid_encoded = pd.get_dummies(new_feature_data['amino_acid'], prefix='amino_acid', dtype=int)
    new_feature_data = pd.concat([new_feature_data, amino_acid_encoded], axis=1)
    print("One-hot encoding for 'amino_acid' applied.")

    # 3. Add relative position feature
    # This normalizes the position of the mutation within the protein's length.

    new_feature_data['relative_position'] = new_feature_data['affected_amino_acid_position'] / new_feature_data['protein_length']
    # Drop the original columns as their information is now captured
    new_feature_data.drop(columns=['affected_amino_acid_position'], inplace=True)
    print("Relative position feature added and original position/length columns dropped.")
    
    # 4. Integer encode 'mutation'
    label_encoder = LabelEncoder()
    new_feature_data['mutation_encoded'] = label_encoder.fit_transform(new_feature_data['mutation'])
    print("Integer encoding for 'mutation' applied.")

    # 5. Save the data with new features
    new_feature_data.to_csv(FEATURES_FILE, index=False)
    print(f"Data with new features saved to: {FEATURES_FILE}")
    print("--- Feature Engineering Complete ---\n")

    return new_feature_data