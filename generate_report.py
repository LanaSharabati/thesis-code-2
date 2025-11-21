# -*- coding: utf-8 -*-
"""
This script is used for generating reports and visualizations from the data.
"""
import pandas as pd
from config import RAW_DATA_FILE, X_TRAIN_FILE
from info.visualizer import set_visualization_style, plot_class_distribution, plot_missingness_heatmap, plot_feature_distribution

def generate_raw_data_report():
    """
    Loads the raw data, prints a distribution report for the target class,
    and generates a visualization.
    """
    print("--- Generating Report for Raw Data ---")

    # 1. Initialize the visualization style
    set_visualization_style()

    # 2. Load the raw data
    print(f"Loading raw data from: {RAW_DATA_FILE}")
    raw_data = pd.read_csv(RAW_DATA_FILE)

    # 3. Print the distribution report to the console
    print("\n--- Raw Data Class Distribution Report ---")
    print(raw_data['germline_classification'].value_counts())

    # 4. Generate and save the distribution plot
    plot_class_distribution(raw_data, 'germline_classification')

def generate_merged_data_report():
    """
    Loads raw data, applies the initial class merging from phase one,
    and generates a visualization of the distribution.
    """
    print("\n--- Generating Report for Merged Data (Phase One) ---")
    set_visualization_style()
    
    # 1. Load the raw data
    raw_data = pd.read_csv(RAW_DATA_FILE)
    
    # 2. Apply the same class mapping as in data_preprocessing.py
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
    raw_data['germline_classification'] = raw_data['germline_classification'].map(class_mapping)
    print("Class distribution after merging:\n", raw_data['germline_classification'].value_counts())

    # 3. Generate and save the plot
    plot_class_distribution(raw_data, 'germline_classification')

def generate_filtered_data_report():
    """
    Loads raw data, merges classes, filters to the two main classes,
    and generates a visualization of the final binary distribution.
    """
    print("\n--- Generating Report for Filtered Binary Data ---")
    set_visualization_style()

    # 1. Load the raw data
    raw_data = pd.read_csv(RAW_DATA_FILE)
    process_data = raw_data.copy()

    # 2. Apply the class mapping
    class_mapping = {
        'Likely benign': 'Benign/Likely benign', 'Benign': 'Benign/Likely benign',
        'Benign/Likely benign': 'Benign/Likely benign',
        'Likely pathogenic': 'Pathogenic/Likely pathogenic', 'Pathogenic': 'Pathogenic/Likely pathogenic',
        'Pathogenic/Likely pathogenic': 'Pathogenic/Likely pathogenic',
        'Uncertain significance': 'Uncertain significance',
        'Conflicting classifications of pathogenicity': 'Conflicting classifications of pathogenicity'
    }
    process_data['germline_classification'] = process_data['germline_classification'].map(class_mapping)

    # 3. Filter to keep only the two main classes for binary classification
    process_data_filtered = process_data[process_data['germline_classification'].isin(['Benign/Likely benign', 'Pathogenic/Likely pathogenic'])].copy()
    print("Class distribution after filtering for binary classification:\n", process_data_filtered['germline_classification'].value_counts())

    # 4. Generate and save the plot using the string labels for clarity
    plot_class_distribution(process_data_filtered, 'germline_classification')

def generate_missingness_heatmap_report():
    """
    Loads the raw data and generates a heatmap to visualize missing values.
    """
    print("\n--- Generating Missingness Heatmap for Raw Data ---")
    set_visualization_style()

    # 1. Load the raw data
    raw_data = pd.read_csv(RAW_DATA_FILE)
    print(f"Loaded raw data with shape: {raw_data.shape}")

    # 2. Generate and save the missingness heatmap
    plot_missingness_heatmap(raw_data, title="Missing Data in Raw Dataset")

def generate_training_data_distribution_report():
    """
    Loads the training data and generates distribution plots for all numerical features,
    treating PTM columns as categorical.
    """
    print("\n--- Generating Distribution Plots for Training Data ---")
    set_visualization_style()

    # 1. Load the training data
    print(f"Loading training data from: {X_TRAIN_FILE}")
    try:
        X_train = pd.read_csv(X_TRAIN_FILE)
    except FileNotFoundError:
        print(f"Error: Training data file not found at {X_TRAIN_FILE}. Please run the main pipeline first.")
        return

    # 2. Define PTM columns to be treated as categorical
    ptm_columns = [
        'ptm_phosphorylation',
        'ptm_Glycosylation',
        'ptm_Ubiquitination',
        'ptm_SUMOylation',
        'ptm_Acetylation',
        'ptm_Methylation',
        'ptm_Pyrrolidone_carboxylic_acid',
        'ptm_Palmitoylation',
        'ptm_Hydroxylation'
    ]

    # 3. Get all numerical columns from the training data
    numerical_features = X_train.select_dtypes(include=['number']).columns

    # 4. Loop through features and generate the appropriate plot
    for feature in numerical_features:
        print(f"Generating plot for feature: {feature}")
        # Treat PTM columns and one-hot encoded amino acid columns as categorical
        if feature in ptm_columns or feature.startswith('amino_acid_'):
            # Plot as a categorical feature (count plot)
            plot_class_distribution(X_train, feature)
        else:
            # Plot as a continuous numerical feature (histogram)
            plot_feature_distribution(X_train, feature)

if __name__ == "__main__":
    # generate_raw_data_report() # You can run the raw report
    # generate_merged_data_report() # Or run the merged report
    # generate_filtered_data_report() # Run the final filteredreport
    # generate_missingness_heatmap_report() # Run the missingness heatmap report
    generate_training_data_distribution_report() # Run the training data distribution report