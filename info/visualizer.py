# -*- coding: utf-8 -*-
"""
Visualization module - Thesis-ready version
Using the "Viridis" color palette for scientific clarity and accessibility.
This version ensures all chart backgrounds are white and all axis/title text is black.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

# --- Style Configuration for Light Mode with Viridis Palette ---

def set_visualization_style():
    """
    Sets a definitive light-mode style using the Viridis color palette.
    This style is perceptually uniform, colorblind-friendly, and ideal for
    scientific publications. It forces a white background and black text.
    """
    sns.set_style('whitegrid') # A grid on a white background

    # --- Using the Viridis Palette ---
    # This is a scientifically-designed palette that is visually appealing,
    # perceptually uniform, and friendly to all forms of colorblindness.
    # We get 6 distinct colors from the colormap to form our palette.
    viridis_palette = plt.get_cmap('viridis', 6).colors
    sns.set_palette(viridis_palette)

    # --- Explicitly setting all colors for a light theme ---
    plt.rcParams.update({
        # Background Colors
        'figure.facecolor': 'white', # Background of the entire output image
        'axes.facecolor': 'white',   # Background of the plotting area

        # Text Colors
        'text.color': 'black',          # Default text color
        'axes.labelcolor': 'black',     # Color for x and y labels
        'xtick.color': 'black',         # Color for x-axis tick marks and labels
        'ytick.color': 'black',         # Color for y-axis tick marks and labels
        
        # Axes and Grid Colors
        'axes.edgecolor': 'black',      # Color of the plot border
        'grid.color': '#DDDDDD',      # Light grey for grid lines
        
        # Font Sizes and Weights for clarity
        'figure.titlesize': 18,
        'figure.titleweight': 'bold',
        'axes.titlesize': 16,
        'axes.titleweight': 'bold',
        'axes.labelsize': 14,
        
        # Legend Style
        'legend.facecolor': 'white',
        'legend.edgecolor': 'black',
    })
    print("--- Light mode visualization style has been set with VIRIDIS palette. ---")
    print("--- Backgrounds: WHITE / Axis & Title Text: BLACK ---")

# --- Save Function ---

def save_plot(fig, file_name: str, directory: str = "plots"):
    """Saves the given matplotlib figure to a specified file."""
    output_dir = Path(directory)
    output_dir.mkdir(exist_ok=True)
    path = output_dir / file_name
    # The facecolor is re-asserted here to guarantee a white background on save
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Plot saved to: {path}")
    plt.close(fig)

# --- Plotting Functions ---

def plot_feature_distribution(data: pd.DataFrame, feature_name: str):
    """Plots and saves the distribution of a single feature."""
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.histplot(data[feature_name], kde=True, ax=ax)
    ax.set_title(f'Distribution of {feature_name}')
    ax.set_xlabel(feature_name)
    ax.set_ylabel('Frequency')
    save_plot(fig, f'{feature_name}_distribution.png')

def plot_correlation_heatmap(data: pd.DataFrame):
    """Plots and saves a correlation heatmap of numerical features."""
    numerical_data = data.select_dtypes(include=['number'])
    corr_matrix = numerical_data.corr()
    fig, ax = plt.subplots(figsize=(20, 16))
    # Using 'viridis' for the heatmap itself is also a great choice
    sns.heatmap(corr_matrix, annot=False, cmap='viridis', ax=ax)
    ax.set_title('Correlation Matrix of Numerical Features')
    save_plot(fig, 'correlation_heatmap.png')

def plot_feature_importance(importances: pd.DataFrame, top_n: int = 20):
    """Plots and saves the top N most important features."""
    top_features = importances.head(top_n)
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.barplot(x='Importance', y='Feature', data=top_features, ax=ax)
    ax.set_title(f'Top {top_n} Feature Importances')
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Feature')

    # Annotate bars with black text on a white background
    for p in ax.patches:
        ax.annotate(f'{p.get_width():.3f}',
                    (p.get_width(), p.get_y() + p.get_height() / 2.),
                    ha='left', va='center',
                    xytext=(5, 0), textcoords='offset points',
                    color='black',
                    weight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', pad=2))
    save_plot(fig, 'feature_importances.png')

def plot_class_distribution(data: pd.DataFrame, column_name: str):
    """Plots and saves the distribution of a categorical feature."""
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.countplot(y=data[column_name], ax=ax, order=data[column_name].value_counts().index)
    ax.set_title(f'Distribution of {column_name}')
    ax.set_xlabel('Count')
    ax.set_ylabel(column_name)

    # Annotate bars with black text on a white background
    for p in ax.patches:
        ax.annotate(f'{int(p.get_width())}',
                    (p.get_width(), p.get_y() + p.get_height() / 2.),
                    ha='left', va='center',
                    xytext=(5, 0), textcoords='offset points',
                    color='black',
                    weight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', pad=2))
    save_plot(fig, f'{column_name}_distribution.png')

def plot_missingness_heatmap(data: pd.DataFrame, title: str = "Missing Data Heatmap"):
    """
    Generates and saves a heatmap to visualize the pattern of missing values.
    """
    fig, ax = plt.subplots(figsize=(20, 10))
    # Use a simple colormap: yellow for missing (True), purple for present (False)
    sns.heatmap(data.isnull(), cbar=False, cmap='viridis', yticklabels=False, ax=ax)
    ax.set_title(title)
    # Create a filename from the title
    file_name = title.lower().replace(" ", "_") + ".png"
    save_plot(fig, file_name)
