# -*- coding: utf-8 -*-
"""
Main pipeline script to run the entire end-to-end workflow.
From raw data to trained models.
"""
import pandas as pd

# Import all processing components

from processing.imputation_balancing import impute_and_balance

# Import model trainers
# Note: You would add the other trainers here as you create them
from models.random_forest_trainer import get_random_forest_trainer
#from models.xgboost_trainer import get_xgboost_trainer
# from models.lightgbm_trainer import get_lightgbm_trainer
# from models.logistic_regression_trainer import get_logistic_regression_trainer
# from models.mlp_trainer import get_mlp_trainer

def main_pipeline():
    """Orchestrates the full data processing and model training pipeline."""

    # Step 5: Impute missing values and balance the training data
    X_train_final, y_train_final, X_test_imputed = impute_and_balance(X_train, y_train, X_test)

    # --- Model Training Phase ---
    print("--- Starting Model Training and Hyperparameter Tuning ---")
    trainer_getters = [
        get_random_forest_trainer,
    ]

    results_summary = {}
    for get_trainer in trainer_getters:
        trainer = get_trainer()
        trainer.train(X_train_final, y_train_final)
        results_summary[trainer.model_name] = {'best_score': trainer.get_best_score(), 'best_params': trainer.grid_search.best_params_}

    print("\n--- Hyperparameter Tuning Summary ---")
    summary_df = pd.DataFrame.from_dict(results_summary, orient='index')
    summary_df = summary_df.sort_values(by='best_score', ascending=False)
    print(summary_df)
    print("\n--- Full Pipeline Finished Successfully! ---")

if __name__ == "__main__":
    main_pipeline()