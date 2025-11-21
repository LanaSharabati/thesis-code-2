"""
Main pipeline script to run the entire data analysis workflow.
"""
import pandas as pd
from config import PREPROCESSED_FILE, X_TRAIN_FILE, X_TEST_FILE, Y_TRAIN_FILE, Y_TEST_FILE
from processing.feature_engineering import engineer_features
from processing.data_splitter import split_data
from processing.feature_selection import select_features


# (similar imports for lightgbm, logistic regression, and mlp would be here)

# For demonstration, I'll just use the two I created.

 
def run_pipeline():
    """Orchestrates the data processing pipeline."""

    # Step 1: Load the preprocessed data
    print(f"--- Loading data from: {PREPROCESSED_FILE} ---")
    preprocessed_data = pd.read_csv(PREPROCESSED_FILE)
    print("Data loaded successfully.\n")

    # Step 2: Engineer new features
    data_with_features = engineer_features(preprocessed_data)

    # Step 3: Perform feature selection on the entire dataset
    data_with_selected_features = select_features(data_with_features)
 
    # Step 4: Split the data with selected features into training and testing sets
    X_train, X_test, y_train, y_test = split_data(data_with_selected_features)
 
    # Step 5: Save the final training and testing sets
    print("--- Saving Final Train and Test Sets ---")
    X_train.to_csv(X_TRAIN_FILE, index=False)
    X_test.to_csv(X_TEST_FILE, index=False)
    y_train.to_csv(Y_TRAIN_FILE, index=False)
    y_test.to_csv(Y_TEST_FILE, index=False)
    print(f"X_train saved to: {X_TRAIN_FILE}")
    print(f"X_test saved to: {X_TEST_FILE}")
    print("--- Files Saved Successfully ---\n")
    # # Step 5: Impute missing values (using median imputation as the default)
    # X_train_imputed, X_test_imputed = apply_median_imputation(X_train, X_test)
 
    # # Step 6: Balance the training data (using SMOTE as the default)
    # X_train_final, y_train_final = apply_smote(X_train_imputed, y_train)
 
    # # Step 7: Train and tune models
    # print("--- Starting Model Training and Hyperparameter Tuning ---")
    
    # # List of trainer getters
    # trainer_getters = [
    #     get_random_forest_trainer,
    #     get_xgboost_trainer,
    #     # get_lightgbm_trainer,
    #     # get_logistic_regression_trainer,
    #     # get_mlp_trainer
    # ]
    
    # best_estimators = {}
    # results_summary = {}
    
    # for get_trainer in trainer_getters:
    #     trainer = get_trainer()
    #     trainer.train(X_train_final, y_train_final)
    #     best_estimators[trainer.model_name] = trainer.get_best_estimator()
    #     results_summary[trainer.model_name] = {'best_score': trainer.get_best_score(), 'best_params': trainer.grid_search.best_params_}
    
    # print("\n--- Hyperparameter Tuning Summary ---")
    # summary_df = pd.DataFrame.from_dict(results_summary, orient='index')
    # summary_df = summary_df.sort_values(by='best_score', ascending=False)
    # print(summary_df)
    
    # print("--- Pipeline Finished Successfully! ---")
    # print(f"Final balanced training features shape: {X_train_final.shape}")
    # print(f"Final test features shape: {X_test_imputed.shape}")
 
if __name__ == "__main__":
    run_pipeline()