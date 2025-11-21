# -*- coding: utf-8 -*-
"""
This script contains the base class for training and tuning models.
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV

class BaseModelTrainer:
    """A base trainer that handles GridSearchCV for any given model."""

    def __init__(self, model, params, model_name):
        self.model = model
        self.params = params
        self.model_name = model_name
        self.grid_search = None

    def train(self, X_train, y_train):
        """
        Performs hyperparameter tuning using GridSearchCV.
        """
        print(f"\n--- Tuning {self.model_name} ---")
        self.grid_search = GridSearchCV(self.model, self.params, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
        self.grid_search.fit(X_train, y_train)

        print(f"Best Score (Accuracy) for {self.model_name}: {self.grid_search.best_score_:.4f}")
        print(f"Best Parameters for {self.model_name}: {self.grid_search.best_params_}")

    def get_best_estimator(self):
        """Returns the best estimator found by GridSearchCV."""
        return self.grid_search.best_estimator_

    def get_best_score(self):
        """Returns the best score found by GridSearchCV."""
        return self.grid_search.best_score_