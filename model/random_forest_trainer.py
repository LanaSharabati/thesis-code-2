# -*- coding: utf-8 -*-
"""Trainer for the RandomForest model."""

from sklearn.ensemble import RandomForestClassifier
from .base_model_trainer import BaseModelTrainer

def get_random_forest_trainer():
    """Returns a configured RandomForest trainer."""
    model = RandomForestClassifier(random_state=42)
    params = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    return BaseModelTrainer(model, params, "RandomForest")