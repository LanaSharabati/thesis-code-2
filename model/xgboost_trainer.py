# -*- coding: utf-8 -*-
"""Trainer for the XGBoost model."""

import xgboost as xgb
from .base_model_trainer import BaseModelTrainer

def get_xgboost_trainer():
    """Returns a configured XGBoost trainer."""
    model = xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    params = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5, 7]
    }
    return BaseModelTrainer(model, params, "XGBoost")