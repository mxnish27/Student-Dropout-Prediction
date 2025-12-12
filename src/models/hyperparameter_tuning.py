import optuna
from optuna.samplers import TPESampler
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
import pandas as pd
import numpy as np
import mlflow
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """Hyperparameter tuning using Optuna"""
    
    def __init__(self, n_trials: int = 50, cv_folds: int = 5, random_state: int = 42):
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.best_params = {}
    
    def tune_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Tune XGBoost hyperparameters"""
        
        logger.info("Starting XGBoost hyperparameter tuning...")
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0, 5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'random_state': self.random_state,
                'eval_metric': 'logloss',
                'verbosity': 0
            }
            
            model = xgb.XGBClassifier(**params)
            
            skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
            
            return scores.mean()
        
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.random_state)
        )
        
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        logger.info(f"Best XGBoost F1 score: {study.best_value:.4f}")
        logger.info(f"Best XGBoost parameters: {study.best_params}")
        
        self.best_params['xgboost'] = study.best_params
        
        # Log to MLflow
        with mlflow.start_run(run_name="XGBoost_Tuning"):
            mlflow.log_params(study.best_params)
            mlflow.log_metric("best_f1_score", study.best_value)
        
        return study.best_params
    
    def tune_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Tune LightGBM hyperparameters"""
        
        logger.info("Starting LightGBM hyperparameter tuning...")
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'random_state': self.random_state,
                'verbose': -1
            }
            
            model = lgb.LGBMClassifier(**params)
            
            skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
            
            return scores.mean()
        
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.random_state)
        )
        
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        logger.info(f"Best LightGBM F1 score: {study.best_value:.4f}")
        logger.info(f"Best LightGBM parameters: {study.best_params}")
        
        self.best_params['lightgbm'] = study.best_params
        
        # Log to MLflow
        with mlflow.start_run(run_name="LightGBM_Tuning"):
            mlflow.log_params(study.best_params)
            mlflow.log_metric("best_f1_score", study.best_value)
        
        return study.best_params
    
    def get_best_params(self, model_name: str) -> Dict[str, Any]:
        """Get best parameters for a specific model"""
        return self.best_params.get(model_name, {})
