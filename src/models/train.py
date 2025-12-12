import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, StratifiedKFold
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Any, Tuple
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import joblib
import logging
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and evaluate ML models with MLflow tracking"""
    
    def __init__(self, experiment_name: str, tracking_uri: str = None):
        self.experiment_name = experiment_name
        
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        
        mlflow.set_experiment(experiment_name)
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.best_model_name = None
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     X_val: pd.DataFrame, y_val: pd.Series,
                     params: Dict[str, Any] = None) -> xgb.XGBClassifier:
        """Train XGBoost model"""
        
        if params is None:
            params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'eval_metric': 'logloss'
            }
        
        with mlflow.start_run(run_name="XGBoost"):
            logger.info("Training XGBoost model...")
            
            # Log parameters
            mlflow.log_params(params)
            
            # Train model
            model = xgb.XGBClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            # Evaluate
            metrics = self._evaluate_model(model, X_train, y_train, X_val, y_val)
            
            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log model
            mlflow.xgboost.log_model(model, "model")
            
            # Log feature importance
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            feature_importance.to_csv('feature_importance_xgb.csv', index=False)
            mlflow.log_artifact('feature_importance_xgb.csv')
            
            logger.info(f"XGBoost - Val F1: {metrics['val_f1']:.4f}, Val AUC: {metrics['val_auc']:.4f}")
            
            self.models['xgboost'] = model
            
            if metrics['val_f1'] > self.best_score:
                self.best_score = metrics['val_f1']
                self.best_model = model
                self.best_model_name = 'xgboost'
            
            return model
    
    def train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                      X_val: pd.DataFrame, y_val: pd.Series,
                      params: Dict[str, Any] = None) -> lgb.LGBMClassifier:
        """Train LightGBM model"""
        
        if params is None:
            params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'num_leaves': 31,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'verbose': -1
            }
        
        with mlflow.start_run(run_name="LightGBM"):
            logger.info("Training LightGBM model...")
            
            # Log parameters
            mlflow.log_params(params)
            
            # Train model
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
            
            # Evaluate
            metrics = self._evaluate_model(model, X_train, y_train, X_val, y_val)
            
            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log model
            mlflow.lightgbm.log_model(model, "model")
            
            # Log feature importance
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            feature_importance.to_csv('feature_importance_lgb.csv', index=False)
            mlflow.log_artifact('feature_importance_lgb.csv')
            
            logger.info(f"LightGBM - Val F1: {metrics['val_f1']:.4f}, Val AUC: {metrics['val_auc']:.4f}")
            
            self.models['lightgbm'] = model
            
            if metrics['val_f1'] > self.best_score:
                self.best_score = metrics['val_f1']
                self.best_model = model
                self.best_model_name = 'lightgbm'
            
            return model
    
    def _evaluate_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                       X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """Evaluate model and return metrics"""
        
        # Training predictions
        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        
        # Validation predictions
        y_val_pred = model.predict(X_val)
        y_val_proba = model.predict_proba(X_val)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'train_precision': precision_score(y_train, y_train_pred, zero_division=0),
            'train_recall': recall_score(y_train, y_train_pred, zero_division=0),
            'train_f1': f1_score(y_train, y_train_pred, zero_division=0),
            'train_auc': roc_auc_score(y_train, y_train_proba),
            'val_accuracy': accuracy_score(y_val, y_val_pred),
            'val_precision': precision_score(y_val, y_val_pred, zero_division=0),
            'val_recall': recall_score(y_val, y_val_pred, zero_division=0),
            'val_f1': f1_score(y_val, y_val_pred, zero_division=0),
            'val_auc': roc_auc_score(y_val, y_val_proba)
        }
        
        return metrics
    
    def evaluate_on_test(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate best model on test set"""
        
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        with mlflow.start_run(run_name=f"{self.best_model_name}_test_evaluation"):
            logger.info(f"Evaluating {self.best_model_name} on test set...")
            
            # Predictions
            y_pred = self.best_model.predict(X_test)
            y_proba = self.best_model.predict_proba(X_test)[:, 1]
            
            # Metrics
            test_metrics = {
                'test_accuracy': accuracy_score(y_test, y_pred),
                'test_precision': precision_score(y_test, y_pred, zero_division=0),
                'test_recall': recall_score(y_test, y_pred, zero_division=0),
                'test_f1': f1_score(y_test, y_pred, zero_division=0),
                'test_auc': roc_auc_score(y_test, y_proba)
            }
            
            # Log metrics
            for metric_name, metric_value in test_metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Classification report
            report = classification_report(y_test, y_pred, target_names=['Not Dropout', 'Dropout'])
            
            logger.info(f"\nTest Metrics:\n{json.dumps(test_metrics, indent=2)}")
            logger.info(f"\nConfusion Matrix:\n{cm}")
            logger.info(f"\nClassification Report:\n{report}")
            
            # Save confusion matrix
            cm_df = pd.DataFrame(cm, 
                                index=['Actual Not Dropout', 'Actual Dropout'],
                                columns=['Predicted Not Dropout', 'Predicted Dropout'])
            cm_df.to_csv('confusion_matrix.csv')
            mlflow.log_artifact('confusion_matrix.csv')
            
            # Save classification report
            with open('classification_report.txt', 'w') as f:
                f.write(report)
            mlflow.log_artifact('classification_report.txt')
            
            return {
                'metrics': test_metrics,
                'confusion_matrix': cm,
                'classification_report': report
            }
    
    def save_best_model(self, path: str):
        """Save the best model to disk"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.best_model, path)
        logger.info(f"Best model ({self.best_model_name}) saved to {path}")
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'best_score': self.best_score,
            'model_type': type(self.best_model).__name__
        }
        
        metadata_path = path.parent / 'model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model metadata saved to {metadata_path}")
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                      model, cv: int = 5) -> Dict[str, float]:
        """Perform cross-validation"""
        
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        cv_results = {}
        
        for score in scoring:
            scores = cross_val_score(model, X, y, cv=skf, scoring=score, n_jobs=-1)
            cv_results[f'cv_{score}_mean'] = scores.mean()
            cv_results[f'cv_{score}_std'] = scores.std()
        
        logger.info(f"Cross-validation results:\n{json.dumps(cv_results, indent=2)}")
        
        return cv_results
