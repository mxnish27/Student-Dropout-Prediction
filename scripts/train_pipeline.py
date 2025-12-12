import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from src.config import config
from src.data.data_loader import DataLoader, split_data
from src.data.preprocessing import DataPreprocessor, clean_data, create_features
from src.features.feature_engineering import FeatureEngineer
from src.models.train import ModelTrainer
from src.models.hyperparameter_tuning import HyperparameterTuner
import logging
import mlflow

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline"""
    
    logger.info("="*80)
    logger.info("STUDENT DROPOUT PREDICTION - TRAINING PIPELINE")
    logger.info("="*80)
    
    # 1. Load Data
    logger.info("\n[STEP 1] Loading data...")
    data_loader = DataLoader(config.raw_data_dir / "student_data.csv")
    df = data_loader.load_data()
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Target distribution:\n{df['Target'].value_counts()}")
    
    # 2. Clean Data
    logger.info("\n[STEP 2] Cleaning data...")
    df_clean = clean_data(df)
    
    # 3. Feature Engineering
    logger.info("\n[STEP 3] Creating features...")
    df_features = create_features(df_clean)
    
    # 4. Split Data
    logger.info("\n[STEP 4] Splitting data...")
    train_df, val_df, test_df = split_data(
        df_features,
        target_col='Target',
        test_size=config.get('data.test_size', 0.2),
        val_size=config.get('data.validation_size', 0.1),
        random_state=config.get('data.random_state', 42)
    )
    
    # 5. Preprocessing
    logger.info("\n[STEP 5] Preprocessing data...")
    
    # Get feature lists from config
    numerical_features = config.get('features.numerical_features', [])
    categorical_features = config.get('features.categorical_features', [])
    
    # Add engineered features to numerical features
    engineered_features = [
        '1st_sem_approval_rate', '2nd_sem_approval_rate', 'avg_grade',
        'total_units_enrolled', 'total_units_approved', 'total_evaluations'
    ]
    numerical_features.extend(engineered_features)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Fit on training data
    X_train, y_train = preprocessor.fit_transform(
        train_df, numerical_features, categorical_features, 'Target'
    )
    
    # Transform validation and test data
    X_val, y_val = preprocessor.transform(val_df, 'Target')
    X_test, y_test = preprocessor.transform(test_df, 'Target')
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Validation set: {X_val.shape}")
    logger.info(f"Test set: {X_test.shape}")
    
    # Save preprocessor
    preprocessor_path = config.models_dir / "preprocessor.pkl"
    preprocessor.save(preprocessor_path)
    
    # 6. Advanced Feature Engineering
    logger.info("\n[STEP 6] Advanced feature engineering...")
    feature_engineer = FeatureEngineer()
    
    X_train = feature_engineer.create_interaction_features(X_train)
    X_train = feature_engineer.create_aggregate_features(X_train)
    
    X_val = feature_engineer.create_interaction_features(X_val)
    X_val = feature_engineer.create_aggregate_features(X_val)
    
    X_test = feature_engineer.create_interaction_features(X_test)
    X_test = feature_engineer.create_aggregate_features(X_test)
    
    logger.info(f"Final feature count: {X_train.shape[1]}")
    
    # 7. Hyperparameter Tuning (Optional)
    tune_hyperparameters = config.get('hyperparameter_tuning.enabled', False)
    
    if tune_hyperparameters:
        logger.info("\n[STEP 7] Hyperparameter tuning...")
        tuner = HyperparameterTuner(
            n_trials=config.get('hyperparameter_tuning.n_trials', 50),
            cv_folds=config.get('hyperparameter_tuning.cv_folds', 5)
        )
        
        xgb_params = tuner.tune_xgboost(X_train, y_train)
        lgb_params = tuner.tune_lightgbm(X_train, y_train)
    else:
        logger.info("\n[STEP 7] Using default hyperparameters...")
        xgb_params = config.get('models.xgboost')
        lgb_params = config.get('models.lightgbm')
    
    # 8. Model Training
    logger.info("\n[STEP 8] Training models...")
    
    trainer = ModelTrainer(
        experiment_name=config.mlflow_experiment_name,
        tracking_uri=config.mlflow_tracking_uri
    )
    
    # Train XGBoost
    xgb_model = trainer.train_xgboost(X_train, y_train, X_val, y_val, xgb_params)
    
    # Train LightGBM
    lgb_model = trainer.train_lightgbm(X_train, y_train, X_val, y_val, lgb_params)
    
    # 9. Model Evaluation
    logger.info("\n[STEP 9] Evaluating best model on test set...")
    test_results = trainer.evaluate_on_test(X_test, y_test)
    
    # 10. Save Best Model
    logger.info("\n[STEP 10] Saving best model...")
    model_path = config.models_dir / "best_model.pkl"
    trainer.save_best_model(model_path)
    
    logger.info("\n" + "="*80)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    logger.info(f"\nBest Model: {trainer.best_model_name}")
    logger.info(f"Test F1 Score: {test_results['metrics']['test_f1']:.4f}")
    logger.info(f"Test AUC Score: {test_results['metrics']['test_auc']:.4f}")
    logger.info(f"\nModel saved to: {model_path}")
    logger.info(f"Preprocessor saved to: {preprocessor_path}")
    logger.info(f"\nMLflow UI: Run 'mlflow ui' in the project directory")


if __name__ == "__main__":
    main()
