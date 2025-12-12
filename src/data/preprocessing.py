import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple, List, Dict
import joblib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess student dropout data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.numerical_features = []
        self.categorical_features = []
        self.target_mapping = {}
    
    def fit(self, df: pd.DataFrame, numerical_features: List[str], 
            categorical_features: List[str], target_col: str = 'Target'):
        """
        Fit preprocessor on training data
        
        Args:
            df: Training dataframe
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            target_col: Name of target column
        """
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        
        # Handle target variable - convert to binary (Dropout vs Not Dropout)
        # Original: Dropout, Enrolled, Graduate
        # Binary: 1 (Dropout), 0 (Enrolled or Graduate)
        if target_col in df.columns:
            unique_targets = df[target_col].unique()
            logger.info(f"Original target classes: {unique_targets}")
            
            # Create binary target: Dropout = 1, Others = 0
            self.target_mapping = {
                'Dropout': 1,
                'Graduate': 0,
                'Enrolled': 0
            }
        
        # Fit numerical features scaler
        if self.numerical_features:
            self.scaler.fit(df[self.numerical_features])
        
        # Fit label encoders for categorical features
        for col in self.categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le
        
        self.feature_names = self.numerical_features + self.categorical_features
        logger.info(f"Preprocessor fitted on {len(self.feature_names)} features")
    
    def transform(self, df: pd.DataFrame, target_col: str = 'Target') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform data using fitted preprocessor
        
        Args:
            df: Input dataframe
            target_col: Name of target column
        
        Returns:
            X: Transformed features
            y: Target variable
        """
        df_copy = df.copy()
        
        # Transform target variable
        if target_col in df_copy.columns:
            y = df_copy[target_col].map(self.target_mapping)
        else:
            y = None
        
        # Transform numerical features
        if self.numerical_features:
            df_copy[self.numerical_features] = self.scaler.transform(df_copy[self.numerical_features])
        
        # Transform categorical features
        for col in self.categorical_features:
            if col in df_copy.columns:
                df_copy[col] = self.label_encoders[col].transform(df_copy[col].astype(str))
        
        X = df_copy[self.feature_names]
        
        return X, y
    
    def fit_transform(self, df: pd.DataFrame, numerical_features: List[str],
                     categorical_features: List[str], target_col: str = 'Target') -> Tuple[pd.DataFrame, pd.Series]:
        """Fit and transform in one step"""
        self.fit(df, numerical_features, categorical_features, target_col)
        return self.transform(df, target_col)
    
    def save(self, path: str):
        """Save preprocessor to disk"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Preprocessor saved to {path}")
    
    @staticmethod
    def load(path: str) -> 'DataPreprocessor':
        """Load preprocessor from disk"""
        preprocessor = joblib.load(path)
        logger.info(f"Preprocessor loaded from {path}")
        return preprocessor


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset
    
    Args:
        df: Raw dataframe
    
    Returns:
        Cleaned dataframe
    """
    df_clean = df.copy()
    
    # Remove duplicates
    initial_shape = df_clean.shape
    df_clean = df_clean.drop_duplicates()
    logger.info(f"Removed {initial_shape[0] - df_clean.shape[0]} duplicate rows")
    
    # Handle missing values
    missing_counts = df_clean.isnull().sum()
    if missing_counts.sum() > 0:
        logger.info(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
        
        # For numerical columns, impute with median
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_clean[col].isnull().sum() > 0:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
        
        # For categorical columns, impute with mode
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().sum() > 0:
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
    
    logger.info(f"Data cleaned: {df_clean.shape}")
    
    return df_clean


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional engineered features
    
    Args:
        df: Input dataframe
    
    Returns:
        Dataframe with additional features
    """
    df_feat = df.copy()
    
    # Academic performance features
    if 'Curricular units 1st sem (approved)' in df_feat.columns and 'Curricular units 1st sem (enrolled)' in df_feat.columns:
        df_feat['1st_sem_approval_rate'] = df_feat['Curricular units 1st sem (approved)'] / (df_feat['Curricular units 1st sem (enrolled)'] + 1e-6)
    
    if 'Curricular units 2nd sem (approved)' in df_feat.columns and 'Curricular units 2nd sem (enrolled)' in df_feat.columns:
        df_feat['2nd_sem_approval_rate'] = df_feat['Curricular units 2nd sem (approved)'] / (df_feat['Curricular units 2nd sem (enrolled)'] + 1e-6)
    
    # Overall academic performance
    if 'Curricular units 1st sem (grade)' in df_feat.columns and 'Curricular units 2nd sem (grade)' in df_feat.columns:
        df_feat['avg_grade'] = (df_feat['Curricular units 1st sem (grade)'] + df_feat['Curricular units 2nd sem (grade)']) / 2
    
    # Total units
    if 'Curricular units 1st sem (enrolled)' in df_feat.columns and 'Curricular units 2nd sem (enrolled)' in df_feat.columns:
        df_feat['total_units_enrolled'] = df_feat['Curricular units 1st sem (enrolled)'] + df_feat['Curricular units 2nd sem (enrolled)']
    
    if 'Curricular units 1st sem (approved)' in df_feat.columns and 'Curricular units 2nd sem (approved)' in df_feat.columns:
        df_feat['total_units_approved'] = df_feat['Curricular units 1st sem (approved)'] + df_feat['Curricular units 2nd sem (approved)']
    
    # Evaluation intensity
    if 'Curricular units 1st sem (evaluations)' in df_feat.columns and 'Curricular units 2nd sem (evaluations)' in df_feat.columns:
        df_feat['total_evaluations'] = df_feat['Curricular units 1st sem (evaluations)'] + df_feat['Curricular units 2nd sem (evaluations)']
    
    logger.info(f"Feature engineering completed: {df_feat.shape}")
    
    return df_feat
