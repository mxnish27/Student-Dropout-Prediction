import pandas as pd
import numpy as np
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Advanced feature engineering for student dropout prediction"""
    
    def __init__(self):
        self.feature_importance = {}
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df_new = df.copy()
        
        # Academic performance interactions
        if all(col in df_new.columns for col in ['1st_sem_approval_rate', 'Scholarship holder']):
            df_new['scholarship_performance'] = df_new['1st_sem_approval_rate'] * df_new['Scholarship holder']
        
        if all(col in df_new.columns for col in ['avg_grade', 'Age at enrollment']):
            df_new['age_performance'] = df_new['avg_grade'] / (df_new['Age at enrollment'] + 1)
        
        # Economic indicators interaction
        if all(col in df_new.columns for col in ['Unemployment rate', 'Debtor']):
            df_new['economic_stress'] = df_new['Unemployment rate'] * df_new['Debtor']
        
        # Parental education interaction
        if all(col in df_new.columns for col in ["Mother's qualification", "Father's qualification"]):
            df_new['parental_education'] = df_new["Mother's qualification"] + df_new["Father's qualification"]
        
        logger.info(f"Interaction features created: {df_new.shape}")
        return df_new
    
    def create_polynomial_features(self, df: pd.DataFrame, features: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for specified columns"""
        df_new = df.copy()
        
        for feature in features:
            if feature in df_new.columns:
                for d in range(2, degree + 1):
                    df_new[f'{feature}_pow{d}'] = df_new[feature] ** d
        
        logger.info(f"Polynomial features created: {df_new.shape}")
        return df_new
    
    def create_aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregate features"""
        df_new = df.copy()
        
        # Academic consistency
        if all(col in df_new.columns for col in ['1st_sem_approval_rate', '2nd_sem_approval_rate']):
            df_new['approval_rate_diff'] = abs(df_new['1st_sem_approval_rate'] - df_new['2nd_sem_approval_rate'])
            df_new['approval_rate_improvement'] = df_new['2nd_sem_approval_rate'] - df_new['1st_sem_approval_rate']
        
        # Grade consistency
        if all(col in df_new.columns for col in ['Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)']):
            df_new['grade_diff'] = abs(df_new['Curricular units 1st sem (grade)'] - df_new['Curricular units 2nd sem (grade)'])
            df_new['grade_improvement'] = df_new['Curricular units 2nd sem (grade)'] - df_new['Curricular units 1st sem (grade)']
        
        logger.info(f"Aggregate features created: {df_new.shape}")
        return df_new
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, threshold: float = 0.01) -> List[str]:
        """
        Select features based on importance
        
        Args:
            X: Feature dataframe
            y: Target variable
            threshold: Minimum importance threshold
        
        Returns:
            List of selected feature names
        """
        from sklearn.ensemble import RandomForestClassifier
        
        # Train a quick RF model for feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        # Get feature importance
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance = importance_df.set_index('feature')['importance'].to_dict()
        
        # Select features above threshold
        selected_features = importance_df[importance_df['importance'] >= threshold]['feature'].tolist()
        
        logger.info(f"Selected {len(selected_features)} features out of {len(X.columns)}")
        logger.info(f"Top 10 features:\n{importance_df.head(10)}")
        
        return selected_features
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance dictionary"""
        return self.feature_importance
