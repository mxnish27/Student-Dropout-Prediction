import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare student dropout dataset"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.df = None
    
    def download_data(self):
        """
        Download student dropout dataset from UCI ML Repository
        Dataset: Predict students' dropout and academic success
        """
        logger.info("Downloading student dropout dataset...")
        
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00697/data.csv"
        
        try:
            self.df = pd.read_csv(url, delimiter=';')
            
            # Save raw data
            self.data_path.parent.mkdir(parents=True, exist_ok=True)
            self.df.to_csv(self.data_path, index=False)
            
            logger.info(f"Dataset downloaded successfully: {self.df.shape}")
            logger.info(f"Saved to: {self.data_path}")
            
            return self.df
            
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            logger.info("Please download manually from: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success")
            raise
    
    def load_data(self) -> pd.DataFrame:
        """Load data from file"""
        if not self.data_path.exists():
            logger.info("Data file not found. Downloading...")
            return self.download_data()
        
        logger.info(f"Loading data from {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        logger.info(f"Data loaded: {self.df.shape}")
        
        return self.df
    
    def get_data_info(self) -> dict:
        """Get basic information about the dataset"""
        if self.df is None:
            self.load_data()
        
        info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'missing_values': self.df.isnull().sum().to_dict(),
            'target_distribution': self.df['Target'].value_counts().to_dict() if 'Target' in self.df.columns else None,
            'dtypes': self.df.dtypes.to_dict()
        }
        
        return info


def split_data(
    df: pd.DataFrame,
    target_col: str = 'Target',
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets
    
    Args:
        df: Input dataframe
        target_col: Name of target column
        test_size: Proportion of test set
        val_size: Proportion of validation set from remaining data
        random_state: Random seed
    
    Returns:
        train_df, val_df, test_df
    """
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col]
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=train_val_df[target_col]
    )
    
    logger.info(f"Data split - Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
    
    return train_df, val_df, test_df
