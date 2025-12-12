import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_loader import DataLoader
from src.config import config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Download student dropout dataset"""
    logger.info("Starting data download...")
    
    data_path = config.raw_data_dir / "student_data.csv"
    loader = DataLoader(data_path)
    
    try:
        df = loader.download_data()
        logger.info(f"Data downloaded successfully: {df.shape}")
        logger.info(f"Saved to: {data_path}")
        
        # Display basic info
        logger.info(f"\nDataset Info:")
        logger.info(f"Rows: {df.shape[0]}")
        logger.info(f"Columns: {df.shape[1]}")
        logger.info(f"\nTarget Distribution:")
        logger.info(f"{df['Target'].value_counts()}")
        
    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        logger.info("\nManual download instructions:")
        logger.info("1. Visit: https://archive.ics.uci.edu/dataset/697/")
        logger.info("2. Download the dataset")
        logger.info(f"3. Save as: {data_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
