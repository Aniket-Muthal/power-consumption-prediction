import numpy as np
import pandas as pd

from src.core import config
from src.core.logging_setup import get_logger
from src.utils.data_io import load_data, save_data
from src.components.data_cleaning import clean_data

logger = get_logger(name = "main", log_file = config.ORCHESTRATION_LOG_PATH)

def main():

    logger.info("End-to-end ML pipeline for 'Power Consumption Prediction' started")

    #-----------------------------------------------------------------------------------#
    #-----------------------------Step 1: DATA CLEANING---------------------------------#
    #-----------------------------------------------------------------------------------#

    logger.info("[STEP 1] Raw data loading, validation & cleaning started")

    try:
        raw_data = load_data(filename = config.RAW_FILE, format = 'csv', path = config.RAW_DIR)
        cleaned_df = clean_data(raw_data)

        save_data(
            df = cleaned_df, filename = config.CLEANED_FILE,
            format = 'parquet', path = config.RAW_DIR
        )
        
        logger.info(f"Raw data loaded | rows = {raw_data.shape[0]:,} | cols = {raw_data.shape[1]} (including Target variable)")
        logger.info(
            f"Validation & cleaning completed | retained_rows = {cleaned_df.shape[0]:,} "
            f"({(cleaned_df.shape[0] / raw_data.shape[0]) * 100:.2f}%)"
        )
        logger.info("[STEP 1] Data validation / cleaning completed")

    except Exception as e:
        logger.error(f"Data validation / cleaning failed: {e}", exc_info = True)
        raise


if __name__ == '__main__':
    main()