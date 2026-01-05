import numpy as np
import pandas as pd

from src.core import config
from src.core.logging_setup import get_logger
from src.utils.data_io import (
    load_data, save_data,
    save_refined_train, save_refined_val, save_refined_test
)
from src.components.data_cleaning import clean_data
from src.components.data_split import split_clean_data
from src.components.transformer_refinement import RefinementTransformer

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

    #-----------------------------------------------------------------------------------#
    #-----------------------------Step 2: DATA SPLIT------------------------------------#
    #-----------------------------------------------------------------------------------#

    logger.info("[STEP 2] Data split started")

    try:
        train_df, val_df, test_df = split_clean_data(cleaned_df)

        save_data(
            train_df, filename = config.CLEAN_TRAIN_PARQUET,
            format = 'parquet', path = config.CLEANED_TRAIN_DIR
        )
        
        save_data(
            val_df, filename = config.CLEAN_VAL_PARQUET,
            format = 'parquet', path = config.CLEANED_VAL_DIR
        )
        
        save_data(
            test_df, filename = config.CLEAN_TEST_PARQUET,
            format = 'parquet', path = config.CLEANED_TEST_DIR
        )
        
        logger.info(
            f"Split sizes (samples, features) | "
            f"train = {train_df.shape} | "
            f"val = {val_df.shape} | "
            f"test = {test_df.shape}"
        )

        logger.info("Clean datasets persisted successfully")
        logger.info("[STEP 2] Data split completed")

    except Exception as e:
        logger.error(f"Data split failed: {e}", exc_info=True)
        raise 

    #-----------------------------------------------------------------------------------#
    #----------------Step 3: DATA REFINEMENT - FEATURE ENGINEERING I--------------------#
    #-----------------------------------------------------------------------------------#

    logger.info("[STEP 3] Data refinement started")

    try:
        refinement_transformer = RefinementTransformer()

        refined_train = refinement_transformer.fit_transform(train_df.drop(columns = [config.TARGET_FEATURE]))
        refined_val = refinement_transformer.transform(val_df.drop(columns = [config.TARGET_FEATURE]))
        refined_test = refinement_transformer.transform(test_df.drop(columns = [config.TARGET_FEATURE]))

        refined_train_df = pd.concat([refined_train, train_df[config.TARGET_FEATURE]], axis = 1)
        refined_val_df = pd.concat([refined_val, val_df[config.TARGET_FEATURE]], axis = 1)
        refined_test_df = pd.concat([refined_test, test_df[config.TARGET_FEATURE]], axis = 1)

        # Save refined datasets
        save_refined_train(refined_train_df)
        save_refined_val(refined_val_df)
        save_refined_test(refined_test_df)

        # Save transformer for reproducibility
        refinement_transformer.save(config.TRANSFORMER_PATH_REFINEMENT)

        logger.info("Refinement transformer fitted on training data")
        logger.info(
            f"Refinement applied (samples, features) | "
            f"train = {refined_train.shape} | "
            f"val = {refined_val.shape} | "
            f"test = {refined_test.shape}"
        )
        logger.info("Refined datasets saved")
        logger.info("Serialized refinement transformer object saved for reproducibility")
        logger.info("[STEP 3] Data refinement completed")

    except Exception as e:
        logger.error(f"Data refinement failed: {e}", exc_info=True)
        raise

if __name__ == '__main__':
    main()