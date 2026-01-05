import numpy as np
import pandas as pd

from src.core import config
from src.core.logging_setup import get_logger
from src.utils.data_io import (
    load_data, save_data,
    save_refined_train, save_refined_val, save_refined_test,
    save_transformed_train, save_transformed_val, save_transformed_test
)
from src.components.data_cleaning import clean_data
from src.components.data_split import split_clean_data
from src.components.transformer_refinement import RefinementTransformer
from src.components.transformer_enrichment import EnrichmentScaler
from src.components.model import train_and_save_model
from src.components.pipeline_assembler import build_and_save_pipeline
from src.components.evaluation import evaluate_model_and_save_metrics

logger = get_logger(name = "main", log_file = config.ORCHESTRATION_LOG_PATH)

def main():

    logger.info("End-to-end ML pipeline for 'Power Consumption Prediction' started")

    #--------------------------------------------------------------------------------------------------------#
    #-------------------------------Step 1: DATA VALIDATION & CLEANING---------------------------------------#
    #--------------------------------------------------------------------------------------------------------#

    logger.info("[STEP 1] Raw data loading, validation & cleaning started")

    try:
        # Load raw data
        raw_data = load_data(filename = config.RAW_FILE, format = 'csv', path = config.RAW_DIR)

        # Validate & clean raw data
        cleaned_df = clean_data(raw_data)

        # Save cleaned data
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

    #--------------------------------------------------------------------------------------------------------#
    #-------------------------------------Step 2: DATA SPLIT-------------------------------------------------#
    #--------------------------------------------------------------------------------------------------------#

    logger.info("[STEP 2] Data split started")

    try:
        # Split cleaned data into train, val & test sets
        train_df, val_df, test_df = split_clean_data(cleaned_df)

        # Save split train data
        save_data(
            train_df, filename = config.CLEAN_TRAIN_PARQUET,
            format = 'parquet', path = config.CLEANED_TRAIN_DIR
        )
        
        # Save split val data
        save_data(
            val_df, filename = config.CLEAN_VAL_PARQUET,
            format = 'parquet', path = config.CLEANED_VAL_DIR
        )
        
        # Save split test data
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

    #--------------------------------------------------------------------------------------------------------#
    #----------------------------Step 3: DATA REFINEMENT - FEATURE ENGINEERING I-----------------------------#
    #--------------------------------------------------------------------------------------------------------#

    logger.info("[STEP 3] Data refinement started")

    try:
        # Instantiate and apply imputations/refinement
        refinement_transformer = RefinementTransformer()

        refined_train = refinement_transformer.fit_transform(train_df.drop(columns = [config.TARGET_FEATURE]))
        refined_val = refinement_transformer.transform(val_df.drop(columns = [config.TARGET_FEATURE]))
        refined_test = refinement_transformer.transform(test_df.drop(columns = [config.TARGET_FEATURE]))

        # Concatenate refined features with Target to get full DataFrame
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

    #--------------------------------------------------------------------------------------------------------#
    #------------------------------------Step 4: FEATURE ENGINEERING II--------------------------------------#
    #--------------------------------------------------------------------------------------------------------#

    logger.info("[STEP 4] Feature preprocessing - enrichment, encoding/scaling started")

    try:
        # Instantiate and apply enrichment + scaling
        feature_preprocessor = EnrichmentScaler()

        train_final = feature_preprocessor.fit_transform(refined_train)
        val_final = feature_preprocessor.transform(refined_val)
        test_final = feature_preprocessor.transform(refined_test)

        # Concatenate preprocessed features with Target to get full DataFrame
        train_final_df = pd.concat([train_final, refined_train_df[config.TARGET_FEATURE]], axis = 1)
        val_final_df = pd.concat([val_final, refined_val_df[config.TARGET_FEATURE]], axis = 1)
        test_final_df = pd.concat([test_final, refined_test_df[config.TARGET_FEATURE]], axis = 1)

        # Save transformed datasets
        save_transformed_train(train_final_df)
        save_transformed_val(val_final_df)
        save_transformed_test(test_final_df)

        # Save transformer for reproducibility
        feature_preprocessor.save(config.TRANSFORMER_PATH_ENRICHMENT)

        logger.info("Feature preprocessor fitted on refined training data")
        logger.info(
            f"Transformed feature matrix shapes | "
            f"train = {train_final.shape} | "
            f"val = {val_final.shape} | "
            f"test = {test_final.shape}"
        )
        logger.info("Transformed datasets saved")
        logger.info("Serialized enrichment transformer object saved for reproducibility")
        logger.info("[STEP 4] Feature preprocessing - enrichment, encoding/scaling completed")

    except Exception as e:
        logger.error(f"Feature preprocessing failed: {e}", exc_info=True)
        raise

    #--------------------------------------------------------------------------------------------------------#
    #-------------------------------------Step 5a: MODEL TRAINING--------------------------------------------#
    #--------------------------------------------------------------------------------------------------------#
    
    logger.info("[STEP 5a] Model training started")

    try:
        X_train = train_final
        y_train = train_final_df[config.TARGET_FEATURE]

        X_val = val_final
        y_val = val_final_df[config.TARGET_FEATURE]

        X_train_final = pd.concat([X_train, X_val], axis = 0)
        y_train_final = pd.concat([y_train, y_val], axis = 0)

        # Model training
        model = train_and_save_model(X_train_final, y_train_final)

        logger.info("Model saved to disk for reproducibility")
        logger.info("[Step 5a] Model training completed")

    except Exception as e:
        logger.error(f"Model training failed: {e}", exc_info=True)
        raise

    #--------------------------------------------------------------------------------------------------------#
    # ------------------------------------STEP 5b: PIPELINE ASSEMBLY-----------------------------------------#
    #--------------------------------------------------------------------------------------------------------#

    logger.info("[Step 5b] Pipeline assembly started")

    try:
        # Building pipeline for inference
        build_and_save_pipeline()

        logger.info("[Step 5b] Frozen inference pipeline saved")

    except Exception as e:
        logger.error(f"Model training or pipeline assembly failed: {e}", exc_info=True)
        raise

    #-----------------------------------------------------------------------------------#
    #---------------------------Step 6: MODEL EVALUATION--------------------------------#
    #-----------------------------------------------------------------------------------#

    logger.info("[STEP 6] Model evaluation started")

    try:
        X_test = test_final
        y_test = test_final_df[config.TARGET_FEATURE]

        # Model evaluation
        metrics = evaluate_model_and_save_metrics(
            model = model,
            X_train =  X_train_final,
            y_train = y_train_final,
            X_test = X_test,
            y_test = y_test
        )

        train_r2, test_r2, train_mae, test_mae, train_rmse, test_rmse = metrics

        logger.info(f"Train R2 Score: {train_r2:0.4f}, Test R2 Score: {test_r2:0.4f}")
        logger.info(f"Train MAE: {train_mae:0.4f}, Test MAE: {test_mae:0.4f}")
        logger.info(f"Train RMSE: {train_rmse:0.4f}, Test RMSE: {test_rmse:0.4f}")

        logger.info("[STEP 6] Model evaluation completed")

    except Exception as e:
        logger.error(f"Model Evaluation failed: {e}", exc_info=True)
        raise
    
    logger.info(
        "Pipeline summary: | "
        "data_cleaning = done | "
        "data_split = done | "
        "feature_engineering = done | "
        "model_training = done | "
        "model_evaluation = done | "
        "artifacts_saved = done"
    )

    logger.info("End-to-end ML pipeline completed successfully")

if __name__ == '__main__':
    main()