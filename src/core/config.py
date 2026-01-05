"""
config.py
---------

Centralized project configuration, constants, and file paths.

This module serves as a single source of truth for configuration values
used across training, evaluation, and deployment workflows.
"""


from pathlib import Path
from datetime import datetime

#------------------------------------------------------------------------------#
#------------------------------PROJECT ROOT------------------------------------#
#------------------------------------------------------------------------------#

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#------------------------------------------------------------------------------#
#----------------------------DATA DIRECTORIES----------------------------------#
#------------------------------------------------------------------------------#

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRANSFORMED_DIR = DATA_DIR / "transformed"

CLEANED_TRAIN_DIR = PROCESSED_DIR / "train"
CLEANED_VAL_DIR = PROCESSED_DIR / "val"
CLEANED_TEST_DIR = PROCESSED_DIR / "test"

TRANSFORMED_TRAIN_DIR = TRANSFORMED_DIR / "train"
TRANSFORMED_VAL_DIR = TRANSFORMED_DIR / "val"
TRANSFORMED_TEST_DIR = TRANSFORMED_DIR / "test"

#------------------------------------------------------------------------------#
#--------------------------ARTIFACTS DIRECTORIES-------------------------------#
#------------------------------------------------------------------------------#

ARTIFACTS_DIR    = PROJECT_ROOT / "artifacts"

TRANSFORMERS_DIR = ARTIFACTS_DIR / "transformers"
MODEL_DIR        = ARTIFACTS_DIR / "model"
PIPELINE_DIR     = ARTIFACTS_DIR / "pipeline"
METRICS_DIR      = ARTIFACTS_DIR / "metrics"
PREDICTIONS_DIR  = ARTIFACTS_DIR / "predictions"

#------------------------------------------------------------------------------#
#---------------------------LOGS DIRECTORIES-----------------------------------#
#------------------------------------------------------------------------------#

LOGS_DIR = PROJECT_ROOT / "logs"

#------------------------------------------------------------------------------#
#------------------------------FILE NAMES--------------------------------------#
#------------------------------------------------------------------------------#

RAW_FILE       = "power_consumption_data"
CLEANED_FILE   = "cleaned_power_consumption_data"

CLEAN_TRAIN_PARQUET = "cleaned_train"
CLEAN_VAL_PARQUET = "cleaned_val"
CLEAN_TEST_PARQUET = "cleaned_test"

CLEAN_TRAIN_FILE = "cleaned_train.csv"
CLEAN_VAL_FILE   = "cleaned_val.csv"
CLEAN_TEST_FILE  = "cleaned_test.csv"

REFINE_TRAIN_FILE = "refined_train.csv"
REFINE_VAL_FILE   = "refined_val.csv"
REFINE_TEST_FILE  = "refined_test.csv"

TRANSFORMED_TRAIN_FILE = "transformed_train.csv"
TRANSFORMED_VAL_FILE   = "transformed_val.csv"
TRANSFORMED_TEST_FILE  = "transformed_test.csv"

MODEL_FILE    = "model.pkl"
PIPELINE_FILE = "inference_pipeline.pkl"
METRICS_FILE  = "evaluated_results.json"

REFINEMENT_FILE = "refinement_transformer.pkl"
ENRICHMENT_FILE = "enrichment_transformer.pkl"

LOG_FILE_ORCHESTRATION = f"pipeline_{datetime.now().strftime('%H-%M-%S')}.log"
LOG_FILE_INFERENCE = f"inference_{datetime.now().strftime('%H-%M-%S')}.log"

#------------------------------------------------------------------------------#
#-----------------------------FULL PATHS---------------------------------------#
#------------------------------------------------------------------------------#

RAW_FILE_PATH = RAW_DIR / RAW_FILE
CLEANED_FILE_PATH = RAW_DIR / CLEANED_FILE

CLEANED_TRAIN_PATH = CLEANED_TRAIN_DIR / CLEAN_TRAIN_FILE
CLEANED_VAL_PATH   = CLEANED_VAL_DIR / CLEAN_VAL_FILE
CLEANED_TEST_PATH  = CLEANED_TEST_DIR / CLEAN_TEST_FILE

REFINED_TRAIN_PATH = CLEANED_TRAIN_DIR / REFINE_TRAIN_FILE
REFINED_VAL_PATH   = CLEANED_VAL_DIR / REFINE_VAL_FILE
REFINED_TEST_PATH  = CLEANED_TEST_DIR / REFINE_TEST_FILE

TRANSFORMED_TRAIN_PATH = TRANSFORMED_TRAIN_DIR / TRANSFORMED_TRAIN_FILE
TRANSFORMED_VAL_PATH   = TRANSFORMED_VAL_DIR / TRANSFORMED_VAL_FILE
TRANSFORMED_TEST_PATH  = TRANSFORMED_TEST_DIR / TRANSFORMED_TEST_FILE

MODEL_PATH      = MODEL_DIR / MODEL_FILE
PIPELINE_PATH   = PIPELINE_DIR / PIPELINE_FILE
METRICS_PATH    = METRICS_DIR / METRICS_FILE

TRANSFORMER_PATH_REFINEMENT = TRANSFORMERS_DIR / REFINEMENT_FILE
TRANSFORMER_PATH_ENRICHMENT = TRANSFORMERS_DIR / ENRICHMENT_FILE

ORCHESTRATION_LOG_PATH = LOGS_DIR / LOG_FILE_ORCHESTRATION
INFERENCE_LOG_PATH = LOGS_DIR / LOG_FILE_INFERENCE

#------------------------------------------------------------------------------#
#-------------------------GLOBAL CONSTANTS / SEED------------------------------#
#------------------------------------------------------------------------------#

RANDOM_STATE = 12
TEST_SIZE = 0.2
VAL_SIZE = 0.5

#------------------------------------------------------------------------------#
#---------------------------DATA SCHEMA (TARGET)-------------------------------#
#------------------------------------------------------------------------------#

TARGET_FEATURE = 'power_consumption'

#------------------------------------------------------------------------------#
#--------------------------MODEL HYPERPARAMETERS-------------------------------#
#------------------------------------------------------------------------------#

PARAM_GRID = {
    'max_depth': 20,
    'min_samples_leaf': 1,
    'min_samples_split': 10,
    'n_estimators': 100,
    'random_state': 12
}