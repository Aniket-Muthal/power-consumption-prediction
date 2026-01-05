"""
data_io.py
----------

Centralized data input/output utilities for the ML pipeline.

This module provides:
- Generic load/save helpers for common file formats (CSV, Excel, Parquet)
- Project-specific high-level wrappers for raw, cleaned, refined, and
  transformed datasets
- A single source of truth for filesystem interactions via config-defined paths

This module is used by:
- Notebooks (experimentation)
- Pipeline orchestration (main.py)
- Source component modules
- Training, evaluation, and inference components
"""

import pandas as pd
from pathlib import Path
from src.core import config

#----------------------------------------------------------------------------#
#----------------------------GENERIC LOAD------------------------------------#
#----------------------------------------------------------------------------#

def load_data(
        filename = None,
        format = "csv",
        path = None,
        delimiter = None,
        sheet = None
    ):

    """
    Load a dataset from disk in CSV, XLSX, XLS or Parquet format

    PARAMETERS
    ----------
    filename (str): Name of the file (without extension)
    format (str): File format ("csv", "xlsx", "xls" or "parquet")
    path (str, optional): Directory path where the file is located.
    delimiter (str, optional): Delimiter for CSV files
    sheet (str, optional): Sheet name for Excel files

    RETURNS
    -------
    pd.DataFrame: Loaded dataset

    RAISES
    ------
    FileNotFoundError: If the file does not exists
    ValueError: If the format is unsupported
    """
    
    data_dir = Path(path) if path else Path.cwd()
    file_path = data_dir / f"{filename}.{format}"

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    if format == "csv":
        return pd.read_csv(file_path, delimiter = delimiter)
    
    elif format in ("xlsx", "xls"):
        return pd.read_excel(file_path, sheet_name=sheet or None)
    
    elif format == "parquet":
        return pd.read_parquet(file_path)

    else:
        raise ValueError(f"Unsupported format: {format}")
    
#----------------------------------------------------------------------------#
#----------------------------GENERIC SAVE------------------------------------#
#----------------------------------------------------------------------------#

def save_data(
        df = None,
        filename = None,
        path = None,
        format = "csv"
    ):

    """
    Saves a DataFrame to disk in CSV, XLSX, XLS or Parquet format

    PARAMETERS
    ----------
    df (pd.DataFrame): DataFrame to save
    filename (str): Name of the file (without extension)
    path (str): Directory path where the file will be saved
    format (str): File format ("csv", "xlsx", "xls" or "parquet")

    RETURNS
    -------
    pathlib.Path: Path to the saved file

    RAISES
    ------
    ValueError: If path is not provided or file format is unsupported
    """

    if path is None:
        raise ValueError("Path must be provided for saving data")
    
    save_dir = Path(path)
    save_dir.mkdir(parents = True, exist_ok = True)

    file_path = save_dir / f"{filename}.{format}"

    if format == "csv":
        df.to_csv(file_path, index = False)

    elif format == "xlsx":
        df.to_excel(file_path, index=False)
    
    elif format == "parquet":
        df.to_parquet(file_path, index=False)

    else:
        raise ValueError(f"Unsupported format: {format}")
    
    return file_path

#----------------------------------------------------------------------------#
#---------------------------INTERNAL HELPERS---------------------------------#
#----------------------------------------------------------------------------#

def _load_csv(path):
    """
    Internal helper to load a CSV file from a fixed path.

    PARAMETERS
    ----------
    path (pathlib.Path): Full path to CSV file 

    RETURNS
    -------
    pd.DataFrame: Loaded dataset

    RAISES
    ------
    FileNotFoundError: If file does not exists
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def _save_csv(df, path):
    """
    Internal helper to save DataFrame as CSV to a fixed path

    Automatically creates parent directories if required

    PARAMETERS
    ----------
    df (pd.DataFrame): DataFrame to save
    path (pathlib.Path): Full destination path

    RETURNS
    ------
    pathlib.Path: Path to the saved file
    """
    path.parent.mkdir(parents = True, exist_ok = True)
    df.to_csv(path, index = False)
    return path


#------------------------HIGH LEVEL WRAPPERS---------------------------------#

#----------------------------------------------------------------------------#
#-----------------------------RAW DATA---------------------------------------#
#----------------------------------------------------------------------------#

def load_raw_data():
    return _load_csv(config.RAW_FILE_PATH)

#----------------------------------------------------------------------------#
#----------------------------CLEANED DATA------------------------------------#
#----------------------------------------------------------------------------#

def save_clean_train(df):
    return _save_csv(df, config.CLEANED_TRAIN_PATH)

def save_clean_val(df):
    return _save_csv(df, config.CLEANED_VAL_PATH)

def save_clean_test(df):
    return _save_csv(df, config.CLEANED_TEST_PATH)


def load_clean_train():
    return _load_csv(config.CLEANED_TRAIN_PATH)

def load_clean_val():
    return _load_csv(config.CLEANED_VAL_PATH)

def load_clean_test():
    return _load_csv(config.CLEANED_TEST_PATH)

#----------------------------------------------------------------------------#
#---------------------------PROCESSED DATA-----------------------------------#
#----------------------------------------------------------------------------#

def save_refined_train(df):
    return _save_csv(df, config.REFINED_TRAIN_PATH)

def save_refined_val(df):
    return _save_csv(df, config.REFINED_VAL_PATH)

def save_refined_test(df):
    return _save_csv(df, config.REFINED_TEST_PATH)


def load_refined_train():
    return _load_csv(config.REFINED_TRAIN_PATH)

def load_refined_val():
    return _load_csv(config.REFINED_VAL_PATH)

def load_refined_test():
    return _load_csv(config.REFINED_TEST_PATH)

#----------------------------------------------------------------------------#
#--------------------------TRANSFORMED DATA----------------------------------#
#----------------------------------------------------------------------------#

def save_transformed_train(df):
    return _save_csv(df, config.TRANSFORMED_TRAIN_PATH)

def save_transformed_val(df):
    return _save_csv(df, config.TRANSFORMED_VAL_PATH)

def save_transformed_test(df):
    return _save_csv(df, config.TRANSFORMED_TEST_PATH)


def load_transformed_train():
    return _load_csv(config.TRANSFORMED_TRAIN_PATH)

def load_transformed_val():
    return _load_csv(config.TRANSFORMED_VAL_PATH)

def load_transformed_test():
    return _load_csv(config.TRANSFORMED_TEST_PATH)