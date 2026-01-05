"""
data_split.py
-------------

Utilities for splitting data into train, validation, and test sets and
saving the resulting datasets.
"""


import pandas as pd

from typing import Tuple
from sklearn.model_selection import train_test_split

from src.core import config
from src.utils.data_io import (
    save_clean_train,
    save_clean_val,
    save_clean_test
)

def split_clean_data(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    """
    Split a cleaned dataset into train, validation, and test sets.

    This function assumes that the input DataFrame is already cleaned and
    contains the target column defined in `config.TARGET_FEATURE`.

    Steps performed:
    1. Separate features (X) and target (y)
    2. Perform split into train and temporary set
    3. Split temporary set into validation and test sets
    4. Persist the resulting datasets to disk

    PARAMETERS
    ----------
    data : pd.DataFrame
        Cleaned input dataset containing features and the target column.

    RETURNS
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        A tuple containing:
        - train_df : Training dataset
        - val_df   : Validation dataset
        - test_df  : Test dataset

    RAISES
    ------
    ValueError
        If the target feature is not present in the input DataFrame.
    """

    # Validation
    if config.TARGET_FEATURE not in data.columns:
        raise ValueError(
            f"Target feature '{config.TARGET_FEATURE}' not found in input data."
        )

    # Split features and target
    X = data.drop(columns = config.TARGET_FEATURE)
    y = data[config.TARGET_FEATURE]

    # Test vs temp split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size = config.TEST_SIZE,                                  
        random_state = config.RANDOM_STATE
    )

    # Train vs validation split
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size = config.VAL_SIZE,                                  
        random_state = config.RANDOM_STATE
    )

    # Recombine features and target
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    # Persist cleaned splits
    save_clean_train(train_df)
    save_clean_val(val_df)
    save_clean_test(test_df)

    return train_df, val_df, test_df