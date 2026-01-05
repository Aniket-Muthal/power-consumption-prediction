"""
evaluation.py
-------------

Model evaluation utilities for regression workflows.

This module provides function to compute performance metrics (R2, MAE, RMSE)
for trained regression model on training and test datasets. Metrics are
saved to disk for record-keeping and reproducibility.
"""

import numpy as np
import pandas as pd
import json

from src.core import config

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def evaluate_model_and_save_metrics(model = None, X_train = None, y_train = None, X_test = None, y_test = None):
    """
    Evaluate a trained regression model and save performance metrics to disk.

    This function computes R2, MAE, and RMSE for both training and test sets,
    saves the results as a JSON file to the path specified in `config.METRICS_PATH`,
    and returns the raw metric values for further use.

    PARAMETERS
    ----------
    model : estimator
        Trained regression model implementing `predict()`
    X_train : numpy.ndarray or pandas.DataFrame
        Training feature matrix
    y_train : numpy.ndarray or pandas.Series
        Training target values
    X_test : numpy.ndarray or pandas.DataFrame
        Test feature matrix
    y_test : numpy.ndarray or pandas.Series
        Test target values

    RETURNS
    -------
    tuple
        A tuple containing:
        (train_r2, test_r2,
         train_mae, test_mae,
         train_rmse, test_rmse)
    """

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_r2 = r2_score(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))

    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

    metrics_dict = {
        "Train": {
            "R2": round(train_r2, 4),
            "MAE": round(train_mae, 4),
            "RMSE": round(train_rmse, 4)
        },
        "Test": {
            "R2": round(test_r2, 4),
            "MAE": round(test_mae, 4),
            "RMSE": round(test_rmse, 4)
        }
    }

    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics_dict, f, indent = 4)

    return (
        train_r2, test_r2,
        train_mae, test_mae,
        train_rmse, test_rmse
    )