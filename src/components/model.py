"""
model.py
--------

Model training utilities for regression workflows.

This module provides function to train machine learning model
(Random Forest regressor) on preprocessed data and save
the trained model to disk for later inference or evaluation.
"""

import joblib
from src.core import config
from sklearn.ensemble import RandomForestRegressor

def train_and_save_model(X_train = None, y_train = None):
    """
    Train a Random Forest regression model and save it to disk.

    This function initializes a RandomForestRegressor with hyperparameters
    defined in `config.PARAM_GRID`, fits the model on the provided training
    data, and serializes the trained model to the path specified in
    `config.MODEL_PATH`.

    PARAMETERS
    ----------
    X_train : numpy.ndarray or pandas.DataFrame
        Input features used to train the model. Each row represents a sample,
        and each column represents a feature.
    
    y_train : numpy.ndarray or pandas.Series
        Target values (labels) corresponding to each row in X_train.

    RETURNS
    -------
    model
        The function saves the model to disk and returns it.
    """

    model = RandomForestRegressor(**config.PARAM_GRID)

    model.fit(X_train, y_train)

    joblib.dump(model, config.MODEL_PATH)

    return model