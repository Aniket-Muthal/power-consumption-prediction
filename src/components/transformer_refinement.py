"""
transformer_refinement.py
-------------------------

Data refinement transformer for preprocessing datasets.

This module provides scikit-learn compatible transformer that clean,
impute, and standardize features, ensuring consistent schemas for
training and inference workflows. It includes utilities for dropping
irrelevant columns and applying fallback imputation strategies to both
categorical and numerical features.
"""

import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from sklearn import set_config
set_config(transform_output = "pandas")


class RefinementTransformer(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn compatible transformer for data refinement.

    RESPONSIBILITIES
    ----------------
    - Drops irrelevant columns to simplify the feature space.
    - Applies fallback imputation strategies:
        * Categorical features - imputed with the most frequent value.
        * Numerical features - imputed with the median value.
    - Ensures consistent feature names after transformation, preserving schema
      alignment between training and inference.

    PARAMETERS
    ----------
    categorical_features : list of str, optional
        Names of categorical features to impute.
        If None, defaults to:
        ['air_quality_index', 'cloudiness']

    numerical_features : list of str, optional
        Names of numerical features to impute.
        If None, defaults to:
        ['temperature', 'humidity', 'wind_speed',
         'general_diffuse_flows', 'diffuse_flows']

    drop_cols : list of str, optional
        Columns to drop during refinement.
        If None, defaults to ['s_no']

    ATTRIBUTES
    ----------
    preprocessor : ColumnTransformer
        Internal column transformer handling imputations

    feature_names_out : list of str
        Clean feature names after transformation, used to reset DataFrame columns

    METHODS
    -------
    fit(X, y=None):
        Fits the internal column transformer on the provided dataset after dropping
        irrelevant columns

    transform(X):
        Applies column dropping and imputations, returning a refined DataFrame with
        consistent feature names

    save(path):
        Serializes the fitted transformer to disk using joblib
    """

    def __init__(self, categorical_features = None, numerical_features = None, drop_cols = None):
        self.categorical_features = categorical_features or ['air_quality_index', 'cloudiness']
        self.numerical_features = numerical_features or [
            'temperature', 'humidity', 'wind_speed',
            'general_diffuse_flows', 'diffuse_flows'
        ]
        self.drop_cols = drop_cols or ['s_no']
        self.preprocessor = None
        self.feature_names_out = None

    def fit(self, X, y = None):
        # Drop irrelevant columns
        X = X.copy()
        col_to_drop = [col for col in self.drop_cols if col in X.columns]

        if col_to_drop:
            X = X.drop(columns = col_to_drop)

        # Build column transformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('cat_imputer', SimpleImputer(strategy='most_frequent'), self.categorical_features),
                ('num_imputer', SimpleImputer(strategy='median'), self.numerical_features)
            ],
            remainder='passthrough'
        )

        # Fit on training data
        self.preprocessor.fit(X)

        # Store clean feature names
        self.feature_names_out = [
            name.split("__")[-1] for name in self.preprocessor.get_feature_names_out()
        ]
        return self

    def transform(self, X):
        # Drop irrelevant columns
        X = X.copy()
        col_to_drop = [col for col in self.drop_cols if col in X.columns]

        if col_to_drop:
            X = X.drop(columns = col_to_drop)

        # Apply transformations
        X_transformed = self.preprocessor.transform(X)

        X_transformed_df = pd.DataFrame(
            X_transformed,
            columns = self.preprocessor.get_feature_names_out(),
            index = X.index
        )

        # Reset feature names
        X_transformed_df.columns = self.feature_names_out
        return X_transformed_df
    
    # Save refinement transformer to disk
    def save(self, path):
        joblib.dump(self, path)
        return path