"""
transformer_enrichement.py
--------------------------

Feature enrichment and scaling transformers for preprocessing datasets.

This module provides scikit-learn compatible transformers that perform
feature engineering, derive new numeric features, and apply scaling to
produce model-ready datasets. Intended to be applied after initial data
cleaning and refinement.
"""

import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from sklearn import set_config
set_config(transform_output = "pandas")

class EnrichmentScaler(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn compatible transformer for data transformations.

    This transformer performs:
    - Feature engineering
    - Numerical scaling

    The output is a fully numeric, model-ready pandas DataFrame.
    
    ATTRIBUTES
    ----------
    scaler : StandardScaler
        Scaler for numerical features
    
    METHODS
    -------
    fit(X, y = None)
        Fits encoders/scalers on training data

    transform(X)
        Applies feature engineering and preprocessing transformations

    save(path)
        Serializes the fitted transformer using joblib

    """
    def __init__(self):
        self.scaler = StandardScaler()

    # --------------------------------------------------
    # FIT
    # --------------------------------------------------
    def fit(self, X, y=None):
        # Apply FE steps
        X_enriched = self._enrich_features(X)  

        # Fit preprocessor on training data
        self.scaler.fit(X_enriched)
        
        return self

    # --------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------
    def transform(self, X):
        # Apply FE steps
        X_enriched = self._enrich_features(X)

        # Apply transformations
        X_transformed = self.scaler.transform(X_enriched)

        # Convert into DataFrame
        X_transformed_df = pd.DataFrame(
            X_transformed,
            columns = self.scaler.get_feature_names_out(),
            index = X.index
        )
        
        return X_transformed_df

    # --------------------------------------------------
    # FEATURE ENGINEERING
    # --------------------------------------------------
    def _enrich_features(self, data):
        """Applies FE transformations"""
        enriched_data = (
            data
            .assign(
                sqrt_temp_humidity = lambda x: np.sqrt(x['temperature'] * x['humidity']),
                
                outlier_diffuse_flow = lambda x: (x['diffuse_flows'] > 249.8170).astype('int'),
                outlier_gen_diffuse_flow = lambda x: (x['general_diffuse_flows'] > 786.907).astype('int'),
                
                general_diffuse_flows = lambda x: np.log1p(x['general_diffuse_flows']),
                diffuse_flows = lambda x: np.log1p(x['diffuse_flows']),
                
                log_diffuse_ratio = lambda x: np.log1p(x['diffuse_flows'] / (x['general_diffuse_flows'] + 1))
            )
            .drop(columns = ['air_quality_index', 'general_diffuse_flows', 'diffuse_flows'])
        )
    
        return enriched_data

    # --------------------------------------------------
    # SAVE
    # -------------------------------------------------- 
    def save(self, path):
        """Save refinement transformer to disk"""
        joblib.dump(self, path)
        return path