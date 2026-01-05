"""
pipeline_assembler.py
---------------------

Inference pipeline.

This module provides class and function to build, combine, and persist
pretrained transformers and model into a single pipeline. The resulting
pipeline applies sequential data refinement and feature enrichment before
generating predictions with the trained model.
"""

import joblib
from src.core import config

class InferencePipeline:
    """
    A pipeline for inference that applies sequential transformations
    before passing data to the trained model.

    PARAMETERS
    ----------
    refinement : transformer
        Pretrained transformer for initial data refinement
    enrichment : transformer
        Pretrained transformer for feature enrichment
    model : estimator
        Trained machine learning model for prediction
    
    METHODS
    -------
    predict(self, X): 
        Apply refinement and enrichment transformations to input data
        and generate predictions using the trained model

    """

    def __init__(self, refinement, enrichment, model):
        self.refinement = refinement
        self.enrichment = enrichment
        self.model = model

    def predict(self, X):
        X_refined = self.refinement.transform(X)
        X_final = self.enrichment.transform(X_refined)
        return self.model.predict(X_final)


def build_and_save_pipeline():
    """
    Construct and persist the inference pipeline.

    Loads refinement transformer, enrichment transformer, and trained model
    from configured paths. Combines them into an InferencePipeline object
    and saves the pipeline to disk for deployment.

    RETURNS
    -------
    None
    """

    refinement = joblib.load(config.TRANSFORMER_PATH_REFINEMENT)
    enrichment = joblib.load(config.TRANSFORMER_PATH_ENRICHMENT)
    model = joblib.load(config.MODEL_PATH)

    pipe = InferencePipeline(
        refinement = refinement,
        enrichment = enrichment,
        model = model
    )

    joblib.dump(pipe, config.PIPELINE_PATH)