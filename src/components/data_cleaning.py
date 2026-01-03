"""
data_cleaning.py
----------------

This module contains function responsible for cleaning raw input data
and standardizing it into a consistent, analysis-ready format.

Key responsibilities:
    - Standardize column names (lowercase, snake_case)
    - Rename known inconsistent or verbose column names
    - Parse and coerce numeric fields from mixed or noisy string values
    - Enforce correct data types for identifier columns

The output of this module is intended to be consumed by downstream
refinement and feature engineering stages in the pipeline.
"""

import pandas as pd

def clean_data(data):

    """
    Perform standardized data cleaning and type normalization.

    This function:
    - Normalizes column names (lowercase, snake_case)
    - Renames known inconsistent column headers
    - Cleans and converts string-encoded numeric values
    - Ensures consistent numeric dtypes across features
    - Preserves identifier columns as categorical/object types

    Cleaning logic includes:
    - Removing unit artifacts (e.g., 'CD', 'dc', 'i')
    - Coercing invalid numeric values to NaN
    - Explicit type casting for downstream modeling stability

    PARAMETERS
    ----------
    data : pd.DataFrame
        Raw input dataset containing environmental and consumption features.

    RETURNS
    -------
    pd.DataFrame
        Cleaned DataFrame with standardized column names and numeric types,
        suitable for feature engineering and modeling.
    """

    df = (
        data
        .drop_duplicates(keep = 'first')
        .pipe(lambda df: (
            df
            .rename(columns = {
                col: col.strip().lower().replace(" ", "_")
                for col in df.columns
            })
        ))
        .rename(columns = {
            'air_quality_index_(pm)' : 'air_quality_index',
            'power_consumption_in_a_zone' : 'power_consumption'
        })
        .assign(
            temperature = lambda df: pd.to_numeric(
                df['temperature']
                .astype('str')
                .str.replace("CD", "")
                .str.replace("dc", "")
                .str.strip(),
                errors = 'coerce'
            ),

            humidity = lambda df: pd.to_numeric(
                df['humidity']
                .astype('str')
                .str.replace("i", "")
                .str.strip(),
                errors = 'coerce'
            ),
    
            s_no = lambda df: df['s_no'].astype('str')    
        )
    )

    for col in df.drop(columns = 's_no').columns:
        df[col] = pd.to_numeric(df[col], errors = 'coerce')

    return df