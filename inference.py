import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from src.core.logging_setup import get_logger
from src.core import config

# Directory to save predictions
PREDICTIONS_DIR = Path("artifacts/predictions")
PREDICTIONS_DIR.mkdir(parents = True, exist_ok = True)

def run_inference(input_data = None, input_csv_path = None, save_csv = True):
    """
    Run batch inference using the saved fit-proof pipeline.

    PARAMETERS
    ----------
    input_data : pd.DataFrame
        DataFrame with raw input features (optional if input_csv_path is provided)
    input_csv_path : str or Path
        Path to CSV file with raw input data (optional if input_data is provided)
    save_csv : bool
        Whether to save predictions to CSV

    RETURNS
    -------
    pd.DataFrame
        DataFrame with original input + predicted target
    """
    logger = get_logger(name = "inference", log_file = config.INFERENCE_LOG_PATH)

    # --------------------------
    # Step 1: Load pipeline
    # --------------------------
    logger.info("Loading fit-proof inference pipeline...")
    pipe = joblib.load(config.PIPELINE_PATH)

    # --------------------------
    # Step 2: Prepare input data
    # --------------------------
    if input_csv_path:
        logger.info(f"Loading input data from CSV: {input_csv_path}")
        raw_input = pd.read_csv(input_csv_path)
    elif input_data is not None:
        raw_input = input_data.copy()
        logger.info(f"Using provided DataFrame with {raw_input.shape[0]} rows")
    else:
        raise ValueError("Provide either input_data or input_csv_path")

    # --------------------------
    # Step 4: Predict
    # --------------------------
    logger.info("Running predictions...")
    preds = pipe.predict(raw_input)

    result_df = raw_input.copy()
    result_df["predicted_target"] = preds

    # --------------------------
    # Step 5: Save predictions
    # --------------------------
    if save_csv:
        save_path = PREDICTIONS_DIR / "predictions.csv"
        result_df.to_csv(save_path, index = False)
        logger.info(f"Predictions saved to {save_path}")

    logger.info("Inference completed successfully.")
    return result_df

if __name__ == "__main__":
    raw_input = pd.DataFrame({
        "air_quality_index": [156],
        "cloudiness": [0],
        "temperature": [28],
        "humidity": [60],
        "wind_speed": [0.085],
        "general_diffuse_flows": [182],
        "diffuse_flows": [176]
    })

    run_inference(input_data = raw_input, save_csv = True)