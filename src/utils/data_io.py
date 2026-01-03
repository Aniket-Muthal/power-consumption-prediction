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