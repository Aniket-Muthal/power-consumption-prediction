import pandas as pd
from IPython.display import display

# ---------------------------------------------------------------------------#
# ----------------------------DUPLICATE CHECK--------------------------------#
# ---------------------------------------------------------------------------#

def check_duplicates(df, return_count = False):
    """
    Check and report duplicate rows in a DataFrame.

    This function counts fully duplicated rows in the input DataFrame and
    prints a human-readable summary. Optionally, it can return the count
    of duplicate rows for programmatic use.

    PARAMETERS
    ----------
    df : pd.DataFrame
        Input DataFrame to check for duplicate rows

    return_count : bool, default = False
        Whether to return number of duplicate rows

    RETURNS
    -------
    int or None
        Count of duplicate rows if `return_count` flag is True,
        otherwise None
    """
    n_duplicates = df.duplicated().sum()

    if n_duplicates > 0:
        print(f"There are {n_duplicates} duplicate entries in the data.")
    else:
        print("There are no duplicate records in the data.")

    if return_count:
        return n_duplicates
    
# ---------------------------------------------------------------------------#
# ---------------------UNIQUE VALUE & DTYPE SUMMARY--------------------------#
# ---------------------------------------------------------------------------#

def unique_and_dtype_summary(df, return_df = False):
    """
    
    PARAMETERS
    ----------
    df : pd.DataFrame
        Input DataFrame to check unique value & dtype summary
    
    return_df : bool, default = False
        Whether to return the summary DataFrame
    
    RETURNS
    -------
    pd.DataFrame or None
        Summary DataFrame (Unique value & dtype per feature) only if
        `return_df` is True, otherwise None
    """
    unique_count_df = (
        df
        .nunique()
        .reset_index()
        .rename(columns = {"index": "feature", 0: "unique_count"})
    )

    data_type_df = (
        df
        .dtypes
        .reset_index()
        .rename(columns = {"index": "feature", 0: "data_type"})
    )

    summary_df = pd.merge(
        left = unique_count_df,
        right = data_type_df,
        on = "feature",
        how = "inner",
    ).sort_values(by = "unique_count", ascending = False, ignore_index = True)

    display(summary_df)

    if return_df:
        return summary_df