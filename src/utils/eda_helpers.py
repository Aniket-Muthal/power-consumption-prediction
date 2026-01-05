"""
eda_helpers.py
--------------

Exploratory Data Analysis (EDA) helper functions.

This module provides reusable utilities for exploratory data analysis,
including distribution visualization, categorical and numerical summaries,
outlier detection, and percentile-based statistics. The functions are
designed for quick, consistent analysis in notebooks and early-stage
machine learning workflows.
"""


import numpy as np
import pandas as pd
import scipy.stats as stats

import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# -----------------------------------------------------------------------------------------------------------------#
# -----------------------------------------------COUNT PLOT--------------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def count_plot(data, features, target_col = None, num_cols = 2, size_x = 10, size_y = 6):
    
    """
    Plot count distributions for multiple categorical features.

    PARAMETERS
    ----------
    data : pd.DataFrame
        Dataset containing the features
    features : list of str
        Categorical columns to plot
    target_col : str, optional (default = None)
        Target column used as hue for comparison
    num_cols : int, optional (default = 2)
        Number of subplot columns
    size_x : int or float, optional (defaut = 10)
        Width of the overall figure.
    size_y : int or float, optional (default = 6)
        Height of the overall figure.

    Returns
    -------
    None
    """

    num_plots = len(features)
    num_cols = num_cols
    num_rows = (num_plots + num_cols - 1) // num_cols
    
    plt.figure(figsize = (size_x,size_y))
    for i, col in enumerate(features):
        
        plt.subplot(num_rows, num_cols, i+1)
        ax = sns.countplot(data = data, x = col, hue = target_col, edgecolor = 'black',
                           order = data[col].value_counts().index, palette = 'Spectral')
        for bars in ax.containers:
            ax.bar_label(bars, fontsize = 13)
            
        plt.xticks(rotation = 25, ha = 'right', fontsize = 14)
        plt.xlabel(col, fontdict = {'size' : 15})
        plt.ylabel('Count', fontdict = {'size' : 15})
        plt.title(f"Count of '{col}' Feature", fontdict = {'size' : 16})
        
        if target_col!= None:
            plt.legend(title = f'{target_col}')
            plt.title(f"Count of '{target_col}' by '{col}' Feature", fontdict = {'size' : 16})
    plt.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------------------------------------------#
# ------------------------------------------------BAR PLOT---------------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def bar_plot(data, features, target, hue = None, num_cols = 2, size_x = 10, size_y = 4,
             xlabel_size = 12, ylabel_size = 12, title_size = 15, bar_annot = 1):
    
    """
    Plot bar charts of mean target values across categorical features.

    PARAMETERS
    ----------
    data : pd.DataFrame
        Dataset containing features
    features : list of str
        Categorical columns to plot
    target : str
        Numeric target column aggregated using mean
    hue : str, optional
        Column used for hue-based comparison
    num_cols : int, optional (default = 2)
        Number of subplot columns
    size_x, size_y : int or float, optional (default = (10, 4) respectively)
        Figure width and height
    xlabel_size, ylabel_size, title_size : int, optional
        Font sizes for labels and title
    bar_annot : int, optional
        Whether to display value labels on bars (1 = show, 0 = hide).

    RETURNS
    -------
    None
    """
    
    num_plots = len(features)
    num_cols = num_cols
    num_rows = (num_plots + num_cols - 1) // num_cols
    
    plt.figure(figsize = (size_x,size_y))

    for i, col in enumerate(features):
        df_group = data.groupby(by = col)[target].mean().sort_values(ascending = False)
        df_sorted = df_group.to_frame().reset_index()
        plt.subplot(num_rows, num_cols, i + 1)
        if hue == None:
            ax = sns.barplot(data = data, x = col, y = target, errorbar = None,
                             palette = 'Set1', edgecolor = 'black', order = df_sorted[col])
        else:
            ax = sns.barplot(data = data, x = col, y = target, hue = hue, palette = 'Set1',
                             edgecolor = 'black', errorbar = None, order = df_sorted[col])  
        if bar_annot == 1:
            for bars in ax.containers:
                ax.bar_label(bars, padding = 0)
        plt.xticks(rotation = 25, ha = 'right')
        plt.title(f'{target} vs {col}', fontsize = title_size)
        plt.xlabel(col, fontsize = xlabel_size)
        plt.ylabel(target, fontsize = ylabel_size)
        # plt.legend(bbox_to_anchor = (1,1))
    plt.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------------------------------------------#
# -------------------------------------NUMERICAL DISTRIBUTION PLOT-------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def distribution_plot(data, features, size_x = 10, size_y = 8, hue = None):

    """
    Plot distribution and box plots for numerical features.

    PARAMETERS
    ----------
    data : pd.DataFrame
        Dataset containing features
    features : list of str
        Numerical columns to visualize
    size_x, size_y : int or float, optional (default = (10, 8) respectively)
        Figure width and height
    hue : str, optional
        Binary column used to compare distributions

    RETURNS
    -------
    None
    """
    
    num_plots = len(features)
    num_cols = 2
    num_rows = (2*num_plots + 2*num_cols - 1) // num_cols

    plt.figure(figsize = (size_x,size_y))
    
    for i, col in enumerate(features):
        plt.subplot(num_rows, num_cols, 2*i+1)
        if hue == None:
            sns.histplot(data = data, x = col, kde = True, hue = hue)
        else:
            sns.kdeplot(data = data[data[hue] == 0], x = col, fill = True)
            sns.kdeplot(data = data[data[hue] == 1], x = col, fill = True)
        sns.rugplot(data = data, x = col, color = 'black', hue = hue)
        plt.xlabel(col, fontsize = 12)
        plt.ylabel('Count', fontsize = 12)
        plt.title(f'Distribution - {col}', fontsize = 14)
            
        plt.subplot(num_rows, num_cols, 2*i+2)
        if hue == None:
            sns.boxplot(data = data, x = col, hue = hue, fill = False, color = 'green')
        else:
            sns.boxplot(data = data, x = col, hue = hue, fill = True)
            plt.legend(title = {hue}, bbox_to_anchor = (1, 1))
        plt.xlabel(col, fontsize = 12)
        plt.title(f'Boxplot - {col}', fontsize = 14)
        
    plt.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------------------------------------------#
# -----------------------------------------STATISTICAL SUMMARY-----------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def stats_summary(data, features, central_tendency = False, 
                  measure_of_spread = False, skewness_kurtosis = False):

    """
    Compute and display statistical summaries of numerical features,
    covering central tendency, measures of spread, and distribution shape.

    PARAMETERS
    ----------
    data : pd.DataFrame
        Input dataset
    features : list of str
        Numerical columns to summarize
    central_tendency : bool, optional
        Display mean, trimmed mean, and median statistics
    measure_of_spread : bool, optional
        Display variance, standard deviation, MAD, and IQR
    skewness_kurtosis : bool, optional
        Display skewness and kurtosis values

    RETURNS
    -------
    None

    """
    mean, trim_mean10, trim_mean15, median = [], [], [], []
    var, std, mad, iqr = [], [], [], []
    skewness, kurtosis = [], []
    
    for col in features:
        mean.append(data[col].mean())
        trim_mean10.append(stats.trim_mean(data[col], 0.10))
        trim_mean15.append(stats.trim_mean(data[col], 0.20))
        median.append(data[col].median())
        
        var.append(data[col].var())
        std.append(data[col].std())
        mad.append(np.median(np.abs(data[col] - data[col].median())))
        iqr.append(data[col].quantile(0.75) - data[col].quantile(0.25))
        
        skewness.append(data[col].skew())
        kurtosis.append(data[col].kurt())

    df_central_tendency = pd.DataFrame(data = 
                                       {'Mean': mean, 
                                        'Trimmed Mean (10%)': trim_mean10,
                                        'Trimmed Mean (20%)':trim_mean15, 
                                        'Median': median}, 
                                       index = features)
    
    df_spread = pd.DataFrame(data = {'Variance':var, 
                                     'Standard Deviation': std, 
                                     'Median Absolute Deviation (MAD)': mad, 
                                     'Inter-Quartile Range (IQR)': iqr}, 
                             index = features)
    
    df_skew = pd.DataFrame(data = {'Skewness':skewness, 
                                   'Kurtosis': kurtosis}, 
                           index = features)
    
    if skewness_kurtosis:
        print('Skewness and Kurtosis:')
        return display(df_skew)
    if measure_of_spread:
        print('Measure of Spread:')
        return display(df_spread)
    if central_tendency:
        print('Measure of Central Tendency:')
        return display(df_central_tendency)

# -----------------------------------------------------------------------------------------------------------------#
# --------------------------------------------QUANTILE TABLE-------------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def quantile_multiple_features(df, features):
    
    """
    Compute percentile-based summaries for multiple numerical features.

    PARAMETERS
    ----------
    df : pd.DataFrame
        Input dataset
    features : list of str
        Numerical columns for which percentiles are calculated

    RETURNS
    -------
    pd.DataFrame
        DataFrame containing percentiles (0–100) for each feature
    """
    quantile_df = pd.DataFrame()
    
    for col in features:
        quantiles = (
            df[col]
            .quantile([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
            .rename(index = lambda val: f"{val*100:0.0f}")
            .rename_axis(index = 'Percentile')
            .rename(col)
            .to_frame()
        )
        quantile_df = pd.concat([quantile_df, quantiles], axis=1)
    print('Percentile Summary:')
    return quantile_df

# -----------------------------------------------------------------------------------------------------------------#
# --------------------------------------------OUTLIER DETECTION----------------------------------------------------#
# -----------------------------------------------------------------------------------------------------------------#

def outliers(df, features):

    """
    Identify and summarize outliers using the IQR method for numerical features.

    PARAMETERS
    ----------
    df : pd.DataFrame
        Input dataset
    features : list of str
        Numerical columns for outlier detection

    RETURNS
    -------
    pd.DataFrame
        Summary table containing IQR bounds, min/max values,
        outlier counts, and percentages for each feature.
    """
    
    Col, Q1, Q3, IQR = [], [], [], []
    LL, UL, Count, Percent = [], [], [], []
    Min, Max = [], []
    for col in features:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
    
        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr
    
        count = df[(df[col] > upper_limit) | (df[col] < lower_limit)].shape[0]
        percent = round((count/df.shape[0])*100, 2)

        Col.append(col)
        Q1.append(q1)
        Q3.append(q3)
        IQR.append(iqr)
        LL.append(lower_limit)
        UL.append(upper_limit)
        Count.append(count)
        Percent.append(percent)
        Min.append(df[col].min())
        Max.append(df[col].max())

    df = pd.DataFrame(data = {'Feature': Col, 'Q1': Q1, 'Q3': Q3, 'IQR': IQR, 'Minimum': Min,
                              'Maximum': Max,'Lower Limit': LL, 'Upper Limit': UL,
                              'Count of Outliers': Count, 'Outlier %': Percent})
    df.set_index(['Feature'], inplace = True)
    return df