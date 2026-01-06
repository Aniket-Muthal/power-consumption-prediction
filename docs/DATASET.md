# 🗂 Dataset Documentation

## 📌 Dataset Overview
This project uses a structured tabular dataset containing historical power consumption records along with environmental and radiation-related features. The dataset supports a **supervised regression** task where the objective is to predict power consumption.

- **Source:** Kaggle - *Wellington Zone 1 Power Consumption*
- **Data Type:** Tabular
- **Rows:** **52,583**
- **Target Variable:** ` Power Consumption in A Zone`
- **Temporal Features:** Not included

> ⚠️ The absence of time-based features (hour, day, seasonality) limits the model’s ability to capture cyclical demand patterns.

---

## 📐 Raw Feature Description

| Feature | Description |
|-------|------------|
| `Sr no.` | Record identifier |
| `Temperature` | The temperature in Celsius at the specific location |
| `Humidity` | The relative humidity percentage at the location (g/m³ – grams of water vapor per cubic meter) |
| `Air Quality Index (PM)` | An index representing air quality in the area (particles in micrograms per cubic meter) |
| `Cloudiness` | Cloud coverage indicator |
| `Wind Speed` | The speed of the wind at the location (nautical miles per hour) |
| `General Diffuse Flows` | Refers to the amount/intensity of diffuse solar radiation in a specific area (m²/s) |
| `Diffuse Flows` | The measure of diffuse solar radiation (m²/s) |
| `Power Consumption in A Zone` | The power consumption in Zone 1 (target variable) measured in kilowatt rating (KWR) |

---

## 🧹 Data Cleaning
Module: `src/components/data_cleaning.py`

The cleaning stage standardizes raw data into a consistent, analysis-ready format.

### Cleaning Steps

### 1️⃣ Duplicate Removal
- Exact duplicate rows are dropped.

### 2️⃣ Column Name Standardization
- All column names are:
  - Lowercased
  - Trimmed
  - Converted to snake_case
- Known inconsistencies are normalized:
  - `air_quality_index_(pm)` - `air_quality_index`
  - ` power_consumption_in_a_zone` - `power_consumption`

### 3️⃣ Numeric Parsing & Unit Cleanup
Several numeric columns contain unit artifacts or stray characters:

| Column | Cleaning Logic |
|------|---------------|
| `temperature` | Removes `CD`, `dc`, trims whitespace |
| `humidity` | Removes trailing `i`, trims whitespace |
| All numeric columns | Coerced using `errors='coerce'` |

Invalid values are converted to `NaN`.

### 4️⃣ Type Enforcement
- `s_no` is preserved as a string identifier
- All other columns are explicitly cast to numeric types

---

## 🔀 Dataset Splitting Strategy

The cleaned dataset is split into **training**, **validation**, and **test** sets to support robust model development and unbiased evaluation.

### Split Ratios
| Dataset | Percentage | Purpose |
|------|-----------|--------|
| Training | 80% | Model training and feature learning |
| Validation | 10% | Hyperparameter tuning and model selection |
| Test | 10% | Final, unbiased performance evaluation |

### Rationale
- **Training set** is used to fit the model and preprocessing transformers.
- **Validation set** is used during experimentation to compare models and tune hyperparameters.
- **Test set** is held out entirely until final evaluation to estimate real-world performance.

This three-way split ensures:
- Reduced risk of overfitting
- Reliable model comparison
- Honest performance reporting

### Implementation Notes
- Splitting is performed **after data cleaning** and **before refinement and feature engineering**.
- The same split indices are reused across all downstream pipeline stages to maintain consistency.
- Random state is fixed to ensure reproducibility.

### Production Considerations
- In production, future data should be treated as **out-of-sample test data**.
- Periodic retraining is recommended to address data drift.

---


## 🔧 Data Refinement & Imputation
Module: `src/components/transformer_refinement.py`

This stage ensures **schema stability and missing-value robustness** across training and inference.

### Responsibilities

#### 🗑 Column Dropping
- Irrelevant or non-model features are removed:
  - `s_no`

#### 🔁 Imputation Strategy

| Feature Type | Strategy | Features |
|--------------|----------|---------|
| Categorical | Most frequent | `air_quality_index`, `cloudiness` |
| Numerical | Median | `temperature`, `humidity`, `wind_speed`, `general_diffuse_flows`, `diffuse_flows` |

- Implemented using `ColumnTransformer`
- Guarantees identical feature ordering across runs

#### 🧱 Schema Preservation
- Output feature names are explicitly stored
- Prevents training–serving skew
- Ensures inference compatibility

---

## ⚙️ Feature Engineering & Enrichment
Module: `src/components/transformer_enrichment.py`

This stage derives new informative features and transforms skewed distributions.

### 🔧 Derived Features

| Feature | Description |
|-------|------------|
| `sqrt_temp_humidity` | √(temperature × humidity) |
| `outlier_diffuse_flow` | Binary flag for high diffuse flow |
| `outlier_gen_diffuse_flow` | Binary flag for high general diffuse flow |
| `log_diffuse_ratio` | Log-transformed diffuse/general ratio |

### 🔁 Feature Transformations
- `general_diffuse_flows` - `log1p(general_diffuse_flows)`
- `diffuse_flows` - `log1p(diffuse_flows)`

### 🗑 Dropped Features
After enrichment, the following are removed:
- `air_quality_index`
- Original `general_diffuse_flows`
- Original `diffuse_flows`

---

## 📊 Feature Scaling
- All enriched numeric features are scaled using **StandardScaler**
- Mean = 0, Standard deviation = 1
- Produces model-ready numeric tensors

---

## ✅ Final Dataset Characteristics

- Fully numeric feature matrix
- Engineered features enhance predictive signal
- Robust handling of missing values
- Stable schema across training and inference
- Compatible with:
  - Random Forest
  - XGBoost
  - Other regression models

---

## 🧠 Design Principles
- Modular, reusable transformers
- Deterministic transformations
- Training–serving parity
- Serializable preprocessing pipeline

---

## 📎 Related Documentation
- Pipeline overview - `README.md`

---