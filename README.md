# ⚡ Power Consumption Prediction - End-to-End Machine Learning Pipeline

![Python](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview
This project implements a **production-style, end-to-end machine learning pipeline** to predict power consumption using structured tabular data. It demonstrates the complete ML lifecycle - from raw data ingestion and validation to feature engineering, model training, evaluation, and inference - following industry best practices.

The repository showcases:
- **Modular**, reusable pipeline components
- Clear separation between **experimentation** and **production code**
- Robust **configuration, logging, and reproducibility**
- Portfolio-ready artifacts and results

> ⚠️ **Note**  
> Runtime-generated datasets and artifacts are committed intentionally for portfolio purposes.  
> In a real production environment, these artifacts would be generated dynamically and stored outside version control.

---

## 🚀 Quick Start
```bash
# Clone repo
git clone https://github.com/Aniket-Muthal/power-consumption-prediction.git
cd power-consumption-prediction

# Set up environment (Conda recommended)
conda env create -f environment.yml
conda activate power_env

# Run end-to-end training
python main.py

# Run batch inference
python inference.py
```

---

## 🎯 Problem Statement
Accurate forecasting of power consumption is critical for:
- Energy demand planning
- Load balancing
- Operational cost optimization

This project builds a **supervised ML model** that learns historical patterns in power usage and predicts future consumption based on engineered features.

---

## 🧠 Solution Approach
The solution follows a **layered, modular pipeline** architecture:

1. Data Validation & Cleaning  
2. Train / Validation / Test Split  
3. Data Refinement & Imputation  
4. Feature Engineering & Transformation  
5. Model Training  
6. Model Evaluation  
7. Inference Pipeline

Each stage is first explored in notebooks, then implemented as **standalone, modular Python components**, and finally orchestrated via the centralized pipeline `main.py`.

> ⚡ **Pipeline Diagram:** [View Diagram](images/pipeline_diagram.png) for visual representation of the workflow.

---

## 🗂️ Repository Structure
```
├── artifacts/                  # Runtime-generated ML artifacts (committed for portfolio)
│   ├── model/                  # Trained model
│   ├── transformers/           # Feature transformers
│   ├── pipeline/               # Serialized inference pipeline
│   ├── metrics/                # Evaluation metrics (JSON)
│   └── predictions/            # Batch inference outputs
│
├── data/
│   ├── raw/                    # Original dataset (source of truth)
│   ├── processed/              # Cleaned & refined datasets
│   └── transformed/            # Final model-ready features
│
├── images/                     # Visualizations (EDA, feature importance, diagrams)
├── logs/                       # Pipeline & inference logs
├── notebooks/                  # Experimental & exploratory notebooks
├── src/
│   ├── components/             # Core ML pipeline stages
│   ├── core/                   # Configurations & logging
│   └── utils/                  # IO and analysis utilities
├── main.py                     # End-to-end pipeline orchestration
├── inference.py                # Batch inference entrypoint
├── environment.yml             # Conda environment definition
├── requirements.txt            # pip dependencies
├── README.md
└── LICENSE
```

---

## 📊 Dataset Overview
- **Source**: Kaggle — `Wellington Zone 1 Power Consumption`  
- **Type**: Tabular  
- **Target variable**: `power_consumption`  
- **Rows**: 52,583  
- **Features**: Numerical; does not include temporal or cyclical features such as time-of-day, day-of-week, or seasonal indicators

A detailed data dictionary, cleaning steps, and transformation summary are documented in [`docs/DATASET.md`](docs/DATASET.md).

---

## 🔁 Machine Learning Pipeline

### 1️⃣ Data Validation & Cleaning
- Perform schema checks  
- Normalize column names  
- Validate data consistency  

Module: [`src/components/data_cleaning.py`](src/components/data_cleaning.py)

### 2️⃣ Dataset Splitting
- Split data into train / validation / test sets  

Module: [`src/components/data_split.py`](src/components/data_split.py)

### 3️⃣ Data Refinement
- Handle missing values  
- Statistical imputation  
- Drop irrelevant features  

Module: [`src/components/transformer_refinement.py`](src/components/transformer_refinement.py)

### 4️⃣ Feature Engineering
- Create derived features  
- Apply feature transformations  
- Scale and encode features  

Module: [`src/components/transformer_enrichment.py`](src/components/transformer_enrichment.py)

### 5️⃣ Model Training
- Train **Random Forest** on transformed datasets  
- Hyperparameters defined in `config.py`  

Module: [`src/components/model.py`](src/components/model.py)

### 6️⃣ Model Evaluation
- Compute validation & test metrics  
- Persist performance metrics to JSON  
- Extract feature importance  

Module: [`src/components/evaluation.py`](src/components/evaluation.py)

### 7️⃣ Inference Pipeline
- Serialize end-to-end pipeline  
- Enable batch predictions  
- Ensure reproducible predictions  

Entry Point: [`inference.py`](inference.py)

---

## 📓 Notebooks
The `notebooks/` directory documents experimentation and reasoning:
- Data cleaning strategies          [`notebooks/01_data_validation_cleaning.ipynb`](notebooks/01_data_validation_cleaning.ipynb)
- Exploratory Data Analysis (EDA)   [`notebooks/03_eda.ipynb`](notebooks/03_eda.ipynb)
- Feature engineering decisions     [`notebooks/05_feature_engineering.ipynb`](notebooks/05_feature_engineering.ipynb)
- Model selection and validation    [`notebooks/06_modeling_and_evaluation.ipynb`](notebooks/06_modeling_and_evaluation.ipynb)

> These notebooks serve as a reference; running `main.py` executes the **production-ready pipeline**.

---

## 🏆 Model Performance Comparison

| Model        | Setting   | Train R2 | Val R2 | Val MAE   |
|--------------|-----------|----------|--------|-----------|
| **XGBoost**  | Baseline  | 0.6457   | 0.5329 | 4135.43   |
|              | Tuned     | 0.7864   | 0.5759 | 3841.68   |
| **Random Forest** | Baseline  | 0.9466   | 0.6224 | 3408.27   |
|              | Tuned     | 0.8402   | 0.6130 | 3534.07   |

**Selected Model:** **Random Forest**  
- Reason: Robust performance, training stability, and interpretable feature importance  
- XGBoost provides a moderate baseline but RF offers more consistent results across metrics

| Dataset | R2 Score | MAE       | RMSE      |
|---------|----------|-----------|-----------|
| Train   | 0.8395   | 2255.16   | 3212.23   |
| Test    | 0.6204   | 3491.56   | 4954.72   |


### Feature Importance
![Feature Importance](images/feature_importance.png)  
*Top features influencing the Random Forest predictions.*

---

## 📊 Artifacts & Outputs
Runtime artifacts are **committed for portfolio purposes**:
- ✅ Trained model (`model.pkl`)  
- ✅ Feature transformers (`refinement_transformer.pkl`, `enrichment_transformer.pkl`)  
- ✅ Serialized inference pipeline (`inference_pipeline.pkl`)  
- ✅ Evaluation metrics (`evaluated_results.json`)  
- ✅ Processed & transformed datasets  
- ✅ Feature importance plots  
- ✅ Logs and prediction outputs  

> ⚠️ In production, artifacts would be dynamically generated and stored in object storage (S3, GCS, MLflow, etc.).

---

## 🛠️ Technologies Used
- Python 3.11  
- Pandas, NumPy, SciPy, Statsmodels  
- Scikit-learn, XGBoost  
- Matplotlib, Seaborn  
- PyArrow, Joblib  

---

## 🚀 How to Run the Project

Follow these steps to set up and run the project:

### 1️⃣ Clone Repository
```bash
git clone https://github.com/Aniket-Muthal/power-consumption-prediction.git
cd power-consumption-prediction
```

> ⚠️ Note: The repository includes pre-generated datasets and model artifacts for portfolio purposes. You can regenerate them by running the pipeline.

### 2️⃣ Set Up Environment
**Option A: Conda (Recommended)**
```bash
conda env create -f environment.yml
conda activate power_env
```
**Option B: pip**
```bash
pip install -r requirements.txt
```

### 3️⃣ Run End-to-End Training Pipeline
```bash
python main.py
```
This will:
- Clean and split raw data
- Refine and engineer features
- Train the Random Forest model
- Evaluate performance metrics
- Persist datasets, models, metrics, and plots

Artifacts will be saved under:
```
data/
artifacts/
images/
logs/
```

### 4️⃣ Run Batch Inference
```bash
python inference.py
```
This will:
- Load the trained inference pipeline
- Run batch predictions on processed data
- Save predictions under:
```
artifacts/predictions/
```

> ✅ After running, you will have a fully trained model, feature transformers, evaluation metrics, and predictions ready for review.

---

## ⚠️ Limitations
- **Moderate R2 Score**: Test R2 ~0.62 indicates some variability remains unexplained  
- **No Temporal Features**: Time-of-day or seasonal patterns are not included  

---

## 🧠 Conclusion & Key Learnings
- Built a fully modular, production-style ML pipeline from raw data to inference  
- Maintained disciplined separation between experimentation and production code  
- Applied systematic data validation, cleaning, and feature engineering  
- Selected the final model using rigorous evaluation metrics  
- Persisted pipeline artifacts to ensure reproducibility and inference

---

## 🔮 Future Improvements 
- Implement model registry and experiment tracking  
- Deploy real-time inference API  
- Automate data validation checks  
- Incorporate temporal/cyclical features for improved forecasting

---

## 📖 Documentation
- Dataset details - [`docs/DATASET.md`](docs/DATASET.md)

---

## 📜 License
MIT License

---

## 👨‍💻 Author & Contact
**Aniket Muthal**  
Machine Learning Practitioner / Data Scientist

Let's connect and advance strategic machine learning together 🚀

📧 Email: [aniketmuthal4@gmail.com]

🔗 LinkedIn: [https://www.linkedin.com/in/aniket-muthal]