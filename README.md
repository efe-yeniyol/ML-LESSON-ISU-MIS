# MIS304 - Machine Learning Applications

## Wine Quality Classification Project

This repository is prepared for students of **Istinye University MIS304 - Machine Learning Applications**. It contains a complete, step-by-step machine learning project using the **UCI Red Wine Quality** dataset.

The goal of the project is to convert wine quality scores into a binary classification problem and compare multiple machine learning models.

## Project Objective

The original `quality` score is converted into two classes:

- `0`: Low quality wine, `quality <= 5`
- `1`: High quality wine, `quality >= 6`

The project trains and compares 8 machine learning models using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Dataset

Dataset source: **UCI Machine Learning Repository - Wine Quality Dataset**

Red wine CSV file:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
```

The dataset contains physicochemical measurements of red wine samples, such as acidity, sugar, chlorides, density, pH, sulphates, alcohol, and quality score.

## Repository Structure

```text
.
├── data/                         # Dataset is saved here after the first run
├── outputs/                      # Generated plots, model file, and result table
├── scripts/
│   ├── 01_data_preprocessing.py  # Load data, create binary target, inspect outliers
│   ├── 02_eda_plots.py           # Create class distribution, correlation, histogram plots
│   ├── 03_train_models.py        # Train 8 machine learning models
│   └── 04_compare_models.py      # Compare models and generate evaluation outputs
├── src/wine_quality_ml/          # Shared helper modules
├── run_all.py                    # Runs the full project pipeline
├── requirements.txt              # Required Python packages
└── README.md                     # Project explanation and usage guide
```

## Models Used

This project uses models from different algorithm families:

- Logistic Regression
- Linear SVC
- SVM with RBF Kernel
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- K-Nearest Neighbors

SMOTE is applied only to the training data to avoid data leakage. Feature scaling is handled inside model pipelines where needed.

## Installation

First, clone the repository:

```bash
git clone https://github.com/efe-yeniyol/ML-LESSON-ISU-MIS.git
cd ML-LESSON-ISU-MIS
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Important Note for macOS Users

XGBoost may require OpenMP runtime on macOS. If XGBoost does not run, install `libomp`:

```bash
brew install libomp
```

If `libomp` is not installed, the project still runs by using a fallback boosting model: `HistGradientBoostingClassifier`.

## Running the Full Project

To run all steps at once:

```bash
python run_all.py
```

This command runs:

1. Data preprocessing
2. Exploratory data analysis plots
3. Model training
4. Model comparison

## Running Each Step Separately

Data preprocessing:

```bash
python scripts/01_data_preprocessing.py
```

Exploratory data analysis plots:

```bash
python scripts/02_eda_plots.py
```

Model training:

```bash
python scripts/03_train_models.py
```

Model comparison:

```bash
python scripts/04_compare_models.py
```

Note: Run `scripts/03_train_models.py` before `scripts/04_compare_models.py`.

## Outputs

Generated files are saved in the `outputs/` folder:

- `class_distribution.png`
- `correlation_heatmap.png`
- `feature_histograms.png`
- `trained_models.joblib`
- `model_results.csv`
- `confusion_matrices.png`
- `roc_curves.png`

## If the Dataset Does Not Download Automatically

On the first run, the dataset is downloaded automatically from UCI and saved as:

```text
data/winequality-red.csv
```

If the automatic download fails, download the CSV manually from:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
```

Then place it inside the `data/` folder with this exact filename:

```text
winequality-red.csv
```

## Educational Purpose

This repository is intended as a learning resource for MIS304 students. It demonstrates:

- Data loading and inspection
- Binary target creation
- Exploratory data analysis
- Train-test split
- SMOTE for class imbalance
- Feature scaling with pipelines
- Training multiple classification models
- Comparing models with common classification metrics
- Saving plots, model outputs, and result tables

Students are encouraged to run the scripts, inspect the outputs, and modify model parameters to observe how results change.
