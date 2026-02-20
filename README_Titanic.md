# 🚢 Titanic Survival Prediction

A classic machine learning project that predicts passenger survival on the Titanic using a Random Forest Classifier, with comprehensive exploratory data analysis.

## Overview

Using the famous [Titanic dataset](https://www.kaggle.com/competitions/titanic), this project covers the full ML workflow — data exploration, cleaning, feature engineering, model training, and prediction on unseen test data.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (RandomForestClassifier, LabelEncoder, StratifiedShuffleSplit)

## Approach

### 1. Exploratory Data Analysis
- Analyzed survival rates by **gender** (females: ~74%, males: ~19%)
- Examined **class-based** patterns (1st class had highest survival rate)
- Explored age distribution, fare analysis, and correlations
- Identified missing values in Age (177), Cabin (687), Embarked (2)

### 2. Data Preprocessing
- **Age**: Imputed with median (robust to outliers)
- **Embarked**: Filled 2 nulls with mode ('S' — Southampton)
- **Cabin**: Dropped (77% missing — too sparse to impute)
- Dropped non-predictive columns: PassengerId, Name, Ticket
- Encoded Sex and Embarked using LabelEncoder

### 3. Model Training
- Used **StratifiedShuffleSplit** (80/20 split) to preserve class balance
- Trained **RandomForestClassifier** (100 trees, default hyperparameters)
- Also trained on full dataset for final test predictions

## Results

| Metric | Value |
|--------|-------|
| Training Accuracy | 100% |
| Test Accuracy | ~90.6% |

> The gap suggests some overfitting — could be improved with hyperparameter tuning (max_depth, min_samples_split, etc.)

## How to Run

```bash
pip install pandas numpy scikit-learn
jupyter notebook "Titanic_edited.ipynb"
```

## Project Structure

```
├── Titanic_edited.ipynb   # Full pipeline (EDA → Prediction), fully commented
├── titanic.csv            # Training dataset
├── testtitanic.csv        # Test dataset for predictions
└── README.md
```

## Key Insights

- **Gender** was the strongest survival predictor ("women and children first")
- **Pclass** had moderate negative correlation with survival (first class > third class)
- **Age** had weak correlation with survival on its own
- Fare patterns reflected class differences — 1st class average fare ~84 vs 3rd class ~14
