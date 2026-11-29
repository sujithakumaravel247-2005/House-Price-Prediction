# House Price Prediction — Ames Housing

A regression project that analyzes housing features, cleans and engineers the dataset, compares six machine-learning models, and identifies the features most strongly associated with house sale prices.

## Project Overview

This project uses the Ames, Iowa housing dataset containing **1,460 houses and 79 explanatory features**, with `SalePrice` as the target variable. The workflow covers exploratory data analysis (EDA), data cleaning, feature engineering, model training and comparison, feature-importance analysis, and practical insights for home buyers.

## Objectives

- Explore the distribution of house sale prices and relationships between features and the target.
- Handle missing data based on the meaning of each feature.
- Identify and remove the two visually confirmed large-living-area/low-price outliers.
- Engineer useful features related to living area, bathrooms, house age, remodeling, and property amenities.
- Train and compare six regression algorithms.
- Evaluate models with RMSE, MAE, R², and cross-validation.
- Interpret important house-price drivers and derive buyer-oriented observations.

## Dataset

- **Location:** Ames, Iowa
- **Original records:** 1,460 houses
- **Features:** 79 explanatory features
- **Target:** `SalePrice`
- **After outlier removal:** 1,458 records

The notebook reads the dataset from `data.csv`. Make sure this file is available in the expected working directory when running the notebook. Dataset files are not included in this repository unless you upload them separately.

## Workflow

### 1. Exploratory Data Analysis
- Examine the target variable distribution and its right skew.
- Inspect missing-value patterns.
- Analyze numerical correlations with `SalePrice`.
- Visualize relationships such as overall quality, living area, basement area, and neighborhood.
- Identify two extreme `GrLivArea` outliers with unusually low sale prices.

### 2. Data Cleaning
- Removed two identified outlier records, leaving **1,458 rows**.
- Filled feature-related missing values with `None` where missingness means the property does not have that feature.
- Filled appropriate numerical absence values with `0`.
- Imputed `LotFrontage` using the median within each neighborhood.
- Filled a small number of remaining categorical missing values using their mode.
- Confirmed that **no missing values remained** after cleaning.

### 3. Feature Engineering
Created additional features:
- `TotalSF` — total basement, first-floor, and second-floor square footage.
- `TotalBath` — total bathrooms, counting half-baths as 0.5.
- `HouseAge` — house age at the time of sale.
- `YearsSinceRemodel` — years since remodeling at the time of sale.
- Binary flags such as `HasPool`, `HasGarage`, `HasFireplace`, `Has2ndFloor`, `IsRemodeled`, and `IsNew`.

### 4. Encoding and Transformation
- Ordinal-encoded quality and condition features using their natural order.
- One-hot encoded nominal categorical variables.
- Applied `log1p` transformation to `SalePrice`.
- Applied `log1p` to numeric features with absolute skew greater than 0.75.
- Standardized features for the linear models.

### 5. Model Training and Evaluation
- Train/test split: **80% training and 20% testing**
- Training records: **1,166**
- Test records: **292**
- Cross-validation: **5-fold**
- Random state: **42**

## Models Compared

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest Regressor
5. Gradient Boosting Regressor
6. HistGradientBoosting Regressor

## Model Results

Results reported by the notebook:

| Model | Test RMSE (log) | CV RMSE (log, mean) | CV RMSE (log, std) | RMSE ($) | MAE ($) | R² |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.1288 | 0.1288 | 0.0111 | 22,148 | 15,230 | 0.9015 |
| Ridge Regression | 0.1223 | 0.1265 | 0.0103 | 21,997 | 15,143 | 0.9113 |
| Lasso Regression | 0.1225 | 0.1206 | 0.0087 | 21,344 | 14,742 | 0.9110 |
| Random Forest | 0.1450 | 0.1365 | 0.0121 | 23,104 | 16,240 | 0.8753 |
| **Gradient Boosting** | **0.1211** | 0.1238 | 0.0082 | **19,469** | **13,871** | **0.9130** |
| HistGradientBoosting | 0.1212 | **0.1234** | **0.0058** | 19,959 | 14,162 | 0.9128 |

**Best test-set model:** Gradient Boosting, with a test R² of **0.9130**, RMSE of **$19,469**, and MAE of **$13,871**. HistGradientBoosting had the lowest mean cross-validation RMSE (log) and the lowest cross-validation standard deviation among the models shown.

## Important Features

Random Forest feature importance highlighted these as the strongest predictors in the notebook:

- `TotalSF` — total living area
- `OverallQual` — overall material and finish quality
- `GarageArea` and `GarageCars`
- `TotalBath`
- `GrLivArea`
- `LotArea`
- `YearsSinceRemodel`
- `HouseAge`

The EDA also showed that neighborhood has a strong relationship with sale prices.

## Buyer-Oriented Insights

The notebook explores median sale price, median price per square foot, average quality, and the number of properties by neighborhood.

Some practical observations from the analysis:
- Consider the trade-off between house size and neighborhood/location.
- Compare price per square foot when assessing relative value.
- A recently remodeled older home may offer value compared with newer construction.
- Overall quality, garage/basement features, and bathroom count can be useful comparison factors.

These are exploratory, dataset-based observations—not financial or real-estate advice.

## Challenges and Solutions

- **Meaningful missing values:** Some missing entries indicate that a feature is absent (such as a pool or fence). These were filled with `None` or `0` according to feature meaning.
- **Skewed target/features:** Log transformations were used to reduce skew.
- **Outliers:** Two extreme living-area/price observations were removed after visual inspection.
- **Categorical feature encoding:** Ordinal encoding preserved ordering for quality-scale features; one-hot encoding was used for nominal categories.
- **Fair model comparison:** A shared evaluation function and consistent split/CV approach were used to compare the six models.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Jupyter Notebook

## Repository Structure

```text
house-price-prediction/
├── README.md
├── house_price_prediction_FINAL.ipynb
├── data.csv                  # dataset file required by notebook (if included)
└── requirements.txt
```

Adjust the notebook filename and dataset-file entry to match the files you actually upload. If you do not include `data.csv`, obtain the dataset and place it in the notebook's expected location before running.

## How to Run

1. Clone or download this repository.
2. Ensure `data.csv` is available in the notebook's working directory.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook in Jupyter Notebook or Google Colab.
5. Run the cells from top to bottom.

## Future Improvements

- Add a reusable preprocessing/model pipeline.
- Tune model hyperparameters systematically.
- Explore additional feature-selection techniques.
- Add more detailed residual diagnostics and model interpretability.
- Deploy an interactive house-price prediction demo.

## Author

**Sujitha Kumaravel**  
Aspiring Machine Learning Engineer | Data Analyst

