# Insurance Premium Prediction

## Goal

Predict insurance premium amounts using a regression model based on customer demographic, health, and policy information. The target variable is **Premium Amount** (continuous).

## Dataset

**Features (19 total):**
- **Numeric:** Age, Annual Income, Number of Dependents, Health Score, Previous Claims, Vehicle Age, Credit Score, Insurance Duration, Policy Start Date
- **Categorical:**
  - *Ordinal:* Education Level, Policy Type, Customer Feedback, Exercise Frequency
  - *Nominal:* Gender, Marital Status, Occupation, Location, Smoking Status, Property Type

## Approach

### 1. Baseline Models (No Feature Engineering)
- Established baseline performance by dropping missing values
- Tested models that handle categorical data natively: LightGBM and YDF
- Tested GLM (Gamma/Gaussian) and Keras Neural Network on numeric features only

### 2. Feature Engineering - Cyclical Features
- Converted Policy Start Date to cyclical features (sin/cos transformations for year and month)

### 3. Feature Engineering - Categorical Encoding
- Applied ordinal encoding to: Education Level, Policy Type, Customer Feedback, Exercise Frequency
- Applied one-hot encoding to: Gender, Marital Status, Occupation, Location, Smoking Status, Property Type
- Enabled GLM and Keras models to utilize all features

### 4. Missing Value Imputation
- Used SimpleImputer with "most frequent" strategy
- Prepared final datasets for model training and submission

## Models Tested

1. **LightGBM Regressor** - Gradient boosting with native categorical support
2. **GLM (Generalized Linear Model)** - Gamma and Gaussian families with optional regularization
3. **YDF (Yggdrasil Decision Forests)** - Gradient boosted trees with native missing value handling
4. **Keras Neural Network** - Deep learning with 5 hidden layers, dropout, and batch normalization

## Evaluation

- Used 5-fold cross-validation for all models
- Primary metric: Root Mean Squared Log Error (RMSLE)
- Target variable was log-transformed (log1p) to handle skewness

## Results

Performance improved progressively through feature engineering stages:
- Adding cyclical date features improved model understanding of temporal patterns
- Encoding categorical variables enabled GLM and Keras to leverage full feature set
- LightGBM and YDF demonstrated strong performance with their native categorical handling

## Interpretation

All models' validation error capped at around 1.08 with the exception of LightGBM and YDF which both performed better without parameter tuning.
The plateau in validation error suggests that none of the models have learned an important relationship that makes a significant difference in performance.

## Future Plans / Improvements

- Compare test and validation scores to get a better understanding of the learning curve
- Examine and compare SHAP values for each model
- Improve regularization for the GLM and Neural Network models.
