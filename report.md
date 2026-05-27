# In-Depth Analytical Report
# Tips Prediction — Regression Analysis

**Author:** Muhammad Shaheryar Wasim  
**Program:** MS Business Analytics, Mercy University New York  
**Tools:** Python 3, Google Colab, scikit-learn, seaborn  
**Period Covered:** January 2026

---

## 1. Introduction

### 1.1 Project Background

Tipping behavior in the service industry is a well-studied but complex phenomenon. The amount a customer leaves as a gratuity is influenced by a combination of observable factors — such as the bill amount, party size, and day of the week — and unobservable factors such as service quality, mood, and cultural background. Quantifying the predictable portion of tipping behavior has practical implications for revenue forecasting, staffing decisions, and service optimization in the hospitality industry.

This project applies supervised machine learning regression techniques to predict tip amounts from observable transaction-level features using the classic restaurant tips dataset. Three models of increasing complexity are trained, evaluated, and compared: Linear Regression, Decision Tree Regressor, and Random Forest Regressor.

### 1.2 Objectives

1. Identify which features most strongly predict tip amount
2. Build and compare three regression models on prediction accuracy
3. Extract actionable behavioral insights about tipping patterns
4. Demonstrate proper ML pipeline practices including data leakage prevention

### 1.3 Relevance to MS Business Analytics

This project builds competency in the following MS Business Analytics domains:

- **Supervised machine learning** — training, evaluating, and selecting regression models
- **Feature engineering** — encoding categorical variables and scaling features correctly
- **Model evaluation** — interpreting MAE, RMSE, and R² in a business context
- **Data pipeline design** — applying the correct order of preprocessing steps to prevent leakage
- **Behavioral analytics** — deriving business-relevant insights from customer transaction data

---

## 2. Dataset Description

The tips dataset is a real collection of 244 restaurant transactions recorded at a single US restaurant. It was originally published by Bryant and Smith (1995) and is included in the Seaborn Python library.

### 2.1 Variables

| Variable | Type | Range/Categories | Description |
|----------|------|-----------------|-------------|
| total_bill | Continuous | $3.07 – $50.81 | Total bill amount |
| tip | Continuous | $1.00 – $10.00 | Tip amount (target) |
| sex | Categorical | Male, Female | Gender of bill payer |
| smoker | Categorical | Yes, No | Smoking section |
| day | Categorical | Thur, Fri, Sat, Sun | Day of week |
| time | Categorical | Lunch, Dinner | Meal time |
| size | Discrete | 1 – 6 | Party size |

### 2.2 Target Variable Distribution

- Mean tip: $2.998
- Median tip: $2.900
- Standard deviation: $1.384
- Range: $1.00 – $10.00
- Distribution: Right-skewed with a few high-value outliers

---

## 3. Methodology

### 3.1 Data Cleaning

**Missing values:** Zero missing values confirmed across all columns.

**Duplicates:** One exact duplicate row was identified and removed, leaving 243 clean records.

**Outlier handling:** Eight statistical outliers were detected in the tip and total_bill columns using the IQR method. After domain review, all were retained — they represent genuine high-tipping customers or large-party transactions, not data entry errors. Removing them would have artificially suppressed the model's ability to predict generous tippers.

### 3.2 Exploratory Data Analysis

**Key correlations:**

| Pair | Pearson r | Interpretation |
|------|-----------|----------------|
| total_bill ↔ tip | 0.676 | Strong positive — bill size drives tip |
| size ↔ tip | 0.489 | Moderate — larger parties tip more |
| size ↔ total_bill | 0.598 | Expected — larger parties have bigger bills |

**Categorical patterns:**
- Sunday generates the highest median tips ($3.15), Thursday the lowest ($2.56)
- Dinner sessions produce higher tips than Lunch sessions
- Non-smokers tip marginally more than smokers on average
- Male bill-payers tip slightly more in absolute terms, but females show higher tip-to-bill ratio

### 3.3 Feature Engineering

Categorical variables were encoded using one-hot encoding with `drop_first=True` to avoid the dummy variable trap. This transforms the 7 original columns into 9 features:

- `total_bill`, `size` (unchanged numeric)
- `sex_Male`, `smoker_Yes`, `day_Fri`, `day_Sat`, `day_Sun`, `time_Dinner` (encoded)

### 3.4 Data Pipeline — Leakage Prevention

A critical learning from this project was the correct ordering of the ML pipeline:

```
WRONG order:  Scale all data → Split → Train → Evaluate
CORRECT order: Split → Fit scaler on TRAIN only → Transform train → Transform test
```

Fitting the scaler on the full dataset before splitting causes **data leakage** — the test set's statistical properties influence the scaling of the training data, leading to overly optimistic evaluation metrics that don't reflect real-world performance.

### 3.5 Train-Test Split

- Split ratio: 80% training / 20% testing
- Training set: 194 samples
- Test set: 49 samples
- `random_state=42` for reproducibility

---

## 4. Model Building

### 4.1 Linear Regression

Linear Regression assumes a linear relationship between features and the target. It is the standard baseline for any regression problem.

**Key coefficients (top 3):**
- `total_bill` — strongest positive predictor (largest absolute coefficient)
- `size` — second most influential
- `smoker_Yes` — negative effect on predicted tip

**Assumption check:** Residuals showed mild heteroscedasticity — variance increased at higher predicted values — indicating the linear assumption is slightly violated for larger bills. This explains why more flexible models outperform it.

### 4.2 Decision Tree Regressor

Decision Tree partitions the feature space into rectangular regions and predicts the mean target value in each region. It makes no distributional assumptions and naturally captures non-linear relationships.

**Configuration:** Default parameters (`random_state=42`)

**Why it outperformed Random Forest:** With only 243 observations, the dataset is small enough that a single well-fitted tree can capture the dominant patterns without overfitting — particularly because `total_bill` alone explains the majority of variance (77.8% feature importance).

### 4.3 Random Forest Regressor

Random Forest builds 100 decision trees on bootstrap samples and averages their predictions. It generally outperforms a single tree on larger datasets by reducing variance through ensemble averaging.

**Configuration:** `n_estimators=100`, `random_state=42`

**Why it underperformed Decision Tree here:** With only 243 observations, the ensemble's averaging effect smooths out genuine signal along with noise — reducing the ability to fit the specific patterns in this small dataset.

---

## 5. Results and Evaluation

### 5.1 Performance Metrics

| Model | MAE ($) | RMSE ($) | R² |
|-------|---------|----------|----|
| Linear Regression | 0.7981 | 1.0746 | 0.519 |
| **Decision Tree** | **0.6972** | **0.9417** | **0.638** |
| Random Forest | 0.7534 | 1.0473 | 0.548 |

**Decision Tree is the best model** with the lowest error on all three metrics.

**Interpreting R² = 0.638:** The model explains 63.8% of the variance in tip amounts. The remaining 36.2% is attributable to unobservable factors — service quality, customer mood, cultural norms, and individual generosity — which are inherently unpredictable from transaction data alone. This R² ceiling is not a modeling failure; it reflects the fundamental limits of the available features.

### 5.2 Feature Importance

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | total_bill | 77.8% |
| 2 | smoker_Yes | 8.4% |
| 3 | size | 6.2% |
| 4 | day_Sun | 2.7% |
| 5 | day_Sat | 2.1% |
| 6–8 | time, sex, day_Fri | 2.8% combined |

`total_bill` dominates with nearly 78% of predictive importance — confirming the economic intuition that tip size is primarily a function of bill size, which aligns with the standard 15–20% tipping norm.

### 5.3 Residual Analysis

**Linear Regression:** Residuals showed mild heteroscedasticity — slightly larger errors at higher predicted values, suggesting a non-linear component in the bill–tip relationship at premium price points.

**Decision Tree:** More systematic residual patterns, with some clustering — consistent with the tree's discrete prediction structure (predicts the mean of leaf nodes).

**Random Forest:** Most randomly distributed residuals, indicating better general fit, but slightly larger overall errors due to over-smoothing.

---

## 6. Business and Practical Implications

### 6.1 For Restaurant Management

- **Revenue forecasting:** With R²=0.638, the model can provide reasonable tip revenue estimates for a given shift's projected billing volume, useful for server scheduling and tip pool planning.
- **High-tip opportunities:** Large-party Sunday dinner bookings are the highest-value tipping scenarios — staff scheduling should prioritize experienced servers for these slots.
- **Smoking section insight:** Non-smoking sections generate marginally higher tips, which may factor into floor layout optimization.

### 6.2 For Data Science Practice

- **Pipeline discipline matters:** Incorrect scaling before splitting produces misleadingly good validation metrics that collapse in production.
- **Model complexity ≠ model performance:** On small datasets, simpler models often generalize better.
- **Feature importance is asymmetric:** When one feature dominates (77.8%), additional features provide marginal predictive value — adding more variables would not meaningfully improve R².

---

## 7. Limitations and Future Work

### 7.1 Limitations

- **Single restaurant, limited period** — findings may not generalize to other dining contexts
- **Small sample size (243)** — constrains both model training and the statistical confidence of behavioral patterns
- **No service quality data** — the most impactful unmeasured variable
- **Time dimension absent** — no timestamps to analyze tipping trends over time
- **Class imbalance by day** — weekends overrepresented, potentially biasing day-of-week coefficients

### 7.2 Future Work

- Collect a larger multi-restaurant dataset to test generalizability
- Add service rating as a feature (even a simple 1–5 score) — expected to significantly improve R²
- Explore tip-as-percentage-of-bill as the target variable instead of absolute tip amount
- Apply cross-validation (5-fold) for more robust model evaluation
- Test XGBoost and Ridge Regression for potential performance improvements
- Build a simple deployment-ready prediction API using Flask or FastAPI

---

## 8. Conclusion

This project successfully demonstrates the complete supervised ML regression pipeline from data loading through model selection. The Decision Tree Regressor achieves the best performance with R²=0.638 and RMSE=$0.94, confirming that total bill amount is the dominant predictor of tip size (77.8% feature importance).

The most valuable outcome extends beyond the model performance metrics — the project reinforced critical ML engineering principles around data leakage prevention, appropriate model complexity selection for small datasets, and the honest interpretation of R² as a measure of explainable versus inherently unpredictable variance.

For a hospitality business, even a moderate R² of 0.638 translates to actionable shift-level revenue forecasting capability, making this a genuinely deployable analytics tool in the right operational context.

---

*Report prepared as part of MS Business Analytics portfolio — Mercy University New York*
