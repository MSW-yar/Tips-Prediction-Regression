# Tips Prediction — Regression Analysis

**Author:** Muhammad Shaheryar Wasim  
**GitHub:** MSW-yar  
**Tools:** Python 3, Google Colab, scikit-learn  
**Domain:** Machine Learning — Regression  
**Level:** Beginner ML

---

## Overview

This project builds and compares three regression models to predict the tip amount a restaurant customer will leave, based on factors including total bill, party size, gender, day of the week, meal time, and smoking status.

The dataset is the classic `tips` dataset from the Seaborn library — 243 real restaurant transactions from a single US restaurant.

---

## Dataset

| Attribute | Detail |
|-----------|--------|
| Source | Seaborn `tips` dataset |
| Records | 243 transactions (1 duplicate removed) |
| Features | 7 columns |
| Target | `tip` — tip amount in USD |
| Missing Values | 0 |

### Features

| Feature | Type | Description |
|---------|------|-------------|
| total_bill | Numeric | Total bill amount ($) |
| sex | Categorical | Gender of bill payer |
| smoker | Categorical | Smoking section (Yes/No) |
| day | Categorical | Day of week (Thu/Fri/Sat/Sun) |
| time | Categorical | Meal time (Lunch/Dinner) |
| size | Numeric | Party size |

---

## Project Structure

```
tips-prediction-regression/
│
├── tips_prediction.ipynb   # Full Jupyter notebook (4 weeks)
├── README.md               # This file
├── requirements.txt        # Python dependencies
└── report.md               # In-depth analytical report
```

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Upload `tips_prediction.ipynb` to Google Colab
2. Run all cells — dataset loads automatically from Seaborn

### Option 2 — Local Jupyter
```bash
pip install -r requirements.txt
jupyter notebook tips_prediction.ipynb
```

No external data file needed — the dataset is loaded directly from `seaborn.load_dataset('tips')`.

---

## Methodology

### Week 1 — Domain Understanding
- Researched tipping behavior patterns across different contexts
- Identified key factors influencing tip amounts
- Loaded and inspected the tips dataset

### Week 2 — Data Cleaning, Preprocessing & EDA
- Confirmed 0 missing values; removed 1 duplicate row
- Detected 8 outliers using IQR method — retained (legitimate behavior)
- Applied one-hot encoding to all categorical variables (`drop_first=True` to avoid dummy variable trap)
- Created correlation heatmap confirming `total_bill` as dominant predictor (r=0.676)
- Generated distribution plots, box plots by category, and scatter plots

### Week 3 — Model Building
- Performed 80/20 train-test split
- Applied `StandardScaler` **after** the split (fit on training only) to prevent data leakage
- Trained three models: Linear Regression, Decision Tree, Random Forest

### Week 4 — Evaluation & Visualization
- Computed MAE, RMSE, R² for all models
- Generated actual vs. predicted plots and residual analysis
- Extracted feature importance rankings from Random Forest

---

## Results

### Model Performance

| Model | MAE ($) | RMSE ($) | R² Score |
|-------|---------|----------|----------|
| Linear Regression | 0.7981 | 1.0746 | 0.519 |
| **Decision Tree** | **0.6972** | **0.9417** | **0.638** |
| Random Forest | 0.7534 | 1.0473 | 0.548 |

**Winner: Decision Tree Regressor (R² = 0.638)**

### Feature Importance (Random Forest)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | total_bill | 77.8% |
| 2 | smoker_Yes | 8.4% |
| 3 | size | 6.2% |
| 4–8 | day/time/sex variables | 7.6% combined |

### Key Behavioral Insights

- **Sunday tips > Thursday tips** — weekend dining generates higher gratuity
- **Dinner tips > Lunch tips** — evening meals correlate with more generous tipping
- **Non-smokers tip slightly more** than smokers on average
- **Total bill explains ~68% of tip variance** — the bill amount is by far the strongest predictor

---

## Key Lessons Learned

1. **Data leakage prevention** — StandardScaler must be fit on training data only, then applied to both sets
2. **Simpler models can win** — Decision Tree outperformed Random Forest on this small dataset (243 rows)
3. **Dummy variable trap** — `drop_first=True` in `pd.get_dummies()` is essential to avoid multicollinearity
4. **R² ceiling** — No model exceeded 0.64 because human tipping involves unmeasured factors (service quality, mood, cultural background)
5. **Residual analysis** — Linear Regression residuals showed mild heteroscedasticity; Decision Tree showed more systematic patterns

---

## Limitations

- Small dataset (243 observations) limits model generalizability
- Single restaurant — results may not generalize across different venues or regions
- No service quality or customer satisfaction data available
- Categorical imbalance across days (more weekend data)
