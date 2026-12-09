# Forest_Fire_Prediction
Forest Fire Prediction using Machine Learning algorithms.


# 🔥 Forest Fire Area Prediction — My First ML Project

Can we predict how much land a forest fire will burn, using only weather and fire-danger measurements?
This project is my first end-to-end machine learning workflow: explore the data, prepare it, build a model, evaluate it honestly, and work out how to improve it.

## Problem

**Type:** Regression (predict a number)
**Goal:** Predict `area`, the burned area of a forest fire in hectares.
**Dataset:** [Forest Fires dataset (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/162/forest+fires), with 517 records from the Montesinho natural park in Portugal.
*(The dataset is not included in this repo. Download it from the link above and save it as `forestfires.csv`.)*

| Feature | Meaning |
|---|---|
| `X`, `Y` | Location of the fire inside the park |
| `FFMC`, `DMC`, `DC`, `ISI` | Fire-weather indices (how dry and flammable the fuel is) |
| `temp`, `RH`, `wind`, `rain` | Temperature, relative humidity, wind speed, rainfall |
| `area` | **Target:** burned area (ha) |

## Approach

1. **Explored the data:** checked shape, data types and missing values (none), plotted a correlation heatmap and the distribution of `area`.
2. **Split the data:** 80% train / 20% test, done *before* preprocessing to avoid data leakage.
3. **Preprocessed:** standardised the numeric features with `StandardScaler`.
4. **Built a Pipeline:** `StandardScaler` → `SVR` (Support Vector Regression), so the scaler is learned from training data only.
5. **Evaluated** with MAE, MSE and R².

**Why SVR?** I expected the relationship between weather and fire size to be non-linear, and SVR can capture non-linear patterns. I compared it against Linear Regression, KNN and Decision Tree before choosing.

## Results

| Metric | Score |
|---|---|
| MAE | 22.70 |
| MSE | 12,566.22 |
| R² | **−0.04** |

**The model is not good.** An R² below 0 means it does slightly worse than predicting the average burned area every time.

**Why it fails:**
- `area` is extremely right-skewed. Most fires burn almost nothing, and a few burn hundreds of hectares.
- The heatmap shows every feature has a very weak correlation with `area`.
- The few huge fires are outliers the model can't learn from.

## Key Insights

- 🔥 Most forest fires are small. A tiny number of extreme fires dominate the data.
- 🌡️ Temperature and humidity move in opposite directions (correlation −0.53).
- 🌿 DMC and DC (two dryness indices) are strongly related (0.68).
- ⚠️ No single weather feature strongly predicts how big a fire becomes.

## How I Would Improve It

- Apply a log transform to the target: `np.log1p(area)`
- Tune SVR hyperparameters (`C`, `gamma`, `epsilon`)
- Encode and add `month` / `day` as features (I dropped them in this version)
- Try tree-based models: Random Forest, Gradient Boosting, XGBoost
- Handle outliers more carefully

## Tech Stack

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn

## Repository Structure

```
├── notebook.ipynb   # Full analysis, explained step by step
└── README.md        # This file
```

## Write-up

**What problem I solved:**
For my first ML project, I tackled a regression problem: predicting how much land a forest fire will burn. I used the Forest Fires dataset (517 records from a Portuguese national park) with weather and fire-index features like temperature, humidity, wind, rain, FFMC, DMC, DC and ISI. After an 80/20 train-test split, I built a Pipeline (StandardScaler + Support Vector Regressor), so no test data leaked into preprocessing.

**One interesting insight:**
The target is extremely skewed. Most fires burn almost nothing, while a handful burn hundreds of hectares. The correlation heatmap showed that no single feature has a strong linear relationship with burned area, not even temperature. The clearest patterns were among the inputs themselves: temperature and humidity move in opposite directions (−0.53), while the dryness indices DMC and DC rise together (0.68).

**One surprising thing I learned:**
My model scored an R² of −0.04, which means it did worse than simply predicting the average every time. I assumed a more advanced algorithm would automatically do better, but a model can only be as good as the signal in the data. A bad result is still useful, because it shows exactly what to fix. Next, I plan to log-transform the target, tune the SVR parameters, add month and day features, and compare Random Forest and Gradient Boosting.

The biggest lesson: understanding your data matters more than picking a fancy model.

`#MachineLearning` `#DataScience` `#Python` `#scikitlearn` `#FirstProject`












