# Beijing housing prices: a 10-model benchmark with an interpretability audit

Predicting the total price of homes in Beijing (2017) with ten regression models under one cross-validation protocol, then explaining the models with DALEX.

**Key result:** GBM and Random Forest reach a cross-validated R² of 0.987 and 0.986, and 0.986 on the held-out test set (RMSE ≈ 20.5). See the leakage note below before reading too much into it.

![Model leaderboard](figures/leaderboard.png)

## Data

Beijing housing transactions, 2017: location (longitude, latitude), days on market, followers, floor area, rooms, building type and structure, renovation condition, elevator, subway access, ladder ratio, price per m² and total price.

Public source: [Housing price in Beijing](https://www.kaggle.com/datasets/ruiqurm/lianjia) on Kaggle; a 7,455-row 2017 subset is used. Not stored here, see [`data/README.md`](data/README.md).

## What I did

**Preprocessing**
- Missing-value detection and imputation (compared graphically before and after).
- Distributions, scatter plots with GAM smoothing against the target, correlation matrix.
- Q-Q plots and normality tests by group, then ANOVA on the categorical variables.
- Outliers capped at the 10th and 90th percentiles with SmartEDA (the target included).
- Maps of price, area and building features over Beijing.

**Modelling**: `caret`, 10-fold cross-validation (bootstrap for Lasso), RMSE as the selection metric, 5,966 training rows.

| Model | CV R² | CV RMSE | Test R² | Test RMSE | Test MAE |
| --- | --- | --- | --- | --- | --- |
| GBM | 0.987 | 19.7 | 0.986 | 20.5 | 9.4 |
| Random Forest (ranger) | 0.986 | 20.5 | 0.986 | 20.8 | 7.7 |
| XGBoost, staged tuning | 0.984 | 21.7 | 0.982 | 23.4 | 11.1 |
| XGBoost | 0.984 | 21.9 | 0.984 | 22.1 | 9.1 |
| CART | 0.977 | 26.0 | 0.978 | 26.0 | 12.7 |
| SVM (radial) | 0.942 | 42.6 | 0.944 | 41.4 | 20.5 |
| Multilayer perceptron | 0.919 | 49.2 | 0.931 | 45.4 | 26.7 |
| Bagging (treebag) | 0.899 | 56.3 | 0.894 | 56.9 | 40.6 |
| Lasso | 0.885 | 59.2 | 0.886 | 58.6 | 37.3 |
| KNN | 0.850 | 67.8 | 0.862 | 64.6 | 42.2 |
| Linear regression (glmnet) | 0.802 | 78.7 | 0.792 | 79.2 | 53.7 |

Errors are in units of 10,000 CNY, so an RMSE of 20 is about 200,000 CNY. Test set: 1,489 rows never used for training or tuning. Full results, tuning grids and plots for every model are in the [rendered report](analysis/beijing-housing-benchmark.md).

**Staged XGBoost tuning**: instead of one large grid, hyperparameters were tuned in stages (number of rounds and learning rate, then tree depth and child weight, then column sampling, then gamma and subsampling).

**Interpretability with DALEX** on the four best models (GBM, Random Forest, XGBoost and staged XGBoost): residual distributions, permutation variable importance, accumulated local effects for price per m² and floor area (strongly correlated), and partial dependence for location, ladder ratio, building structure and bathrooms.

![Accumulated local effects of price per m²](figures/ale-price-m2.png)

**Model choice**: the four are close; GBM or Random Forest is the practical pick, being faster and lighter than the XGBoost variants for a similar error.

## Leakage note

Total price is approximately price per m² × floor area, and both are predictors. That makes the problem close to deterministic and inflates R². The value of this project is the shared evaluation protocol, the tuning strategy and the interpretability work. Next run: drop price per m² and measure how much predictive power is left.

## Stack

R · caret · xgboost · gbm · ranger · nnet · glmnet · DALEX · missRanger · SmartEDA · ggmap · ggplot2 · flextable

## Reproduce

```r
# place data/mercado_beijing_2017.csv and data/beijing_map.RData first
rmarkdown::render("analysis/beijing-housing-benchmark.Rmd", output_format = "github_document")
```

The first run imputes missing values and trains every model, which takes a while; results are cached in `data/` and `models/` (not committed) and loaded on later runs.

## Repository layout

```
analysis/   R Markdown source and rendered report (.md)
figures/    leaderboard, variable importance, ALE, residuals and price map
data/       data description and source link
```

---
Project completed in 2023 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
