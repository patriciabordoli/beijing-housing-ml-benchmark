# Beijing housing prices: a 10-model benchmark with an interpretability audit

Predicting the total price of homes in Beijing (2017) with ten regression models under one cross-validation protocol, then explaining the models with DALEX.

**Key result:** XGBoost and GBM reach a cross-validated R² of 0.987 (RMSE ≈ 20). See the leakage note below before reading too much into it.

![Model leaderboard](figures/leaderboard.png) <!-- TODO: export figure -->

## Data

Beijing housing transactions, 2017: location (longitude, latitude), days on market, followers, floor area, rooms, building type and structure, renovation condition, elevator, subway access, ladder ratio, price per m² and total price.

Public source: [Housing price in Beijing](https://www.kaggle.com/datasets/ruiqurm/lianjia) on Kaggle; a 7,455-row 2017 subset is used. Not stored here, see [`data/README.md`](data/README.md).

## What I did

**Preprocessing**
- Missing-value detection and imputation (compared graphically before and after).
- Distributions, scatter plots with GAM smoothing against the target, correlation matrix.
- ANOVA and Q-Q plots by building type; outlier detection and treatment.

**Modelling**: `caret`, 10-fold cross-validation (bootstrap for Lasso), RMSE as the selection metric, 5,966 training rows.

| Model | CV R² | CV RMSE | CV MAE |
| --- | --- | --- | --- |
| XGBoost | 0.987 | 20.1 | 9.0 |
| GBM | 0.987 | 19.8 | 9.7 |
| XGBoost, staged tuning | 0.986 | 20.4 | 10.5 |
| CART | 0.977 | 26.0 | 13.2 |
| SVM (radial) | 0.942 | 42.6 | 21.8 |
| Multilayer perceptron | 0.921 | 48.7 | 29.6 |
| Lasso | 0.885 | 59.2 | 38.3 |
| KNN | 0.850 | 67.8 | 45.1 |
| Linear regression (glmnet) | 0.802 | 78.7 | 54.4 |
| Random Forest | TODO | TODO | TODO |
| Bagging | TODO | TODO | TODO |

Errors are in units of 10,000 CNY, so an RMSE of 20 is about 200,000 CNY. TODO: add test-set metrics from the rendered report.

**Staged XGBoost tuning**: instead of one large grid, hyperparameters were tuned in stages (number of rounds and learning rate, then tree depth and child weight, then column sampling, then gamma and subsampling).

**Interpretability with DALEX**: residual distributions, permutation variable importance and partial dependence profiles for price per m² and floor area, comparing the MLP with the linear model.

## Leakage note

Total price is approximately price per m² × floor area, and both are predictors. That makes the problem close to deterministic and inflates R². The value of this project is the shared evaluation protocol, the tuning strategy and the interpretability work. Next run: drop price per m² and measure how much predictive power is left.

## Stack

R · caret · xgboost · gbm · randomForest · nnet · glmnet · DALEX · missForest / missRanger · ggplot2 · flextable

## Reproduce

```r
renv::restore()
rmarkdown::render("analysis/beijing-housing-benchmark.Rmd")
```

Training all models takes a while; the code reads saved models from `models/` when present (not committed, see `.gitignore`).

## Repository layout

```
analysis/   R Markdown source
reports/    rendered report
figures/    leaderboard, importance and PDP plots
data/       data description and source link
```

---
Project completed in 2023 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
