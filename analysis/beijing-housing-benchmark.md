Beijing Housing Prices: a 10-Model Benchmark with Interpretability
================
Patricia Bordonaba
2023-06-16

- [0. Libraries](#0-libraries)
- [1. Reading the data](#1-reading-the-data)
- [2. Preprocessing](#2-preprocessing)
  - [2.1 Missing values](#21-missing-values)
  - [2.2 Exploring the variables](#22-exploring-the-variables)
  - [2.3 Correlations](#23-correlations)
  - [2.4 Outliers](#24-outliers)
  - [2.5 Where the homes are](#25-where-the-homes-are)
- [3. Modelling](#3-modelling)
  - [3.1 Modelling data](#31-modelling-data)
  - [3.2 Resampling and metric](#32-resampling-and-metric)
  - [3.3 Train and test split](#33-train-and-test-split)
  - [3.4 Models](#34-models)
  - [3.5 Helper functions](#35-helper-functions)
  - [3.6 Results by model](#36-results-by-model)
- [4. Comparing the models](#4-comparing-the-models)
- [5. Interpretability](#5-interpretability)
  - [5.1 Residuals](#51-residuals)
  - [5.2 Permutation variable
    importance](#52-permutation-variable-importance)
  - [5.3 Accumulated local effects of the most correlated
    variables](#53-accumulated-local-effects-of-the-most-correlated-variables)
  - [5.4 Partial dependence of the less correlated
    variables](#54-partial-dependence-of-the-less-correlated-variables)
  - [5.5 Model choice](#55-model-choice)
- [6. Figures for the README](#6-figures-for-the-readme)
- [7. Session info](#7-session-info)

The goal is to predict the total price of homes in Beijing (2017) and
compare ten regression models under the same cross-validation protocol,
then explain the best candidates with DALEX.

**Data:** 7,455 transactions from the public Kaggle dataset [Housing
price in Beijing](https://www.kaggle.com/datasets/ruiqurm/lianjia). Save
it as `data/mercado_beijing_2017.csv` (see `data/README.md`).
`totalPrice` is in units of 10,000 CNY and `price` is CNY per m².

**How to run:** imputation results and trained models are cached in
`data/` and `models/`. The first run computes and saves them (training
every model takes a while); later runs load them from disk. Delete a
cached file to recompute it.

# 0. Libraries

``` r
rm(list = ls())
suppressPackageStartupMessages({
    library(here)
    library(tictoc)
    library(kableExtra)
    library(missRanger)
    library(doParallel)
    library(MASS)
    library(dplyr)
    library(dlookr)
    library(SmartEDA)
    library(ggplot2)
    library(corrgram)
    library(randomForest)
    library(ranger)
    library(caret)
    library(fastDummies)
    library(patchwork)
    library(gbm)
    library(xgboost)
    library(car)
    library(data.table)
    library(tibble)
    library(DALEX)
    library(visdat)
    library(naniar)
    library(forcats)
    library(scales)
    library(mapproj)
    library(gridGraphics)
    library(ggmap)
    library(corrplot)
    library(nortest)
})

dir.create(here("models"), showWarnings = FALSE)
```

# 1. Reading the data

``` r
mb <- read.csv(here("data", "mercado_beijing_2017.csv"))
str(mb)
```

    ## 'data.frame':    7455 obs. of  19 variables:
    ##  $ Lng                : num  116 116 117 116 117 ...
    ##  $ Lat                : num  40.2 40.2 39.9 40.1 39.9 ...
    ##  $ DOM                : int  546 457 430 487 392 398 369 370 347 272 ...
    ##  $ followers          : int  6 4 3 52 222 207 73 26 114 81 ...
    ##  $ square             : num  77 147 143 282 112 ...
    ##  $ livingRoom         : int  2 3 1 5 3 2 3 4 3 1 ...
    ##  $ drawingRoom        : int  1 2 0 2 2 1 1 2 1 1 ...
    ##  $ kitchen            : int  1 1 0 1 1 1 1 1 1 1 ...
    ##  $ bathRoom           : int  1 2 0 3 1 1 1 2 1 1 ...
    ##  $ floor              : int  6 7 32 6 6 6 18 8 9 18 ...
    ##  $ buildingType       : int  4 4 1 4 4 NA 1 4 3 1 ...
    ##  $ renovationCondition: int  1 4 3 3 2 2 3 3 4 4 ...
    ##  $ buildingStructure  : int  2 2 6 2 2 1 6 6 6 6 ...
    ##  $ ladderRatio        : num  0.333 0.5 0.5 0.5 0.5 0.25 0.333 0.333 0.333 0.5 ...
    ##  $ elevator           : int  0 0 1 0 0 0 1 1 1 1 ...
    ##  $ fiveYearsProperty  : int  1 1 1 1 1 0 0 0 1 0 ...
    ##  $ subway             : int  0 0 1 0 1 1 0 1 1 0 ...
    ##  $ price              : int  22078 24507 32794 20579 29483 24649 63628 76198 61186 43279 ...
    ##  $ totalPrice         : num  170 360 470 580 330 200 649 1300 826 264 ...

Rename the variables and label the factor levels:

``` r
mb <- mb %>% rename(
  Longitude          = Lng,
  Latitude           = Lat,
  Followers          = followers,
  Area_m2            = square,
  Bedrooms           = livingRoom,
  Living_rooms       = drawingRoom,
  Kitchens           = kitchen,
  Bathrooms          = bathRoom,
  Floors             = floor,
  Building_type      = buildingType,
  Renovation         = renovationCondition,
  Building_structure = buildingStructure,
  Ladder_ratio       = ladderRatio,
  Elevator           = elevator,
  Owned_under_5y     = fiveYearsProperty,
  Subway             = subway,
  Price_m2           = price,
  Total_price        = totalPrice
)

# Codes follow the dataset documentation (0 = no, 1 = yes for binary variables)
mb$Building_type      <- factor(mb$Building_type, labels = c("Tower", "Bungalow", "Plate and tower", "Plate"))
mb$Owned_under_5y     <- factor(mb$Owned_under_5y, levels = c(0, 1), labels = c("No", "Yes"))
mb$Elevator           <- factor(mb$Elevator, levels = c(0, 1), labels = c("No", "Yes"))
mb$Subway             <- factor(mb$Subway, levels = c(0, 1), labels = c("No", "Yes"))
mb$Building_structure <- factor(mb$Building_structure, labels = c("Unknown", "Mixed", "Brick and wood", "Brick and concrete", "Steel", "Steel and concrete"))
mb$Renovation         <- factor(mb$Renovation, labels = c("Other", "Rough", "Simplicity", "Hardcover"))
```

Summary:

``` r
summary(mb)
```

    ##    Longitude        Latitude          DOM            Followers         Area_m2          Bedrooms      Living_rooms      Kitchens        Bathrooms       Floors     
    ##  Min.   :116.1   Min.   :39.63   Min.   :   1.00   Min.   :  0.00   Min.   :  6.90   Min.   :0.000   Min.   :0.000   Min.   :0.0000   Min.   :0.0   Min.   : 1.00  
    ##  1st Qu.:116.3   1st Qu.:39.89   1st Qu.:   1.00   1st Qu.:  1.00   1st Qu.: 56.77   1st Qu.:1.000   1st Qu.:1.000   1st Qu.:1.0000   1st Qu.:1.0   1st Qu.: 6.00  
    ##  Median :116.4   Median :39.93   Median :   1.00   Median :  5.00   Median : 76.90   Median :2.000   Median :1.000   Median :1.0000   Median :1.0   Median :16.00  
    ##  Mean   :116.4   Mean   :39.94   Mean   :  14.32   Mean   : 14.48   Mean   : 85.39   Mean   :1.919   Mean   :1.111   Mean   :0.9862   Mean   :1.2   Mean   :15.88  
    ##  3rd Qu.:116.5   3rd Qu.:39.99   3rd Qu.:   5.00   3rd Qu.: 17.00   3rd Qu.:100.17   3rd Qu.:2.000   3rd Qu.:1.000   3rd Qu.:1.0000   3rd Qu.:1.0   3rd Qu.:22.00  
    ##  Max.   :116.7   Max.   :40.25   Max.   :1352.00   Max.   :580.00   Max.   :922.70   Max.   :7.000   Max.   :3.000   Max.   :4.0000   Max.   :6.0   Max.   :42.00  
    ##          Building_type       Renovation            Building_structure  Ladder_ratio     Elevator   Owned_under_5y Subway        Price_m2       Total_price    
    ##  Tower          :2448   Other     :2186   Unknown           : 113     Min.   : 0.0200   No :2296   No :3321       No :3013   Min.   :     2   Min.   :   0.1  
    ##  Bungalow       :  27   Rough     : 187   Mixed             :1783     1st Qu.: 0.2500   Yes:5159   Yes:4134       Yes:4442   1st Qu.: 28992   1st Qu.: 205.0  
    ##  Plate and tower:1834   Simplicity:1651   Brick and wood    :  73     Median : 0.3330                                        Median : 39362   Median : 305.0  
    ##  Plate          :2830   Hardcover :3431   Brick and concrete: 222     Mean   : 0.3604                                        Mean   : 44911   Mean   : 368.8  
    ##  NAs            : 316                     Steel             :   5     3rd Qu.: 0.5000                                        3rd Qu.: 55222   3rd Qu.: 445.0  
    ##                                           Steel and concrete:5259     Max.   :10.0000                                        Max.   :156250   Max.   :4650.0

``` r
head(mb)
```

<div class="kable-table">

| Longitude | Latitude | DOM | Followers | Area_m2 | Bedrooms | Living_rooms | Kitchens | Bathrooms | Floors | Building_type | Renovation | Building_structure | Ladder_ratio | Elevator | Owned_under_5y | Subway | Price_m2 | Total_price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|---:|:---|:---|:---|---:|---:|
| 116.2324 | 40.23553 | 546 | 6 | 77.00 | 2 | 1 | 1 | 1 | 6 | Plate | Other | Mixed | 0.333 | No | Yes | No | 22078 | 170 |
| 116.2495 | 40.22179 | 457 | 4 | 146.90 | 3 | 2 | 1 | 2 | 7 | Plate | Hardcover | Mixed | 0.500 | No | Yes | No | 24507 | 360 |
| 116.5239 | 39.92328 | 430 | 3 | 143.32 | 1 | 0 | 0 | 0 | 32 | Tower | Simplicity | Steel and concrete | 0.500 | Yes | Yes | Yes | 32794 | 470 |
| 116.4300 | 40.06624 | 487 | 52 | 281.85 | 5 | 2 | 1 | 3 | 6 | Plate | Simplicity | Mixed | 0.500 | No | Yes | No | 20579 | 580 |
| 116.5209 | 39.91885 | 392 | 222 | 111.93 | 3 | 2 | 1 | 1 | 6 | Plate | Rough | Mixed | 0.500 | No | Yes | Yes | 29483 | 330 |
| 116.2258 | 39.80226 | 398 | 207 | 81.14 | 2 | 1 | 1 | 1 | 6 | NA | Rough | Unknown | 0.250 | No | No | Yes | 24649 | 200 |

</div>

# 2. Preprocessing

## 2.1 Missing values

### 2.1.1 Detection

Check for missing values:

``` r
any_na(mb)
```

    ## [1] TRUE

``` r
miss_var_summary(mb)
```

<div class="kable-table">

| variable           | n_miss | pct_miss |
|:-------------------|-------:|---------:|
| Building_type      |    316 |     4.24 |
| Longitude          |      0 |        0 |
| Latitude           |      0 |        0 |
| DOM                |      0 |        0 |
| Followers          |      0 |        0 |
| Area_m2            |      0 |        0 |
| Bedrooms           |      0 |        0 |
| Living_rooms       |      0 |        0 |
| Kitchens           |      0 |        0 |
| Bathrooms          |      0 |        0 |
| Floors             |      0 |        0 |
| Renovation         |      0 |        0 |
| Building_structure |      0 |        0 |
| Ladder_ratio       |      0 |        0 |
| Elevator           |      0 |        0 |
| Owned_under_5y     |      0 |        0 |
| Subway             |      0 |        0 |
| Price_m2           |      0 |        0 |
| Total_price        |      0 |        0 |

</div>

Check for missing values coded differently from `NA`:

``` r
miss_scan_count(data = mb, list("N/A", "missing", "na", " "))
```

<div class="kable-table">

| Variable           |    n |
|:-------------------|-----:|
| Longitude          |    0 |
| Latitude           |    0 |
| DOM                |    0 |
| Followers          |    0 |
| Area_m2            |    0 |
| Bedrooms           |    0 |
| Living_rooms       |    0 |
| Kitchens           |    0 |
| Bathrooms          |    0 |
| Floors             |    0 |
| Building_type      | 1834 |
| Renovation         |    0 |
| Building_structure | 5554 |
| Ladder_ratio       |    0 |
| Elevator           |    0 |
| Owned_under_5y     |    0 |
| Subway             |    0 |
| Price_m2           |    0 |
| Total_price        |    0 |

</div>

There are 316 missing values, all in `Building_type`.

### 2.1.2 Imputation

Impute with `missRanger` (random-forest imputation with predictive mean
matching). The result is cached in `data/mb_imp.rds`.

``` r
imp_path <- here("data", "mb_imp.rds")

if (!file.exists(imp_path)) {
  tic()
  set.seed(100)
  mb_imp <- missRanger(mb, pmm.k = 3, num.trees = 100, verbose = 0)
  saveRDS(mb_imp, imp_path)
  toc()
} else {
  mb_imp <- readRDS(imp_path)
}
```

Check that `Building_type` has been imputed:

``` r
summary(mb_imp)
```

    ##    Longitude        Latitude          DOM            Followers         Area_m2          Bedrooms      Living_rooms      Kitchens        Bathrooms       Floors     
    ##  Min.   :116.1   Min.   :39.63   Min.   :   1.00   Min.   :  0.00   Min.   :  6.90   Min.   :0.000   Min.   :0.000   Min.   :0.0000   Min.   :0.0   Min.   : 1.00  
    ##  1st Qu.:116.3   1st Qu.:39.89   1st Qu.:   1.00   1st Qu.:  1.00   1st Qu.: 56.77   1st Qu.:1.000   1st Qu.:1.000   1st Qu.:1.0000   1st Qu.:1.0   1st Qu.: 6.00  
    ##  Median :116.4   Median :39.93   Median :   1.00   Median :  5.00   Median : 76.90   Median :2.000   Median :1.000   Median :1.0000   Median :1.0   Median :16.00  
    ##  Mean   :116.4   Mean   :39.94   Mean   :  14.32   Mean   : 14.48   Mean   : 85.39   Mean   :1.919   Mean   :1.111   Mean   :0.9862   Mean   :1.2   Mean   :15.88  
    ##  3rd Qu.:116.5   3rd Qu.:39.99   3rd Qu.:   5.00   3rd Qu.: 17.00   3rd Qu.:100.17   3rd Qu.:2.000   3rd Qu.:1.000   3rd Qu.:1.0000   3rd Qu.:1.0   3rd Qu.:22.00  
    ##  Max.   :116.7   Max.   :40.25   Max.   :1352.00   Max.   :580.00   Max.   :922.70   Max.   :7.000   Max.   :3.000   Max.   :4.0000   Max.   :6.0   Max.   :42.00  
    ##          Building_type       Renovation            Building_structure  Ladder_ratio     Elevator   Owned_under_5y Subway        Price_m2       Total_price    
    ##  Tower          :2457   Other     :2186   Unknown           : 113     Min.   : 0.0200   No :2296   No :3321       No :3013   Min.   :     2   Min.   :   0.1  
    ##  Bungalow       :  50   Rough     : 187   Mixed             :1783     1st Qu.: 0.2500   Yes:5159   Yes:4134       Yes:4442   1st Qu.: 28992   1st Qu.: 205.0  
    ##  Plate and tower:1836   Simplicity:1651   Brick and wood    :  73     Median : 0.3330                                        Median : 39362   Median : 305.0  
    ##  Plate          :3112   Hardcover :3431   Brick and concrete: 222     Mean   : 0.3604                                        Mean   : 44911   Mean   : 368.8  
    ##                                           Steel             :   5     3rd Qu.: 0.5000                                        3rd Qu.: 55222   3rd Qu.: 445.0  
    ##                                           Steel and concrete:5259     Max.   :10.0000                                        Max.   :156250   Max.   :4650.0

``` r
head(mb_imp)
```

<div class="kable-table">

| Longitude | Latitude | DOM | Followers | Area_m2 | Bedrooms | Living_rooms | Kitchens | Bathrooms | Floors | Building_type | Renovation | Building_structure | Ladder_ratio | Elevator | Owned_under_5y | Subway | Price_m2 | Total_price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|---:|:---|:---|:---|---:|---:|
| 116.2324 | 40.23553 | 546 | 6 | 77.00 | 2 | 1 | 1 | 1 | 6 | Plate | Other | Mixed | 0.333 | No | Yes | No | 22078 | 170 |
| 116.2495 | 40.22179 | 457 | 4 | 146.90 | 3 | 2 | 1 | 2 | 7 | Plate | Hardcover | Mixed | 0.500 | No | Yes | No | 24507 | 360 |
| 116.5239 | 39.92328 | 430 | 3 | 143.32 | 1 | 0 | 0 | 0 | 32 | Tower | Simplicity | Steel and concrete | 0.500 | Yes | Yes | Yes | 32794 | 470 |
| 116.4300 | 40.06624 | 487 | 52 | 281.85 | 5 | 2 | 1 | 3 | 6 | Plate | Simplicity | Mixed | 0.500 | No | Yes | No | 20579 | 580 |
| 116.5209 | 39.91885 | 392 | 222 | 111.93 | 3 | 2 | 1 | 1 | 6 | Plate | Rough | Mixed | 0.500 | No | Yes | Yes | 29483 | 330 |
| 116.2258 | 39.80226 | 398 | 207 | 81.14 | 2 | 1 | 1 | 1 | 6 | Plate | Rough | Unknown | 0.250 | No | No | Yes | 24649 | 200 |

</div>

### 2.1.3 Before and after imputation

``` r
bt_raw <- ggplot(mb, aes(x = Total_price, fill = Building_type)) + geom_density(alpha = .3) + theme_minimal() + ggtitle("Building type, before imputation")
bt_imp <- ggplot(mb_imp, aes(x = Total_price, fill = Building_type)) + geom_density(alpha = .3) + theme_minimal() + ggtitle("Building type, after imputation")

bt_raw / bt_imp
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-8-1.png)<!-- -->

## 2.2 Exploring the variables

### 2.2.1 Distribution of the target (total price)

``` r
mb_imp %>%
  ggplot(aes(x = Total_price)) +
  geom_density() + theme_minimal() +
  labs(x = "Total price (10,000 CNY)")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-9-1.png)<!-- -->

### 2.2.2 Histograms of the continuous variables

``` r
hist_plot <- function(var, title) {
  ggplot(mb_imp, aes(.data[[var]])) + geom_histogram() +
    ggtitle(title) +
    labs(x = "", y = "Count") +
    theme_minimal() +
    theme(legend.position = "none")
}

h1 <- hist_plot("Longitude", "Longitude")
h2 <- hist_plot("Latitude", "Latitude")
h3 <- hist_plot("Area_m2", "Floor area (m²)")
h4 <- hist_plot("Followers", "Followers")
h5 <- hist_plot("Price_m2", "Price per m² (CNY)")
h6 <- hist_plot("Ladder_ratio", "Ladder ratio")

(h1 + h2) / (h3 + h4) / (h5 + h6)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-10-1.png)<!-- -->

Longitude and latitude are concentrated around the centre of Beijing.

### 2.2.3 Total price against the categorical variables

#### Elevator

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Elevator)) + geom_density(alpha = .3) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-11-1.png)<!-- -->

#### Subway

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Subway)) + geom_density(alpha = .3) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-12-1.png)<!-- -->

#### Building type

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Building_type)) + geom_density(alpha = .3) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-13-1.png)<!-- -->

#### Renovation condition

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Renovation)) + geom_density(alpha = .3) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-14-1.png)<!-- -->

#### Building structure

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Building_structure)) + geom_density(alpha = .4) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-15-1.png)<!-- -->

#### Owned for under five years

``` r
ggplot(mb_imp, aes(x = Total_price, fill = Owned_under_5y)) + geom_density(alpha = .3) + scale_x_continuous(limits = c(0, 1500), expand = c(0, 0)) + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-16-1.png)<!-- -->

### 2.2.4 Total price against the continuous variables

#### Floor area

``` r
ggplot(mb_imp, aes(x = Total_price, y = Area_m2)) +
  geom_point(alpha = 0.5, color = "black") +
  geom_smooth(method = "gam", se = TRUE, color = "blue", linetype = 1, linewidth = 0.5) +
  labs(x = "Total price (10,000 CNY)", y = "Floor area (m²)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-17-1.png)<!-- -->

#### Days on market (DOM)

``` r
ggplot(mb_imp, aes(x = Total_price, y = DOM)) +
  geom_point(alpha = 0.5, color = "black") +
  geom_smooth(method = "gam", se = TRUE, color = "blue", linetype = 1, linewidth = 0.5) +
  labs(x = "Total price (10,000 CNY)", y = "Days on market") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-18-1.png)<!-- -->

#### Price per m²

``` r
ggplot(mb_imp, aes(x = Total_price, y = Price_m2)) +
  geom_point(alpha = 0.5, color = "black") +
  geom_smooth(method = "gam", se = TRUE, color = "blue", linetype = "solid", linewidth = 0.5) +
  labs(x = "Total price (10,000 CNY)", y = "Price per m² (CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-19-1.png)<!-- -->

#### Followers

``` r
ggplot(mb_imp, aes(x = Total_price, y = Followers)) +
  geom_point(alpha = 0.5, color = "black") +
  geom_smooth(method = "gam", se = TRUE, color = "blue", linetype = "solid", linewidth = 0.5) +
  labs(x = "Total price (10,000 CNY)", y = "Followers") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-20-1.png)<!-- -->

#### Bedrooms

``` r
ggplot(mb_imp, aes(x = Bedrooms, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  labs(x = "Bedrooms", y = "Total price (10,000 CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-21-1.png)<!-- -->

#### Living rooms

``` r
ggplot(mb_imp, aes(x = Living_rooms, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  labs(x = "Living rooms", y = "Total price (10,000 CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-22-1.png)<!-- -->

#### Kitchens

``` r
ggplot(mb_imp, aes(x = Kitchens, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  labs(x = "Kitchens", y = "Total price (10,000 CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-23-1.png)<!-- -->

#### Bathrooms

``` r
ggplot(mb_imp, aes(x = Bathrooms, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  labs(x = "Bathrooms", y = "Total price (10,000 CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-24-1.png)<!-- -->

#### Floors in the building

``` r
ggplot(mb_imp, aes(x = Floors, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  labs(x = "Floors in the building", y = "Total price (10,000 CNY)") +
  theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-25-1.png)<!-- -->

#### Ladder ratio

``` r
ggplot(mb_imp, aes(x = Ladder_ratio, y = Total_price)) +
  geom_point(alpha = 0.5, color = "black") +
  geom_smooth(method = "gam", se = TRUE, color = "blue", linetype = "solid", linewidth = 0.5) +
  labs(x = "Ladder ratio", y = "Total price (10,000 CNY)") +
  theme_minimal() +
  scale_x_continuous(limits = c(0, 1.5), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 3000), expand = c(0, 0))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-26-1.png)<!-- -->

## 2.3 Correlations

### 2.3.1 Target against the numeric variables

Select the numeric variables and compute their correlations:

``` r
mb_df <- as.data.frame(mb_imp)
numeric_vars <- sapply(mb_df, is.numeric)
correlation_matrix <- cor(mb_df[, numeric_vars])
round(correlation_matrix, 2)
```

    ##              Longitude Latitude   DOM Followers Area_m2 Bedrooms Living_rooms Kitchens Bathrooms Floors Ladder_ratio Price_m2 Total_price
    ## Longitude         1.00    -0.09 -0.03     -0.05    0.07    -0.01         0.06     0.01      0.07   0.04        -0.02    -0.15       -0.04
    ## Latitude         -0.09     1.00  0.03      0.05    0.11     0.10         0.09     0.02      0.09  -0.20         0.07    -0.01        0.06
    ## DOM              -0.03     0.03  1.00      0.41    0.09     0.08         0.03     0.00      0.07  -0.02         0.02     0.17        0.19
    ## Followers        -0.05     0.05  0.41      1.00   -0.04     0.03        -0.03     0.03     -0.03  -0.05         0.00     0.15        0.09
    ## Area_m2           0.07     0.11  0.09     -0.04    1.00     0.73         0.59     0.19      0.73   0.08         0.37    -0.14        0.66
    ## Bedrooms         -0.01     0.10  0.08      0.03    0.73     1.00         0.56     0.17      0.60  -0.13         0.35    -0.09        0.49
    ## Living_rooms      0.06     0.09  0.03     -0.03    0.59     0.56         1.00     0.22      0.50  -0.05         0.32    -0.13        0.36
    ## Kitchens          0.01     0.02  0.00      0.03    0.19     0.17         0.22     1.00      0.26   0.08         0.08    -0.17        0.11
    ## Bathrooms         0.07     0.09  0.07     -0.03    0.73     0.60         0.50     0.26      1.00   0.04         0.27    -0.08        0.53
    ## Floors            0.04    -0.20 -0.02     -0.05    0.08    -0.13        -0.05     0.08      0.04   1.00        -0.14    -0.07        0.09
    ## Ladder_ratio     -0.02     0.07  0.02      0.00    0.37     0.35         0.32     0.08      0.27  -0.14         1.00    -0.07        0.25
    ## Price_m2         -0.15    -0.01  0.17      0.15   -0.14    -0.09        -0.13    -0.17     -0.08  -0.07        -0.07     1.00        0.52
    ## Total_price      -0.04     0.06  0.19      0.09    0.66     0.49         0.36     0.11      0.53   0.09         0.25     0.52        1.00

``` r
corrplot(correlation_matrix, method = "circle", type = "upper",
         tl.col = "black", tl.srt = 45, tl.cex = 0.8)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-28-1.png)<!-- -->

The numeric variables most correlated with total price are floor area,
price per m², number of bedrooms and number of bathrooms.

### 2.3.2 Target against the categorical variables

Before the ANOVA, each categorical variable is checked for group sizes,
spread and normality.

#### Building type

``` r
mb_imp %>% count(Building_type)
```

<div class="kable-table">

| Building_type   |    n |
|:----------------|-----:|
| Tower           | 2457 |
| Bungalow        |   50 |
| Plate and tower | 1836 |
| Plate           | 3112 |

</div>

``` r
ggplot(data = mb_imp, aes(x = Building_type, y = Total_price, color = Building_type)) + geom_boxplot() + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-30-1.png)<!-- -->

The groups look roughly symmetric. Every group except bungalows has
extreme values, studied in section 2.4. Box sizes are similar except for
bungalows, which suggests unequal variances.

Is total price normally distributed within each group?

``` r
par(mfrow = c(2, 2))
for (lvl in levels(mb_imp$Building_type)) {
  x <- mb_imp$Total_price[mb_imp$Building_type == lvl]
  qqnorm(x, main = lvl)
  qqline(x)
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-31-1.png)<!-- -->

Group sizes are unequal and one group has fewer than 50 observations, so
a Shapiro-Wilk test is used:

``` r
by(mb_imp$Total_price, mb_imp$Building_type, shapiro.test)
```

    ## mb_imp$Building_type: Tower
    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  dd[x, ]
    ## W = 0.8035, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb_imp$Building_type: Bungalow
    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  dd[x, ]
    ## W = 0.72972, p-value = 2.944e-08
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb_imp$Building_type: Plate and tower
    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  dd[x, ]
    ## W = 0.70327, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb_imp$Building_type: Plate
    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  dd[x, ]
    ## W = 0.6826, p-value < 2.2e-16

All p-values are extremely small, so normality is rejected in every
group.

#### Renovation condition

``` r
mb %>% count(Renovation)
```

<div class="kable-table">

| Renovation |    n |
|:-----------|-----:|
| Other      | 2186 |
| Rough      |  187 |
| Simplicity | 1651 |
| Hardcover  | 3431 |

</div>

``` r
ggplot(data = mb, aes(x = Renovation, y = Total_price, color = Renovation)) + geom_boxplot() + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-34-1.png)<!-- -->

The four groups look symmetric, with extreme values to review. Box sizes
are similar, so there is no sign of unequal variances.

``` r
par(mfrow = c(2, 2))
for (lvl in levels(mb$Renovation)) {
  x <- mb$Total_price[mb$Renovation == lvl]
  qqnorm(x, main = lvl)
  qqline(x)
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-35-1.png)<!-- -->

Every group has more than 50 observations, so the Kolmogorov-Smirnov
test with Lilliefors correction is used:

``` r
by(mb$Total_price, mb$Renovation, lillie.test)
```

    ## mb$Renovation: Other
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.15711, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Renovation: Rough
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.24313, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Renovation: Simplicity
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.11001, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Renovation: Hardcover
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.15416, p-value < 2.2e-16

All p-values are extremely small, so normality is rejected in every
group.

#### Elevator

``` r
mb %>% count(Elevator)
```

<div class="kable-table">

| Elevator |    n |
|:---------|-----:|
| No       | 2296 |
| Yes      | 5159 |

</div>

``` r
ggplot(data = mb, aes(x = Elevator, y = Total_price, color = Elevator)) + geom_boxplot() + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-38-1.png)<!-- -->

Homes with an elevator tend to be more expensive. Box sizes differ,
which suggests unequal variances.

``` r
par(mfrow = c(1, 2))
for (lvl in levels(mb$Elevator)) {
  x <- mb$Total_price[mb$Elevator == lvl]
  qqnorm(x, main = paste("Elevator:", lvl))
  qqline(x)
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-39-1.png)<!-- -->

``` r
by(mb$Total_price, mb$Elevator, lillie.test)
```

    ## mb$Elevator: No
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.15813, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Elevator: Yes
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.14, p-value < 2.2e-16

Normality is rejected in both groups.

#### Owned for under five years

``` r
mb %>% count(Owned_under_5y)
```

<div class="kable-table">

| Owned_under_5y |    n |
|:---------------|-----:|
| No             | 3321 |
| Yes            | 4134 |

</div>

``` r
ggplot(data = mb, aes(x = Owned_under_5y, y = Total_price, color = Owned_under_5y)) + geom_boxplot() + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-42-1.png)<!-- -->

Both groups look symmetric, with extreme values to review. Box sizes are
similar, so there is no sign of unequal variances.

``` r
par(mfrow = c(1, 2))
for (lvl in levels(mb$Owned_under_5y)) {
  x <- mb$Total_price[mb$Owned_under_5y == lvl]
  qqnorm(x, main = paste("Owned under 5 years:", lvl))
  qqline(x)
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-43-1.png)<!-- -->

``` r
by(mb$Total_price, mb$Owned_under_5y, lillie.test)
```

    ## mb$Owned_under_5y: No
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.15882, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Owned_under_5y: Yes
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.14261, p-value < 2.2e-16

Normality is rejected in both groups.

#### Subway access

``` r
mb %>% count(Subway)
```

<div class="kable-table">

| Subway |    n |
|:-------|-----:|
| No     | 3013 |
| Yes    | 4442 |

</div>

``` r
ggplot(data = mb, aes(x = Subway, y = Total_price, color = Subway)) + geom_boxplot() + theme_minimal()
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-46-1.png)<!-- -->

As with the other variables there are extreme values to review, and box
sizes differ, which suggests unequal variances.

``` r
par(mfrow = c(1, 2))
for (lvl in levels(mb$Subway)) {
  x <- mb$Total_price[mb$Subway == lvl]
  qqnorm(x, main = paste("Subway:", lvl))
  qqline(x)
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-47-1.png)<!-- -->

``` r
by(mb$Total_price, mb$Subway, lillie.test)
```

    ## mb$Subway: No
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.14958, p-value < 2.2e-16
    ## 
    ## ------------------------------------------------------------------------------------------------------------------------------ 
    ## mb$Subway: Yes
    ## 
    ##  Lilliefors (Kolmogorov-Smirnov) normality test
    ## 
    ## data:  dd[x, ]
    ## D = 0.14523, p-value < 2.2e-16

Normality is rejected in both groups.

#### ANOVA

Main effects and interactions of the categorical variables on total
price:

``` r
aov_categ <- aov(Total_price ~ Building_type * Renovation * Building_structure * Elevator * Owned_under_5y * Subway, data = mb)
summary(aov_categ)
```

    ##                                                                     Df    Sum Sq  Mean Sq F value   Pr(>F)    
    ## Building_type                                                        3   1760138   586713  10.178 1.10e-06 ***
    ## Renovation                                                           3  11287045  3762348  65.268  < 2e-16 ***
    ## Building_structure                                                   5   7503048  1500610  26.032  < 2e-16 ***
    ## Elevator                                                             1   4553895  4553895  78.999  < 2e-16 ***
    ## Owned_under_5y                                                       1   1715284  1715284  29.756 5.07e-08 ***
    ## Subway                                                               1  14210246 14210246 246.515  < 2e-16 ***
    ## Building_type:Renovation                                             9    889591    98843   1.715 0.079954 .  
    ## Building_type:Building_structure                                     6   1874323   312387   5.419 1.34e-05 ***
    ## Renovation:Building_structure                                       11   1294746   117704   2.042 0.021184 *  
    ## Building_type:Elevator                                               2   1820977   910489  15.795 1.43e-07 ***
    ## Renovation:Elevator                                                  3    972906   324302   5.626 0.000756 ***
    ## Building_structure:Elevator                                          2   1177033   588516  10.209 3.74e-05 ***
    ## Building_type:Owned_under_5y                                         3   1532125   510708   8.860 7.39e-06 ***
    ## Renovation:Owned_under_5y                                            3    730105   243368   4.222 0.005445 ** 
    ## Building_structure:Owned_under_5y                                    4    172305    43076   0.747 0.559690    
    ## Elevator:Owned_under_5y                                              1    120575   120575   2.092 0.148147    
    ## Building_type:Subway                                                 3    738805   246268   4.272 0.005076 ** 
    ## Renovation:Subway                                                    3    489946   163315   2.833 0.036819 *  
    ## Building_structure:Subway                                            3    153490    51163   0.888 0.446660    
    ## Elevator:Subway                                                      1     31567    31567   0.548 0.459320    
    ## Owned_under_5y:Subway                                                1    538876   538876   9.348 0.002240 ** 
    ## Building_type:Renovation:Building_structure                          7    283787    40541   0.703 0.669351    
    ## Building_type:Renovation:Elevator                                    6   3475481   579247  10.049 4.40e-11 ***
    ## Building_type:Building_structure:Elevator                            2    396659   198330   3.441 0.032102 *  
    ## Renovation:Building_structure:Elevator                               5   1314836   262967   4.562 0.000372 ***
    ## Building_type:Renovation:Owned_under_5y                              7    456120    65160   1.130 0.340511    
    ## Building_type:Building_structure:Owned_under_5y                      3     37147    12382   0.215 0.886190    
    ## Renovation:Building_structure:Owned_under_5y                         7    476640    68091   1.181 0.309669    
    ## Building_type:Elevator:Owned_under_5y                                2      4784     2392   0.041 0.959355    
    ## Renovation:Elevator:Owned_under_5y                                   3    222817    74272   1.288 0.276466    
    ## Building_structure:Elevator:Owned_under_5y                           1    118550   118550   2.057 0.151596    
    ## Building_type:Renovation:Subway                                      6    544918    90820   1.576 0.149839    
    ## Building_type:Building_structure:Subway                              3    427912   142637   2.474 0.059654 .  
    ## Renovation:Building_structure:Subway                                 6    171169    28528   0.495 0.812652    
    ## Building_type:Elevator:Subway                                        2    961525   480762   8.340 0.000241 ***
    ## Renovation:Elevator:Subway                                           3    176072    58691   1.018 0.383377    
    ## Building_structure:Elevator:Subway                                   1     26888    26888   0.466 0.494648    
    ## Building_type:Owned_under_5y:Subway                                  2    830117   415058   7.200 0.000752 ***
    ## Renovation:Owned_under_5y:Subway                                     3     39711    13237   0.230 0.875809    
    ## Building_structure:Owned_under_5y:Subway                             2     94050    47025   0.816 0.442340    
    ## Elevator:Owned_under_5y:Subway                                       1      2633     2633   0.046 0.830778    
    ## Building_type:Renovation:Building_structure:Elevator                 4    367786    91947   1.595 0.172627    
    ## Building_type:Renovation:Building_structure:Owned_under_5y           4    641102   160276   2.780 0.025309 *  
    ## Building_type:Renovation:Elevator:Owned_under_5y                     4    331133    82783   1.436 0.219194    
    ## Building_type:Building_structure:Elevator:Owned_under_5y             2    201279   100640   1.746 0.174571    
    ## Renovation:Building_structure:Elevator:Owned_under_5y                2    257448   128724   2.233 0.107277    
    ## Building_type:Renovation:Building_structure:Subway                   4    197875    49469   0.858 0.488244    
    ## Building_type:Renovation:Elevator:Subway                             4   1448178   362045   6.281 4.85e-05 ***
    ## Renovation:Building_structure:Elevator:Subway                        1     17099    17099   0.297 0.586017    
    ## Building_type:Renovation:Owned_under_5y:Subway                       6    178481    29747   0.516 0.796651    
    ## Building_type:Building_structure:Owned_under_5y:Subway               2      6772     3386   0.059 0.942956    
    ## Renovation:Building_structure:Owned_under_5y:Subway                  6    452218    75370   1.307 0.249851    
    ## Building_type:Elevator:Owned_under_5y:Subway                         1     30487    30487   0.529 0.467100    
    ## Renovation:Elevator:Owned_under_5y:Subway                            2     69830    34915   0.606 0.545726    
    ## Building_type:Renovation:Building_structure:Owned_under_5y:Subway    2     43712    21856   0.379 0.684458    
    ## Residuals                                                         6953 400803308    57645                     
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 316 observations deleted due to missingness

Normality and equal variances do not hold, so the ANOVA is read as
descriptive rather than as a formal test.

## 2.4 Outliers

``` r
mb_imp %>% diagnose_outlier()
```

<div class="kable-table">

| variables | outliers_cnt | outliers_ratio | outliers_mean | with_mean | without_mean |
|:---|---:|---:|---:|---:|---:|
| Longitude | 51 | 0.6841046 | 1.164631e+02 | 1.164173e+02 | 1.164170e+02 |
| Latitude | 549 | 7.3641851 | 3.995029e+01 | 3.994473e+01 | 3.994429e+01 |
| DOM | 1561 | 20.9389671 | 6.274504e+01 | 1.431925e+01 | 1.493892e+00 |
| Followers | 675 | 9.0543260 | 8.021185e+01 | 1.448048e+01 | 7.936431e+00 |
| Area_m2 | 332 | 4.4533870 | 2.212668e+02 | 8.539014e+01 | 7.905698e+01 |
| Bedrooms | 244 | 3.2729712 | 4.245902e+00 | 1.918578e+00 | 1.839828e+00 |
| Living_rooms | 2778 | 37.2635815 | 1.297336e+00 | 1.110798e+00 | 1.000000e+00 |
| Kitchens | 178 | 2.3876593 | 4.213483e-01 | 9.861838e-01 | 1.000000e+00 |
| Bathrooms | 1525 | 20.4560698 | 1.977705e+00 | 1.200000e+00 | 1.000000e+00 |
| Floors | 0 | 0.0000000 | NaN | 1.588330e+01 | 1.588330e+01 |
| Ladder_ratio | 224 | 3.0046948 | 1.060411e+00 | 3.603976e-01 | 3.387128e-01 |
| Price_m2 | 324 | 4.3460765 | 1.137014e+05 | 4.491128e+04 | 4.178578e+04 |
| Total_price | 403 | 5.4057679 | 1.159861e+03 | 3.687540e+02 | 3.235447e+02 |

</div>

Every numeric variable except `Floors` has outliers.

Outliers are capped at the 10th and 90th percentiles with `SmartEDA`:

``` r
mb_impout <- ExpOutliers(
  mb_imp,
  varlist  = c("Longitude", "Latitude", "DOM", "Followers", "Area_m2", "Bedrooms", "Living_rooms", "Kitchens", "Bathrooms", "Ladder_ratio", "Price_m2", "Total_price"),
  method   = "BoxPlot",
  capping  = c(0.1, 0.9),
  outflag  = TRUE
)

names(mb_impout)
```

    ## [1] "outlier_summary" "outlier_data"    "outlier_index"

``` r
names(mb_impout$outlier_data)
```

    ##  [1] "Longitude"             "Latitude"              "DOM"                   "Followers"             "Area_m2"               "Bedrooms"             
    ##  [7] "Living_rooms"          "Kitchens"              "Bathrooms"             "Floors"                "Building_type"         "Renovation"           
    ## [13] "Building_structure"    "Ladder_ratio"          "Elevator"              "Owned_under_5y"        "Subway"                "Price_m2"             
    ## [19] "Total_price"           "out_cap_Longitude"     "out_cap_Latitude"      "out_cap_DOM"           "out_cap_Followers"     "out_cap_Area_m2"      
    ## [25] "out_cap_Bedrooms"      "out_cap_Living_rooms"  "out_cap_Kitchens"      "out_cap_Bathrooms"     "out_cap_Ladder_ratio"  "out_cap_Price_m2"     
    ## [31] "out_cap_Total_price"   "out_flag_Longitude"    "out_flag_Latitude"     "out_flag_DOM"          "out_flag_Followers"    "out_flag_Area_m2"     
    ## [37] "out_flag_Bedrooms"     "out_flag_Living_rooms" "out_flag_Kitchens"     "out_flag_Bathrooms"    "out_flag_Ladder_ratio" "out_flag_Price_m2"    
    ## [43] "out_flag_Total_price"

``` r
mbOK <- mb_impout$outlier_data
str(mbOK)
```

    ## Classes 'data.table' and 'data.frame':   7455 obs. of  43 variables:
    ##  $ Longitude            : num  116 116 117 116 117 ...
    ##  $ Latitude             : num  40.2 40.2 39.9 40.1 39.9 ...
    ##  $ DOM                  : int  546 457 430 487 392 398 369 370 347 272 ...
    ##  $ Followers            : int  6 4 3 52 222 207 73 26 114 81 ...
    ##  $ Area_m2              : num  77 147 143 282 112 ...
    ##  $ Bedrooms             : int  2 3 1 5 3 2 3 4 3 1 ...
    ##  $ Living_rooms         : int  1 2 0 2 2 1 1 2 1 1 ...
    ##  $ Kitchens             : int  1 1 0 1 1 1 1 1 1 1 ...
    ##  $ Bathrooms            : int  1 2 0 3 1 1 1 2 1 1 ...
    ##  $ Floors               : int  6 7 32 6 6 6 18 8 9 18 ...
    ##  $ Building_type        : Factor w/ 4 levels "Tower","Bungalow",..: 4 4 1 4 4 4 1 4 3 1 ...
    ##  $ Renovation           : Factor w/ 4 levels "Other","Rough",..: 1 4 3 3 2 2 3 3 4 4 ...
    ##  $ Building_structure   : Factor w/ 6 levels "Unknown","Mixed",..: 2 2 6 2 2 1 6 6 6 6 ...
    ##  $ Ladder_ratio         : num  0.333 0.5 0.5 0.5 0.5 0.25 0.333 0.333 0.333 0.5 ...
    ##  $ Elevator             : Factor w/ 2 levels "No","Yes": 1 1 2 1 1 1 2 2 2 2 ...
    ##  $ Owned_under_5y       : Factor w/ 2 levels "No","Yes": 2 2 2 2 2 1 1 1 2 1 ...
    ##  $ Subway               : Factor w/ 2 levels "No","Yes": 1 1 2 1 2 2 1 2 2 1 ...
    ##  $ Price_m2             : int  22078 24507 32794 20579 29483 24649 63628 76198 61186 43279 ...
    ##  $ Total_price          : num  170 360 470 580 330 200 649 1300 826 264 ...
    ##  $ out_cap_Longitude    : num  116 116 117 116 117 ...
    ##  $ out_cap_Latitude     : num  40.1 40.1 39.9 40.1 39.9 ...
    ##  $ out_cap_DOM          : num  45 45 45 45 45 45 45 45 45 45 ...
    ##  $ out_cap_Followers    : num  6 4 3 39 39 39 39 26 39 39 ...
    ##  $ out_cap_Area_m2      : num  77 147 143 137 112 ...
    ##  $ out_cap_Bedrooms     : num  2 3 1 3 3 2 3 3 3 1 ...
    ##  $ out_cap_Living_rooms : num  1 2 0 2 2 1 1 2 1 1 ...
    ##  $ out_cap_Kitchens     : num  1 1 1 1 1 1 1 1 1 1 ...
    ##  $ out_cap_Bathrooms    : num  1 2 1 2 1 1 1 2 1 1 ...
    ##  $ out_cap_Ladder_ratio : num  0.333 0.5 0.5 0.5 0.5 0.25 0.333 0.333 0.333 0.5 ...
    ##  $ out_cap_Price_m2     : num  22078 24507 32794 20579 29483 ...
    ##  $ out_cap_Total_price  : num  170 360 470 580 330 ...
    ##  $ out_flag_Longitude   : num  0 0 0 0 0 0 0 0 0 0 ...
    ##  $ out_flag_Latitude    : num  1 1 0 0 0 0 0 0 0 0 ...
    ##  $ out_flag_DOM         : num  1 1 1 1 1 1 1 1 1 1 ...
    ##  $ out_flag_Followers   : num  0 0 0 1 1 1 1 0 1 1 ...
    ##  $ out_flag_Area_m2     : num  0 0 0 1 0 0 0 1 0 0 ...
    ##  $ out_flag_Bedrooms    : num  0 0 0 1 0 0 0 1 0 0 ...
    ##  $ out_flag_Living_rooms: num  0 1 1 1 1 0 0 1 0 0 ...
    ##  $ out_flag_Kitchens    : num  0 0 1 0 0 0 0 0 0 0 ...
    ##  $ out_flag_Bathrooms   : num  0 1 1 1 0 0 0 1 0 0 ...
    ##  $ out_flag_Ladder_ratio: num  0 0 0 0 0 0 0 0 0 0 ...
    ##  $ out_flag_Price_m2    : num  0 0 0 0 0 0 0 0 0 0 ...
    ##  $ out_flag_Total_price : num  0 0 0 0 0 0 0 1 1 0 ...
    ##  - attr(*, ".internal.selfref")=<pointer: 0x7a91089ee0>

The output keeps the original columns and adds, for each variable with
outliers, an `out_flag_` column (1 if the value is an outlier) and a
column with the capped values. This keeps raw and treated values side by
side.

## 2.5 Where the homes are

A base map of Beijing is loaded from `data/beijing_map.RData` (a `ggmap`
object called `beijing`).

``` r
load(here("data", "beijing_map.RData"), verbose = TRUE)
```

    ## Loading objects:
    ##   beijing

``` r
# The saved map is a ggplot object from an older ggplot2 and no longer draws (it prints NULL).
# Rebuild it with the current ggplot2 from the map tiles stored inside it.
tiles <- unclass(beijing)$plot_env$ggmap
bb <- attr(tiles, "bb")
class(tiles) <- "raster"
beijing <- ggplot() +
  annotation_raster(tiles, xmin = bb$ll.lon, xmax = bb$ur.lon, ymin = bb$ll.lat, ymax = bb$ur.lat) +
  coord_quickmap(xlim = c(bb$ll.lon, bb$ur.lon), ylim = c(bb$ll.lat, bb$ur.lat), expand = FALSE) +
  labs(x = "Longitude", y = "Latitude") +
  theme_minimal()
```

#### By total price band

``` r
mbOK$Total_price_band <- cut(mbOK$out_cap_Total_price, breaks = 4)
levels(mbOK$Total_price_band) <- c("Up to ¥2.0M", "¥2.0M to ¥4.0M", "¥4.0M to ¥6.0M", "¥6.0M to ¥8.1M")
mbOK %>% count(Total_price_band)
```

<div class="kable-table">

| Total_price_band |    n |
|:-----------------|-----:|
| Up to ¥2.0M      | 1812 |
| ¥2.0M to ¥4.0M   | 3363 |
| ¥4.0M to ¥6.0M   | 1334 |
| ¥6.0M to ¥8.1M   |  946 |

</div>

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Total_price_band), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-55-1.png)<!-- -->

#### By price per m² band

``` r
mbOK$Price_m2_band <- cut(mbOK$out_cap_Price_m2, breaks = 4)
levels(mbOK$Price_m2_band) <- c("Up to ¥23,600/m²", "¥23,600 to ¥47,200/m²", "¥47,200 to ¥70,800/m²", "¥70,800 to ¥94,500/m²")
mbOK %>% count(Price_m2_band)
```

<div class="kable-table">

| Price_m2_band         |    n |
|:----------------------|-----:|
| Up to ¥23,600/m²      |  987 |
| ¥23,600 to ¥47,200/m² | 3809 |
| ¥47,200 to ¥70,800/m² | 1739 |
| ¥70,800 to ¥94,500/m² |  920 |

</div>

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Price_m2_band), size = 0.8, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-57-1.png)<!-- -->

#### By floor area

``` r
mbOK$Area_band <- cut(mbOK$out_cap_Area_m2, breaks = 4)
levels(mbOK$Area_band) <- c("Up to 46 m²", "46 to 86 m²", "86 to 126 m²", "126 to 165 m²")
mbOK %>% count(Area_band)
```

<div class="kable-table">

| Area_band     |    n |
|:--------------|-----:|
| Up to 46 m²   |  857 |
| 46 to 86 m²   | 3450 |
| 86 to 126 m²  | 2193 |
| 126 to 165 m² |  955 |

</div>

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Area_band), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-59-1.png)<!-- -->

#### By building type

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Building_type), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-60-1.png)<!-- -->

#### By renovation condition

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Renovation), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-61-1.png)<!-- -->

#### By building structure

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Building_structure), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-62-1.png)<!-- -->

#### By floors in the building

``` r
mbOK$Floors_band <- cut(mbOK$Floors, breaks = 4)
levels(mbOK$Floors_band) <- c("Up to 11 floors", "12 to 21 floors", "22 to 31 floors", "32 to 42 floors")
mbOK %>% count(Floors_band)
```

<div class="kable-table">

| Floors_band     |    n |
|:----------------|-----:|
| Up to 11 floors | 2707 |
| 12 to 21 floors | 2436 |
| 22 to 31 floors | 2177 |
| 32 to 42 floors |  135 |

</div>

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Floors_band), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-64-1.png)<!-- -->

#### With and without elevator

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Elevator), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-65-1.png)<!-- -->

#### Near a subway station

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Subway), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-66-1.png)<!-- -->

#### Owned for under five years

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Owned_under_5y), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-67-1.png)<!-- -->

#### By days on market

``` r
mbOK$DOM_band <- cut(mbOK$out_cap_DOM, breaks = 4)
levels(mbOK$DOM_band) <- c("Up to 12 days", "13 to 23 days", "24 to 34 days", "35 to 45 days")
mbOK %>% count(DOM_band)
```

<div class="kable-table">

| DOM_band      |    n |
|:--------------|-----:|
| Up to 12 days | 5894 |
| 35 to 45 days | 1561 |

</div>

``` r
beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = DOM_band), size = 0.5, alpha = 1)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-69-1.png)<!-- -->

# 3. Modelling

## 3.1 Modelling data

Variables kept, based on their relationship with the target:

- Longitude and latitude
- Renovation condition
- Building structure
- Ladder ratio
- Elevator
- Subway
- Floor area (capped)
- Bathrooms (capped)
- Price per m² (capped)
- Total price (capped, target)

``` r
mb_mod <- mbOK[, c(1, 2, 12:15, 17, 24, 28, 30, 31)]
names(mb_mod)[8]  <- "Area_m2"
names(mb_mod)[9]  <- "Bathrooms"
names(mb_mod)[10] <- "Price_m2"
names(mb_mod)[11] <- "Total_price"

head(mb_mod)
```

<div class="kable-table">

| Longitude | Latitude | Renovation | Building_structure | Ladder_ratio | Elevator | Subway | Area_m2 | Bathrooms | Price_m2 | Total_price |
|---:|---:|:---|:---|---:|:---|:---|---:|---:|---:|---:|
| 116.2324 | 40.23553 | Other | Mixed | 0.333 | No | No | 77.000 | 1 | 22078 | 170 |
| 116.2495 | 40.22179 | Hardcover | Mixed | 0.500 | No | No | 146.900 | 2 | 24507 | 360 |
| 116.5239 | 39.92328 | Simplicity | Steel and concrete | 0.500 | Yes | Yes | 143.320 | 1 | 32794 | 470 |
| 116.4300 | 40.06624 | Simplicity | Mixed | 0.500 | No | No | 136.936 | 2 | 20579 | 580 |
| 116.5209 | 39.91885 | Rough | Mixed | 0.500 | No | Yes | 111.930 | 1 | 29483 | 330 |
| 116.2258 | 39.80226 | Rough | Unknown | 0.250 | No | Yes | 81.140 | 1 | 24649 | 200 |

</div>

**Leakage note.** Total price is approximately price per m² × floor
area, and both are predictors. Models can rebuild the target almost
exactly, which inflates R². The comparison between models and the
interpretability analysis are the point of this notebook; a follow-up
run should drop `Price_m2`.

## 3.2 Resampling and metric

10-fold cross-validation, one repeat:

``` r
control <- trainControl(
  method        = "repeatedcv",
  number        = 10,
  repeats       = 1,
  returnResamp  = "final",
  allowParallel = TRUE
)

metric <- "RMSE"
```

## 3.3 Train and test split

80% training, 20% test:

``` r
set.seed(100)
train_sample <- createDataPartition(y = mb_mod$Total_price, p = .8, list = FALSE)
train <- mb_mod[train_sample, ]
test  <- mb_mod[-train_sample, ]

summary(train)
```

    ##    Longitude        Latitude          Renovation            Building_structure  Ladder_ratio    Elevator   Subway        Area_m2         Bathrooms        Price_m2    
    ##  Min.   :116.1   Min.   :39.63   Other     :1744   Unknown           :  85     Min.   : 0.031   No :1825   No :2387   Min.   :  6.90   Min.   :1.000   Min.   :    2  
    ##  1st Qu.:116.3   1st Qu.:39.89   Rough     : 155   Mixed             :1400     1st Qu.: 0.250   Yes:4141   Yes:3579   1st Qu.: 56.76   1st Qu.:1.000   1st Qu.:28956  
    ##  Median :116.4   Median :39.93   Simplicity:1311   Brick and wood    :  61     Median : 0.333                         Median : 76.86   Median :1.000   Median :39434  
    ##  Mean   :116.4   Mean   :39.95   Hardcover :2756   Brick and concrete: 187     Mean   : 0.361                         Mean   : 81.71   Mean   :1.192   Mean   :43204  
    ##  3rd Qu.:116.5   3rd Qu.:39.99                     Steel             :   5     3rd Qu.: 0.500                         3rd Qu.:100.08   3rd Qu.:1.000   3rd Qu.:55130  
    ##  Max.   :116.7   Max.   :40.25                     Steel and concrete:4228     Max.   :10.000                         Max.   :165.09   Max.   :2.000   Max.   :94420  
    ##   Total_price   
    ##  Min.   :  0.1  
    ##  1st Qu.:205.0  
    ##  Median :305.0  
    ##  Mean   :341.8  
    ##  3rd Qu.:445.0  
    ##  Max.   :805.0

``` r
summary(test)
```

    ##    Longitude        Latitude          Renovation           Building_structure  Ladder_ratio    Elevator   Subway       Area_m2         Bathrooms        Price_m2    
    ##  Min.   :116.1   Min.   :39.63   Other     :442   Unknown           :  28     Min.   :0.0200   No : 471   No :626   Min.   : 11.20   Min.   :1.000   Min.   :  195  
    ##  1st Qu.:116.3   1st Qu.:39.89   Rough     : 32   Mixed             : 383     1st Qu.:0.2500   Yes:1018   Yes:863   1st Qu.: 56.80   1st Qu.:1.000   1st Qu.:29282  
    ##  Median :116.4   Median :39.93   Simplicity:340   Brick and wood    :  12     Median :0.3330                        Median : 77.00   Median :1.000   Median :39147  
    ##  Mean   :116.4   Mean   :39.94   Hardcover :675   Brick and concrete:  35     Mean   :0.3578                        Mean   : 81.33   Mean   :1.183   Mean   :43378  
    ##  3rd Qu.:116.5   3rd Qu.:39.99                    Steel             :   0     3rd Qu.:0.5000                        3rd Qu.:100.35   3rd Qu.:1.000   3rd Qu.:55331  
    ##  Max.   :116.7   Max.   :40.25                    Steel and concrete:1031     Max.   :1.0000                        Max.   :164.62   Max.   :2.000   Max.   :94445  
    ##   Total_price   
    ##  Min.   :  2.0  
    ##  1st Qu.:205.0  
    ##  Median :305.0  
    ##  Mean   :340.4  
    ##  3rd Qu.:445.0  
    ##  Max.   :805.0

## 3.4 Models

Each model is trained once and saved to `models/`. If the file exists it
is loaded instead of retrained.

``` r
fit_or_load <- function(file, fit) {
  path <- here("models", file)
  if (file.exists(path)) return(readRDS(path))
  tic(file)
  model <- fit()
  toc()
  saveRDS(model, path)
  model
}
```

### 3.4.1 Generalised linear model (glmnet, Poisson)

``` r
mod_glm <- fit_or_load("model_glm.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "glmnet",
    family    = "poisson",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control
  )
})
```

### 3.4.2 Lasso

Lasso uses its own resampling: 100 bootstrap samples.

``` r
mod_lasso <- fit_or_load("model_lasso.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "glmnet",
    tuneGrid  = expand.grid(alpha = 1, lambda = seq(.001, .1, length = 20)),
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = trainControl(method = "boot", number = 100)
  )
})
```

### 3.4.3 K-nearest neighbours

``` r
mod_knn <- fit_or_load("model_knn.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "knn",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(k = 7:20)
  )
})
```

### 3.4.4 CART

``` r
mod_cart <- fit_or_load("model_cart.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "rpart",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(cp = 0:20 / 100)
  )
})
```

### 3.4.5 Random forest (ranger)

``` r
mod_rf <- fit_or_load("model_rf.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method     = "ranger",
    metric     = metric,
    trControl  = control,
    tuneGrid   = expand.grid(mtry = 8:11, splitrule = c("variance", "extratrees"), min.node.size = 5),
    importance = "impurity"
  )
})
```

### 3.4.6 Support vector machine (radial kernel)

``` r
mod_svm <- fit_or_load("model_svm.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "svmRadial",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(C = c(1, 1.5, 2), sigma = c(0.1, 0.01))
  )
})
```

### 3.4.7 Multilayer perceptron

``` r
mod_mlp <- fit_or_load("model_mlp.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "nnet",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(size = c(1, 4, 7, 10), decay = c(0.1, 0.5, 0.01, 0.05)),
    linout = TRUE, maxit = 300, skip = TRUE, trace = FALSE
  )
})
```

### 3.4.8 Bagging

``` r
mod_bag <- fit_or_load("model_bag.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "treebag",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control
  )
})
```

### 3.4.9 Gradient boosting (gbm)

``` r
mod_gbm <- fit_or_load("model_gbm.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "gbm",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(n.trees = c(300, 400, 500), interaction.depth = c(11, 12, 13), shrinkage = 0.1, n.minobsinnode = 10),
    verbose   = FALSE
  )
})
```

### 3.4.10 XGBoost, single grid

``` r
mod_xgb <- fit_or_load("model_xgb.RDS", function() {
  set.seed(7)
  caret::train(
    Total_price ~ ., data = train,
    method    = "xgbTree",
    metric    = metric,
    preProc   = c("center", "scale"),
    trControl = control,
    tuneGrid  = expand.grid(nrounds = 500, eta = c(0.001, 0.3), max_depth = c(6, 8), gamma = c(1, 3),
                            subsample = c(0.75, 1), min_child_weight = c(2, 3), colsample_bytree = 1)
  )
})
```

### 3.4.11 XGBoost, staged tuning

Instead of one large grid, the hyperparameters are tuned in stages, from
the ones that usually matter most to the ones that matter least:

1.  Number of rounds, learning rate and tree depth.
2.  Tree depth and minimum child weight.
3.  Column and row subsampling.
4.  Gamma.
5.  Number of rounds and learning rate again, with everything else
    fixed.

``` r
mod_xgb_staged <- fit_or_load("model_xgb_staged.RDS", function() {
  fit_xgb <- function(grid) {
    set.seed(7)
    caret::train(
      Total_price ~ ., data = train,
      method    = "xgbTree",
      metric    = metric,
      preProc   = c("center", "scale"),
      trControl = control,
      tuneGrid  = grid
    )
  }

  s1 <- fit_xgb(expand.grid(nrounds = c(200, 300, 400, 500), eta = c(0.01, 0.05, 0.1, 0.2, 0.3, 0.5),
                            max_depth = c(2, 3, 4, 5), gamma = 0, colsample_bytree = 0.3,
                            min_child_weight = 1, subsample = 1))
  b1 <- s1$bestTune

  s2 <- fit_xgb(expand.grid(nrounds = b1$nrounds, eta = b1$eta, max_depth = 3:7, gamma = 0,
                            colsample_bytree = 0.3, min_child_weight = 1:5, subsample = 1))
  b2 <- s2$bestTune

  s3 <- fit_xgb(expand.grid(nrounds = b1$nrounds, eta = b1$eta, max_depth = b2$max_depth, gamma = 0,
                            colsample_bytree = seq(0.1, 0.9, 0.1), min_child_weight = b2$min_child_weight,
                            subsample = c(0.25, 0.5, 0.75, 1.0)))
  b3 <- s3$bestTune

  s4 <- fit_xgb(expand.grid(nrounds = b1$nrounds, eta = b1$eta, max_depth = b2$max_depth,
                            gamma = seq(0, 1, 0.05), colsample_bytree = b3$colsample_bytree,
                            min_child_weight = b2$min_child_weight, subsample = b3$subsample))
  b4 <- s4$bestTune

  fit_xgb(expand.grid(nrounds = c(200, 300, 400, 500), eta = c(0.01, 0.05, 0.1, 0.2, 0.3, 0.5),
                      max_depth = b2$max_depth, gamma = b4$gamma, colsample_bytree = b3$colsample_bytree,
                      min_child_weight = b2$min_child_weight, subsample = b3$subsample))
})
```

## 3.5 Helper functions

``` r
# Tables as Markdown so GitHub shows them as text (readable in light and dark mode)
fmt_table <- function(x, caption = NULL) {
  knitr::kable(x, digits = 4, caption = caption)
}

# R², RMSE and MAE on the training and test sets
model_metrics <- function(model) {
  score <- function(data) {
    pred <- predict(model, data, type = "raw")
    c(R2 = R2(pred, data$Total_price), RMSE = RMSE(pred, data$Total_price), MAE = MAE(pred, data$Total_price))
  }
  res <- rbind(Train = score(train), Test = score(test))
  fmt_table(data.frame(Sample = rownames(res), round(res, 3), row.names = NULL))
}

# Best tuning configurations from cross-validation
cv_table <- function(model, name) {
  fmt_table(model$results %>% arrange(-Rsquared) %>% head(10),
            caption = paste(name, "- cross-validation results, sorted by R²"))
}
```

## 3.6 Results by model

### 3.6.1 GLM

``` r
cv_table(mod_glm, "GLM")
```

| alpha |  lambda |     RMSE | Rsquared |      MAE | RMSESD | RsquaredSD |  MAESD |
|------:|--------:|---------:|---------:|---------:|-------:|-----------:|-------:|
|  1.00 |  2.2169 | 378.5766 |   0.8844 | 336.1166 | 2.5046 |     0.0119 | 1.8593 |
|  0.55 |  2.2169 | 378.5765 |   0.8839 | 336.1184 | 2.5043 |     0.0122 | 1.8592 |
|  0.55 |  0.2217 | 378.5763 |   0.8823 | 336.1212 | 2.5040 |     0.0126 | 1.8591 |
|  1.00 |  0.2217 | 378.5763 |   0.8823 | 336.1214 | 2.5040 |     0.0126 | 1.8591 |
|  0.10 |  2.2169 | 378.5764 |   0.8823 | 336.1203 | 2.5041 |     0.0125 | 1.8591 |
|  0.10 |  0.2217 | 378.5763 |   0.8821 | 336.1208 | 2.5040 |     0.0126 | 1.8591 |
|  1.00 | 22.1690 |  79.5487 |   0.8127 |  57.7082 | 3.4348 |     0.0251 | 1.9933 |
|  0.55 | 22.1690 |  78.7283 |   0.8021 |  54.3528 | 4.3808 |     0.0271 | 2.0688 |
|  0.10 | 22.1690 |  79.0310 |   0.7967 |  51.0774 | 5.7185 |     0.0286 | 2.1813 |

GLM - cross-validation results, sorted by R²

``` r
model_metrics(mod_glm)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.801 | 78.724 | 54.310 |
| Test   | 0.792 | 79.155 | 53.707 |

``` r
plot(mod_glm)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-86-1.png)<!-- -->

``` r
plot(varImp(mod_glm))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-86-2.png)<!-- -->

### 3.6.2 Lasso

``` r
cv_table(mod_lasso, "Lasso")
```

| alpha | lambda |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|------:|-------:|--------:|---------:|--------:|-------:|-----------:|-------:|
|     1 | 0.1000 | 59.1685 |   0.8853 | 38.2578 | 1.2660 |     0.0043 | 0.6913 |
|     1 | 0.0948 | 59.1690 |   0.8853 | 38.2595 | 1.2658 |     0.0043 | 0.6917 |
|     1 | 0.0896 | 59.1693 |   0.8853 | 38.2607 | 1.2657 |     0.0043 | 0.6920 |
|     1 | 0.0844 | 59.1695 |   0.8853 | 38.2615 | 1.2656 |     0.0043 | 0.6921 |
|     1 | 0.0792 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6922 |
|     1 | 0.0010 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6921 |
|     1 | 0.0062 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6921 |
|     1 | 0.0114 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6921 |
|     1 | 0.0166 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6921 |
|     1 | 0.0218 | 59.1696 |   0.8853 | 38.2616 | 1.2656 |     0.0043 | 0.6921 |

Lasso - cross-validation results, sorted by R²

``` r
model_metrics(mod_lasso)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.886 | 58.949 | 38.075 |
| Test   | 0.886 | 58.617 | 37.290 |

``` r
plot(mod_lasso)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-87-1.png)<!-- -->

``` r
plot(varImp(mod_lasso))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-87-2.png)<!-- -->

### 3.6.3 K-nearest neighbours

``` r
cv_table(mod_knn, "KNN")
```

|   k |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|----:|--------:|---------:|--------:|-------:|-----------:|-------:|
|   7 | 67.8148 |   0.8504 | 45.1062 | 4.6235 |     0.0181 | 2.4368 |
|   8 | 68.7300 |   0.8466 | 46.0253 | 4.3098 |     0.0172 | 2.1207 |
|   9 | 69.4761 |   0.8437 | 46.6699 | 4.0290 |     0.0159 | 2.1113 |
|  10 | 70.3456 |   0.8399 | 47.3994 | 4.2360 |     0.0168 | 2.1532 |
|  11 | 70.9711 |   0.8371 | 48.0412 | 4.2118 |     0.0170 | 2.1961 |
|  12 | 71.6887 |   0.8341 | 48.6548 | 4.0038 |     0.0165 | 2.0234 |
|  13 | 72.1510 |   0.8321 | 49.1962 | 3.8739 |     0.0160 | 2.0156 |
|  14 | 72.7974 |   0.8294 | 49.7142 | 3.5552 |     0.0145 | 1.8854 |
|  15 | 73.3001 |   0.8273 | 50.1457 | 3.5914 |     0.0148 | 1.9476 |
|  16 | 73.9494 |   0.8243 | 50.6632 | 3.6815 |     0.0151 | 2.0971 |

KNN - cross-validation results, sorted by R²

``` r
model_metrics(mod_knn)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.898 | 56.182 | 36.693 |
| Test   | 0.862 | 64.576 | 42.212 |

``` r
plot(mod_knn)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-88-1.png)<!-- -->

``` r
plot(varImp(mod_knn))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-88-2.png)<!-- -->

### 3.6.4 CART

``` r
cv_table(mod_cart, "CART")
```

|   cp |     RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|-----:|---------:|---------:|--------:|-------:|-----------:|-------:|
| 0.00 |  26.0484 |   0.9774 | 13.2476 | 3.5603 |     0.0061 | 0.8024 |
| 0.01 |  68.5507 |   0.8453 | 50.1608 | 5.3229 |     0.0234 | 2.6726 |
| 0.02 |  78.3271 |   0.7981 | 58.4312 | 4.4579 |     0.0251 | 3.6292 |
| 0.03 |  91.1705 |   0.7269 | 69.1926 | 3.8950 |     0.0276 | 4.4421 |
| 0.04 | 103.7986 |   0.6466 | 80.2143 | 4.5720 |     0.0313 | 2.9535 |
| 0.05 | 108.9791 |   0.6106 | 85.1122 | 6.1965 |     0.0404 | 5.0225 |
| 0.06 | 111.5709 |   0.5923 | 87.0963 | 3.2881 |     0.0256 | 2.8646 |
| 0.07 | 111.5709 |   0.5923 | 87.0963 | 3.2881 |     0.0256 | 2.8646 |
| 0.08 | 111.5709 |   0.5923 | 87.0963 | 3.2881 |     0.0256 | 2.8646 |
| 0.09 | 111.5709 |   0.5923 | 87.0963 | 3.2881 |     0.0256 | 2.8646 |

CART - cross-validation results, sorted by R²

``` r
model_metrics(mod_cart)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.989 | 17.911 |  8.999 |
| Test   | 0.978 | 25.953 | 12.693 |

``` r
plot(mod_cart)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-89-1.png)<!-- -->

``` r
plot(varImp(mod_cart))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-89-2.png)<!-- -->

### 3.6.5 Random forest

``` r
cv_table(mod_rf, "Random forest")
```

| mtry | splitrule  | min.node.size |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|-----:|:-----------|--------------:|--------:|---------:|--------:|-------:|-----------:|-------:|
|   11 | variance   |             5 | 20.5213 |   0.9861 |  8.1006 | 2.9003 |     0.0039 | 0.6590 |
|   10 | variance   |             5 | 20.9874 |   0.9856 |  8.6211 | 2.8425 |     0.0040 | 0.7537 |
|    9 | variance   |             5 | 21.8067 |   0.9845 |  9.3066 | 2.7498 |     0.0039 | 0.7311 |
|    8 | variance   |             5 | 22.9627 |   0.9831 | 10.2904 | 2.6475 |     0.0040 | 0.7520 |
|   11 | extratrees |             5 | 28.3991 |   0.9743 | 12.6274 | 2.8780 |     0.0054 | 0.9193 |
|   10 | extratrees |             5 | 29.6635 |   0.9722 | 13.8422 | 2.7527 |     0.0054 | 0.8538 |
|    9 | extratrees |             5 | 31.0014 |   0.9701 | 15.1617 | 2.6278 |     0.0053 | 0.8513 |
|    8 | extratrees |             5 | 32.9024 |   0.9670 | 17.0342 | 2.8436 |     0.0058 | 1.0948 |

Random forest - cross-validation results, sorted by R²

``` r
model_metrics(mod_rf)
```

| Sample |    R2 |   RMSE |   MAE |
|:-------|------:|-------:|------:|
| Train  | 0.997 |  9.153 | 3.502 |
| Test   | 0.986 | 20.765 | 7.747 |

``` r
plot(mod_rf)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-90-1.png)<!-- -->

``` r
plot(varImp(mod_rf))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-90-2.png)<!-- -->

### 3.6.6 Support vector machine

``` r
cv_table(mod_svm, "SVM")
```

|   C | sigma |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|----:|------:|--------:|---------:|--------:|-------:|-----------:|-------:|
| 2.0 |  0.10 | 42.5755 |   0.9416 | 21.8116 | 4.1020 |     0.0104 | 1.4463 |
| 1.5 |  0.10 | 42.8143 |   0.9411 | 21.8713 | 4.0747 |     0.0104 | 1.4790 |
| 1.0 |  0.10 | 43.4210 |   0.9397 | 22.0796 | 4.1338 |     0.0107 | 1.5027 |
| 2.0 |  0.01 | 52.9060 |   0.9091 | 26.6475 | 4.2939 |     0.0142 | 1.4705 |
| 1.5 |  0.01 | 53.3168 |   0.9076 | 26.9480 | 4.2918 |     0.0143 | 1.4387 |
| 1.0 |  0.01 | 53.6834 |   0.9061 | 27.4747 | 4.2881 |     0.0144 | 1.4275 |

SVM - cross-validation results, sorted by R²

``` r
model_metrics(mod_svm)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.960 | 35.514 | 17.957 |
| Test   | 0.944 | 41.409 | 20.495 |

``` r
plot(mod_svm)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-91-1.png)<!-- -->

``` r
plot(varImp(mod_svm))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-91-2.png)<!-- -->

### 3.6.7 Multilayer perceptron

``` r
cv_table(mod_mlp, "MLP")
```

| size | decay |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|-----:|------:|--------:|---------:|--------:|-------:|-----------:|-------:|
|   10 |  0.10 | 49.4410 |   0.9194 | 30.1074 | 4.6136 |     0.0159 | 3.6845 |
|   10 |  0.05 | 49.1952 |   0.9193 | 30.5343 | 7.4093 |     0.0260 | 4.6901 |
|   10 |  0.01 | 50.6782 |   0.9155 | 31.5705 | 4.3930 |     0.0151 | 2.7653 |
|   10 |  0.50 | 50.9466 |   0.9139 | 31.7121 | 6.9454 |     0.0219 | 5.0570 |
|    7 |  0.50 | 54.3704 |   0.9024 | 33.8048 | 5.9958 |     0.0218 | 4.4010 |
|    7 |  0.10 | 54.9145 |   0.9010 | 33.4126 | 5.8505 |     0.0183 | 3.5842 |
|    7 |  0.05 | 55.0310 |   0.9007 | 34.0582 | 4.1269 |     0.0141 | 2.4261 |
|    7 |  0.01 | 55.5016 |   0.8989 | 35.0115 | 4.4164 |     0.0147 | 2.7862 |
|    4 |  0.50 | 55.6033 |   0.8984 | 34.2056 | 5.1057 |     0.0172 | 3.3605 |
|    4 |  0.01 | 56.7994 |   0.8937 | 35.3721 | 5.3569 |     0.0198 | 3.3685 |

MLP - cross-validation results, sorted by R²

``` r
model_metrics(mod_mlp)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.943 | 41.835 | 25.569 |
| Test   | 0.931 | 45.425 | 26.665 |

``` r
plot(mod_mlp)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-92-1.png)<!-- -->

``` r
plot(varImp(mod_mlp))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-92-2.png)<!-- -->

### 3.6.8 Bagging

``` r
cv_table(mod_bag, "Bagging")
```

| parameter |    RMSE | Rsquared |     MAE | RMSESD | RsquaredSD |  MAESD |
|:----------|--------:|---------:|--------:|-------:|-----------:|-------:|
| none      | 56.3038 |   0.8987 | 39.7329 | 4.4404 |     0.0172 | 1.8472 |

Bagging - cross-validation results, sorted by R²

``` r
model_metrics(mod_bag)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.903 | 55.313 | 38.942 |
| Test   | 0.894 | 56.875 | 40.564 |

``` r
plot(varImp(mod_bag))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-93-1.png)<!-- -->

### 3.6.9 Gradient boosting

``` r
cv_table(mod_gbm, "GBM")
```

| shrinkage | interaction.depth | n.minobsinnode | n.trees | RMSE | Rsquared | MAE | RMSESD | RsquaredSD | MAESD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 13 | 10 | 400 | 19.7143 | 0.9871 | 9.7287 | 2.7974 | 0.0035 | 0.6732 |
| 0.1 | 13 | 10 | 500 | 19.7103 | 0.9871 | 9.5933 | 2.8232 | 0.0035 | 0.7110 |
| 0.1 | 13 | 10 | 300 | 19.8086 | 0.9870 | 9.9331 | 2.7597 | 0.0035 | 0.6981 |
| 0.1 | 12 | 10 | 500 | 20.0852 | 0.9866 | 9.8276 | 2.7071 | 0.0035 | 0.7033 |
| 0.1 | 11 | 10 | 500 | 20.1354 | 0.9865 | 9.9371 | 2.7103 | 0.0034 | 0.7573 |
| 0.1 | 12 | 10 | 400 | 20.1543 | 0.9865 | 9.9758 | 2.7033 | 0.0035 | 0.6805 |
| 0.1 | 12 | 10 | 300 | 20.1858 | 0.9865 | 10.1104 | 2.6523 | 0.0035 | 0.6689 |
| 0.1 | 11 | 10 | 400 | 20.2742 | 0.9864 | 10.1024 | 2.6258 | 0.0034 | 0.7374 |
| 0.1 | 11 | 10 | 300 | 20.3870 | 0.9862 | 10.3372 | 2.7997 | 0.0036 | 0.8065 |

GBM - cross-validation results, sorted by R²

``` r
model_metrics(mod_gbm)
```

| Sample |    R2 |   RMSE |   MAE |
|:-------|------:|-------:|------:|
| Train  | 0.997 |  9.624 | 5.813 |
| Test   | 0.986 | 20.458 | 9.410 |

``` r
plot(mod_gbm)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-94-1.png)<!-- -->

``` r
plot(varImp(mod_gbm))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-94-2.png)<!-- -->

### 3.6.10 XGBoost, single grid

``` r
cv_table(mod_xgb, "XGBoost")
```

| eta | max_depth | gamma | colsample_bytree | min_child_weight | subsample | lambda | alpha | nrounds | RMSE | Rsquared | MAE | RMSESD | RsquaredSD | MAESD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 8 | 3 | 1 | 3 | 1.00 | 1 | 0 | 500 | 21.8544 | 0.9840 | 9.3880 | 3.8041 | 0.0055 | 1.0391 |
| 0.3 | 8 | 1 | 1 | 3 | 1.00 | 1 | 0 | 500 | 22.2610 | 0.9834 | 9.4040 | 3.7872 | 0.0055 | 0.9544 |
| 0.3 | 6 | 3 | 1 | 2 | 1.00 | 1 | 0 | 500 | 22.3279 | 0.9834 | 10.2047 | 3.4529 | 0.0050 | 0.9442 |
| 0.3 | 6 | 3 | 1 | 3 | 1.00 | 1 | 0 | 500 | 22.3652 | 0.9834 | 10.2738 | 3.4218 | 0.0048 | 0.9478 |
| 0.3 | 8 | 3 | 1 | 2 | 1.00 | 1 | 0 | 500 | 22.2730 | 0.9833 | 9.3997 | 3.9555 | 0.0059 | 1.0403 |
| 0.3 | 6 | 1 | 1 | 2 | 1.00 | 1 | 0 | 500 | 22.5281 | 0.9831 | 10.1705 | 3.3753 | 0.0049 | 0.9179 |
| 0.3 | 6 | 1 | 1 | 3 | 1.00 | 1 | 0 | 500 | 22.5438 | 0.9831 | 10.3294 | 3.2501 | 0.0047 | 0.8666 |
| 0.3 | 8 | 1 | 1 | 2 | 1.00 | 1 | 0 | 500 | 22.5371 | 0.9830 | 9.4591 | 3.7593 | 0.0055 | 1.0467 |
| 0.3 | 8 | 3 | 1 | 2 | 0.75 | 1 | 0 | 500 | 22.6060 | 0.9830 | 9.7454 | 3.2838 | 0.0047 | 0.9706 |
| 0.3 | 8 | 3 | 1 | 3 | 0.75 | 1 | 0 | 500 | 23.2001 | 0.9820 | 9.9513 | 3.7973 | 0.0055 | 1.0752 |

XGBoost - cross-validation results, sorted by R²

``` r
model_metrics(mod_xgb)
```

| Sample |    R2 |   RMSE |   MAE |
|:-------|------:|-------:|------:|
| Train  | 0.999 |  4.186 | 2.129 |
| Test   | 0.984 | 22.118 | 9.064 |

``` r
plot(mod_xgb)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-95-1.png)<!-- -->![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-95-2.png)<!-- -->

``` r
plot(varImp(mod_xgb))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-95-3.png)<!-- -->

### 3.6.11 XGBoost, staged tuning

``` r
cv_table(mod_xgb_staged, "XGBoost, staged tuning")
```

| eta | max_depth | gamma | colsample_bytree | min_child_weight | subsample | lambda | alpha | nrounds | RMSE | Rsquared | MAE | RMSESD | RsquaredSD | MAESD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 500 | 21.7430 | 0.9842 | 10.5814 | 3.3851 | 0.0047 | 1.0228 |
| 0.10 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 400 | 21.9014 | 0.9840 | 10.8111 | 3.3315 | 0.0047 | 1.0344 |
| 0.10 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 300 | 22.1364 | 0.9837 | 11.0868 | 3.3060 | 0.0047 | 1.0602 |
| 0.05 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 500 | 22.1833 | 0.9836 | 11.1040 | 3.0940 | 0.0046 | 0.8182 |
| 0.20 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 400 | 22.1986 | 0.9835 | 11.1906 | 3.7262 | 0.0055 | 1.0457 |
| 0.20 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 500 | 22.2161 | 0.9835 | 11.0380 | 3.7559 | 0.0056 | 1.0588 |
| 0.20 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 300 | 22.2956 | 0.9834 | 11.4049 | 3.6849 | 0.0055 | 1.0485 |
| 0.30 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 400 | 22.4862 | 0.9832 | 11.5372 | 3.1764 | 0.0046 | 1.1784 |
| 0.05 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 400 | 22.4713 | 0.9832 | 11.3827 | 3.0678 | 0.0046 | 0.8320 |
| 0.30 | 4 | 0.5 | 0.9 | 5 | 1 | 1 | 0 | 300 | 22.5053 | 0.9832 | 11.7157 | 3.1312 | 0.0045 | 1.1832 |

XGBoost, staged tuning - cross-validation results, sorted by R²

``` r
model_metrics(mod_xgb_staged)
```

| Sample |    R2 |   RMSE |    MAE |
|:-------|------:|-------:|-------:|
| Train  | 0.993 | 14.089 |  7.341 |
| Test   | 0.982 | 23.389 | 11.114 |

``` r
plot(mod_xgb_staged)
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-96-1.png)<!-- -->

``` r
plot(varImp(mod_xgb_staged))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-96-2.png)<!-- -->

# 4. Comparing the models

All models except Lasso share the same 10-fold resampling, so their
fold-level results can be compared directly (Lasso used bootstrap
resampling).

``` r
results <- resamples(list(
  GLM            = mod_glm,
  CART           = mod_cart,
  KNN            = mod_knn,
  MLP            = mod_mlp,
  SVM            = mod_svm,
  RF             = mod_rf,
  Bagging        = mod_bag,
  GBM            = mod_gbm,
  XGBoost        = mod_xgb,
  XGBoost_staged = mod_xgb_staged
))

summary(results)
```

    ## 
    ## Call:
    ## summary.resamples(object = results)
    ## 
    ## Models: GLM, CART, KNN, MLP, SVM, RF, Bagging, GBM, XGBoost, XGBoost_staged 
    ## Number of resamples: 10 
    ## 
    ## MAE 
    ##                     Min.   1st Qu.    Median      Mean   3rd Qu.     Max. NA's
    ## GLM            50.012227 53.632428 54.778198 54.352844 55.606228 57.31189    0
    ## CART           11.431265 13.092170 13.423894 13.247576 13.512403 14.25842    0
    ## KNN            39.456060 44.744243 45.730989 45.106200 46.518355 47.54887    0
    ## MLP            26.133908 27.177707 28.854319 30.534291 32.285088 39.73300    0
    ## SVM            19.381780 21.125727 21.797708 21.811635 22.596662 24.35778    0
    ## RF              6.884148  7.601143  8.201511  8.100551  8.653277  8.87845    0
    ## Bagging        37.186230 38.580393 39.498340 39.732933 40.242353 43.56385    0
    ## GBM             8.467983  9.347183  9.607960  9.593335 10.075433 10.67176    0
    ## XGBoost         7.641935  8.650490  9.612775  9.388006 10.132071 10.96824    0
    ## XGBoost_staged  8.583612  9.924967 10.774926 10.581386 11.245584 11.86734    0
    ## 
    ## RMSE 
    ##                    Min.  1st Qu.   Median     Mean  3rd Qu.     Max. NA's
    ## GLM            72.10426 75.97229 79.00158 78.72830 80.77813 85.21690    0
    ## CART           19.59182 24.42388 25.81250 26.04838 28.62051 31.56970    0
    ## KNN            58.84353 65.75853 68.85159 67.81482 71.53552 72.54528    0
    ## MLP            41.62956 44.21893 46.81895 49.19523 50.67588 63.79547    0
    ## SVM            37.33774 39.97924 42.10462 42.57549 44.74535 51.21902    0
    ## RF             15.96833 19.17115 19.80171 20.52134 22.29721 25.66583    0
    ## Bagging        52.16843 53.40645 54.82945 56.30384 58.15385 66.75297    0
    ## GBM            15.00755 18.70997 20.07977 19.71034 21.04418 23.96062    0
    ## XGBoost        16.56208 19.29507 21.70506 21.85440 24.19327 27.98517    0
    ## XGBoost_staged 15.80386 19.93720 22.02145 21.74297 23.23517 27.46551    0
    ## 
    ## Rsquared 
    ##                     Min.   1st Qu.    Median      Mean   3rd Qu.      Max. NA's
    ## GLM            0.7591709 0.7837116 0.8024299 0.8020850 0.8233394 0.8388142    0
    ## CART           0.9680840 0.9724345 0.9778646 0.9774147 0.9808865 0.9873351    0
    ## KNN            0.8274241 0.8389001 0.8470850 0.8503947 0.8586572 0.8871041    0
    ## MLP            0.8677109 0.9160516 0.9272370 0.9192724 0.9351880 0.9444446    0
    ## SVM            0.9184412 0.9366058 0.9438051 0.9416357 0.9485317 0.9538453    0
    ## RF             0.9786266 0.9843506 0.9872918 0.9861151 0.9878636 0.9916890    0
    ## Bagging        0.8549609 0.8958055 0.9046002 0.8987430 0.9090868 0.9124739    0
    ## GBM            0.9812928 0.9858271 0.9868165 0.9870871 0.9887248 0.9925488    0
    ## XGBoost        0.9743141 0.9809794 0.9848863 0.9839942 0.9876604 0.9908930    0
    ## XGBoost_staged 0.9752509 0.9827338 0.9845528 0.9842458 0.9864493 0.9916554    0

``` r
dotplot(results, scales = list(relation = "free"))
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-98-1.png)<!-- -->

Pairwise differences between models:

``` r
summary(diff(results))
```

    ## 
    ## Call:
    ## summary.diff.resamples(object = diff(results))
    ## 
    ## p-value adjustment: bonferroni 
    ## Upper diagonal: estimates of the difference
    ## Lower diagonal: p-value for H0: difference = 0
    ## 
    ## MAE 
    ##                GLM       CART      KNN       MLP       SVM       RF        Bagging   GBM       XGBoost   XGBoost_staged
    ## GLM                       41.1053    9.2466   23.8186   32.5412   46.2523   14.6199   44.7595   44.9648   43.7715      
    ## CART           3.361e-12           -31.8586  -17.2867   -8.5641    5.1470  -26.4854    3.6542    3.8596    2.6662      
    ## KNN            0.0004187 7.668e-10            14.5719   23.2946   37.0056    5.3733   35.5129   35.7182   34.5248      
    ## MLP            2.397e-06 5.636e-05 0.0014379             8.7227   22.4337   -9.1986   20.9410   21.1463   19.9529      
    ## SVM            4.656e-11 1.027e-06 5.723e-09 0.0045078            13.7111  -17.9213   12.2183   12.4236   11.2302      
    ## RF             4.838e-13 2.112e-07 1.793e-10 3.360e-06 4.845e-10           -31.6324   -1.4928   -1.2875   -2.4808      
    ## Bagging        1.769e-07 4.184e-10 0.0013270 0.0090623 8.421e-09 5.369e-11            30.1396   30.3449   29.1515      
    ## GBM            3.980e-13 3.938e-06 3.353e-10 4.609e-06 1.948e-09 5.678e-06 7.467e-11             0.2053   -0.9881      
    ## XGBoost        1.161e-13 5.107e-06 3.659e-10 4.570e-06 5.661e-10 0.0030950 4.787e-11 1.0000000            -1.1934      
    ## XGBoost_staged 4.625e-13 0.0013162 4.879e-10 8.205e-06 1.694e-09 5.410e-05 8.703e-11 0.0412693 0.0151217               
    ## 
    ## RMSE 
    ##                GLM       CART      KNN       MLP       SVM       RF        Bagging   GBM       XGBoost   XGBoost_staged
    ## GLM                       52.6799   10.9135   29.5331   36.1528   58.2070   22.4245   59.0180   56.8739   56.9853      
    ## CART           2.721e-09           -41.7664  -23.1469  -16.5271    5.5270  -30.2555    6.3380    4.1940    4.3054      
    ## KNN            0.0188861 5.393e-08            18.6196   25.2393   47.2935   11.5110   48.1045   45.9604   46.0718      
    ## MLP            7.541e-06 0.0006374 0.0088466             6.6197   28.6739   -7.1086   29.4849   27.3408   27.4523      
    ## SVM            2.496e-08 0.0002908 4.243e-06 0.1557787            22.0542  -13.7283   22.8652   20.7211   20.8325      
    ## RF             2.928e-11 0.0779757 2.120e-08 5.454e-06 1.838e-08           -35.7825    0.8110   -1.3331   -1.2216      
    ## Bagging        8.314e-06 5.414e-07 0.0004567 0.5271744 3.151e-05 9.179e-09            36.5935   34.4494   34.5609      
    ## GBM            9.900e-11 0.0357568 2.319e-08 4.542e-06 1.771e-08 1.0000000 1.636e-08            -2.1441   -2.0326      
    ## XGBoost        6.111e-12 0.9552889 2.211e-08 9.744e-06 8.128e-09 1.0000000 2.494e-08 1.0000000             0.1114      
    ## XGBoost_staged 1.629e-10 0.9456817 3.663e-08 8.231e-06 4.240e-09 1.0000000 1.244e-08 0.1272858 1.0000000               
    ## 
    ## Rsquared 
    ##                GLM       CART       KNN        MLP        SVM        RF         Bagging    GBM        XGBoost    XGBoost_staged
    ## GLM                      -0.1753297 -0.0483097 -0.1171874 -0.1395507 -0.1840301 -0.0966580 -0.1850021 -0.1819092 -0.1821608    
    ## CART           2.419e-07             0.1270200  0.0581423  0.0357790 -0.0087004  0.0786717 -0.0096724 -0.0065795 -0.0068311    
    ## KNN            0.0702636 1.344e-07             -0.0688777 -0.0912409 -0.1357203 -0.0483483 -0.1366924 -0.1335994 -0.1338511    
    ## MLP            9.932e-06 0.0039232  0.0078401             -0.0223633 -0.0668427  0.0205294 -0.0678147 -0.0647218 -0.0649734    
    ## SVM            1.234e-06 0.0004039  5.076e-06  0.2277262             -0.0444794  0.0428927 -0.0454514 -0.0423585 -0.0426101    
    ## RF             1.064e-07 0.1118740  1.326e-07  0.0003843  8.511e-07              0.0873721 -0.0009720  0.0021209  0.0018693    
    ## Bagging        7.373e-05 6.437e-06  0.0005395  0.9463953  0.0001239  1.034e-06             -0.0883441 -0.0852512 -0.0855028    
    ## GBM            1.239e-07 0.0562290  1.343e-07  0.0003703  9.102e-07  1.0000000  1.281e-06              0.0030929  0.0028413    
    ## XGBoost        7.014e-08 1.0000000  1.072e-07  0.0004129  2.400e-07  1.0000000  1.010e-06  1.0000000             -0.0002516    
    ## XGBoost_staged 1.266e-07 1.0000000  1.557e-07  0.0004353  3.920e-07  0.5733827  9.602e-07  0.1501049  1.0000000

# 5. Interpretability

The four best models are explained with DALEX: gradient boosting, random
forest, XGBoost and XGBoost with staged tuning. All explanations use the
test set.

``` r
make_explainer <- function(model, label) {
  DALEX::explain(model, label = label, data = dplyr::select(test, -Total_price), y = test$Total_price, verbose = FALSE)
}

explainer_gbm        <- make_explainer(mod_gbm, "GBM")
explainer_rf         <- make_explainer(mod_rf, "RF")
explainer_xgb        <- make_explainer(mod_xgb, "XGB")
explainer_xgb_staged <- make_explainer(mod_xgb_staged, "XGB staged")
```

## 5.1 Residuals

``` r
plot(model_performance(explainer_gbm), model_performance(explainer_rf),
     model_performance(explainer_xgb), model_performance(explainer_xgb_staged),
     geom = "boxplot")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-101-1.png)<!-- -->

The residual distributions are similar across the four models, slightly
tighter for the random forest.

## 5.2 Permutation variable importance

``` r
for (e in list(explainer_gbm, explainer_rf, explainer_xgb, explainer_xgb_staged)) {
  print(plot(model_parts(e, loss_function = loss_root_mean_square)))
}
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-102-1.png)<!-- -->![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-102-2.png)<!-- -->![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-102-3.png)<!-- -->![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-102-4.png)<!-- -->

## 5.3 Accumulated local effects of the most correlated variables

Accumulated local effects (ALE) show how a feature changes the
prediction on average. They are preferred over partial dependence when
features are strongly correlated, as price per m² and floor area are
here.

``` r
profile_all <- function(variable, type) {
  plot(model_profile(explainer_gbm, variables = variable, type = type),
       model_profile(explainer_rf, variables = variable, type = type),
       model_profile(explainer_xgb, variables = variable, type = type),
       model_profile(explainer_xgb_staged, variables = variable, type = type))
}

profile_all("Price_m2", "accumulated")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-103-1.png)<!-- -->

``` r
profile_all("Area_m2", "accumulated")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-103-2.png)<!-- -->

## 5.4 Partial dependence of the less correlated variables

``` r
profile_all("Latitude", "partial")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-104-1.png)<!-- -->

``` r
profile_all("Longitude", "partial")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-104-2.png)<!-- -->

``` r
profile_all("Ladder_ratio", "partial")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-104-3.png)<!-- -->

``` r
profile_all("Building_structure", "partial")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-104-4.png)<!-- -->

``` r
profile_all("Bathrooms", "partial")
```

![](beijing-housing-benchmark_files/figure-gfm/unnamed-chunk-104-5.png)<!-- -->

## 5.5 Model choice

All four models are valid for predicting total price. Gradient boosting
or random forest would be the practical choice, as they are faster to
train and use fewer resources than the XGBoost variants for a similar
error.

# 6. Figures for the README

Saves the key figures to `figures/` at the repository root.

``` r
fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE)
save_fig <- function(plot, file, width = 8, height = 5) {
  ggsave(file.path(fig_dir, file), plot, width = width, height = height, dpi = 150, bg = "white")
}

# 1. Leaderboard: cross-validated R² of the best configuration of each model
all_models <- list(GLM = mod_glm, Lasso = mod_lasso, KNN = mod_knn, CART = mod_cart,
                   `Random forest` = mod_rf, SVM = mod_svm, MLP = mod_mlp, Bagging = mod_bag,
                   GBM = mod_gbm, XGBoost = mod_xgb, `XGBoost staged` = mod_xgb_staged)
leaderboard <- bind_rows(lapply(names(all_models), function(n) {
  m <- all_models[[n]]
  best <- merge(m$results, m$bestTune)
  data.frame(Model = n, R2 = best$Rsquared, RMSE = best$RMSE)
}))
p_leader <- ggplot(leaderboard, aes(x = reorder(Model, R2), y = R2)) +
  geom_col(fill = "#00a862") +
  geom_text(aes(label = sprintf("%.3f", R2)), hjust = -0.1, size = 3.5) +
  coord_flip(ylim = c(min(leaderboard$R2) - 0.05, 1.01)) +
  labs(title = "Cross-validated R² by model", x = NULL, y = "R² (10-fold CV)") +
  theme_minimal()
save_fig(p_leader, "leaderboard.png")

# 2. Permutation importance of the best model (GBM)
save_fig(plot(model_parts(explainer_gbm, loss_function = loss_root_mean_square)),
         "importance-gbm.png")

# 3. Accumulated local effects of price per m² for the four best models
ale_price <- plot(model_profile(explainer_gbm, variables = "Price_m2", type = "accumulated"),
                  model_profile(explainer_rf, variables = "Price_m2", type = "accumulated"),
                  model_profile(explainer_xgb, variables = "Price_m2", type = "accumulated"),
                  model_profile(explainer_xgb_staged, variables = "Price_m2", type = "accumulated"))
save_fig(ale_price, "ale-price-m2.png")

# 4. Residuals of the four best models
residuals_plot <- plot(model_performance(explainer_gbm), model_performance(explainer_rf),
                       model_performance(explainer_xgb), model_performance(explainer_xgb_staged),
                       geom = "boxplot")
save_fig(residuals_plot, "residuals.png")

# 5. Map of homes by total price band
p_map <- beijing + geom_point(data = mbOK, aes(Longitude, Latitude, color = Total_price_band), size = 0.5) +
  labs(title = "Homes by total price band", color = NULL)
save_fig(p_map, "map-total-price.png", width = 7, height = 7)
```

# 7. Session info

``` r
sessionInfo()
```

    ## R version 4.6.1 (2026-06-24)
    ## Platform: aarch64-apple-darwin23
    ## Running under: macOS Golden Gate 27.2.1
    ## 
    ## Matrix products: default
    ## BLAS:   /System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib 
    ## LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1
    ## 
    ## locale:
    ## [1] en_US.UTF-8/en_US.UTF-8/en_US.UTF-8/C/en_US.UTF-8/en_US.UTF-8
    ## 
    ## time zone: Europe/Madrid
    ## tzcode source: internal
    ## 
    ## attached base packages:
    ## [1] grid      parallel  stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ##  [1] nortest_1.0-4        corrplot_0.95        ggmap_4.0.2          gridGraphics_0.5-1   mapproj_1.2.12       maps_3.4.4           scales_1.4.0        
    ##  [8] forcats_1.0.1        naniar_1.1.0         visdat_0.6.1         DALEX_2.5.4          tibble_3.3.1         data.table_1.18.6.1  car_3.1-5           
    ## [15] carData_3.0-6        xgboost_3.2.1.1      gbm_2.3.1            patchwork_1.3.2      fastDummies_1.7.6    caret_7.1-0          lattice_0.22-9      
    ## [22] ranger_0.18.0        randomForest_4.7-1.2 corrgram_1.16        ggplot2_4.0.3        SmartEDA_0.3.10      dlookr_0.6.5         dplyr_1.2.1         
    ## [29] MASS_7.3-65          doParallel_1.0.17    iterators_1.0.14     foreach_1.5.2        missRanger_2.6.1     kableExtra_1.4.1     flextable_0.10.5    
    ## [36] tictoc_1.2.1         here_1.0.2          
    ## 
    ## loaded via a namespace (and not attached):
    ##   [1] splines_4.6.1           later_1.4.8             bitops_1.1-0            hardhat_1.4.4           pagedown_0.25           rpart_4.1.27           
    ##   [7] lifecycle_1.0.5         rprojroot_2.1.1         globals_0.20.0          magrittr_2.0.5          rmarkdown_2.32          yaml_2.3.12            
    ##  [13] httpuv_1.6.17           otel_0.2.0              zip_3.0.2               askpass_1.2.1           RColorBrewer_1.1-3      lubridate_1.9.5        
    ##  [19] abind_1.4-8             purrr_1.2.2             nnet_7.3-20             ipred_0.9-16            gdtools_0.6.0           reactable_0.4.5        
    ##  [25] lava_1.11               listenv_1.1.0           ISLR_1.4                ellipse_0.5.0           parallelly_1.50.0       svglite_2.2.2          
    ##  [31] codetools_0.2-20        xml2_1.6.0              tidyselect_1.2.1        shape_1.4.6.1           farver_2.1.2            stats4_4.6.1           
    ##  [37] showtext_0.9-8          jsonlite_2.0.0          e1071_1.7-17            Formula_1.2-6           survival_3.8-6          systemfonts_1.3.2      
    ##  [43] tools_4.6.1             ragg_1.5.2              Rcpp_1.1.2              glue_1.8.1              prodlim_2026.03.11      gridExtra_2.3.1        
    ##  [49] xfun_0.62               mgcv_1.9-4              withr_3.0.3             fastmap_1.2.0           GGally_2.5.0            openssl_2.4.2          
    ##  [55] digest_0.6.39           timechange_0.4.0        R6_2.6.1                mime_0.13               textshaping_1.0.5       lpSolve_5.6.23         
    ##  [61] jpeg_0.1-12             tidyr_1.3.2             generics_0.1.4          fontLiberation_0.1.0    recipes_1.4.0           FNN_1.1.4.1            
    ##  [67] class_7.3-23            httr_1.4.9              htmlwidgets_1.6.4       ggstats_0.14.0          pkgconfig_2.0.3         gtable_0.3.6           
    ##  [73] timeDate_4052.112       S7_0.2.2                htmltools_0.5.9         fontBitstreamVera_0.1.1 sysfonts_0.8.9          png_0.1-9              
    ##  [79] gower_1.0.2             knitr_1.52              rstudioapi_0.19.0       reshape2_1.4.5          uuid_1.2-2              nlme_3.1-169           
    ##  [85] curl_8.1.0              showtextdb_3.0          proxy_0.4-29            stringr_1.6.0           pillar_1.11.1           ingredients_2.3.0      
    ##  [91] vctrs_0.7.3             promises_1.5.0          xtable_1.8-8            yardstick_1.5.0         evaluate_1.0.5          cli_3.6.6              
    ##  [97] compiler_4.6.1          rlang_1.3.0             future.apply_1.21.0     labeling_0.4.3          plyr_1.8.9              stringi_1.8.9          
    ## [103] viridisLite_0.4.3       glmnet_5.2              fontquiver_0.2.1        Matrix_1.7-5            future_1.83.0           shiny_1.14.0           
    ## [109] kernlab_0.9-33          sampling_2.11           officer_0.7.9
