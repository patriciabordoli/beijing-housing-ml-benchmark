# Data

The analysis uses a 7,455-row subset of 2017 second-hand housing transactions in Beijing, taken from the public Kaggle dataset [Housing price in Beijing](https://www.kaggle.com/datasets/ruiqurm/lianjia) (Lianjia listings). The data is not stored in this repository.

## How to get it

1. Download the dataset from Kaggle (a free account is needed).
2. Keep the 19 columns listed below and the 2017 transactions.
3. Save the file as `data/mercado_beijing_2017.csv`.

## File

| | |
| --- | --- |
| File | `mercado_beijing_2017.csv` |
| Rows | 7,455 |
| Columns | 19 |
| Target | `totalPrice` |
| Missing values | `buildingType` only (316 rows), imputed in the analysis |

## Columns

| Column | Type | Description | Range in this file |
| --- | --- | --- | --- |
| `Lng` | numeric | Longitude (BD09 coordinates) | 116.07 – 116.73 |
| `Lat` | numeric | Latitude (BD09 coordinates) | 39.63 – 40.25 |
| `DOM` | integer | Days on market | 1 – 1,352 |
| `followers` | integer | People following the listing | 0 – 580 |
| `square` | numeric | Floor area, m² | 6.9 – 922.7 |
| `livingRoom` | integer | Number of bedrooms | 0 – 7 |
| `drawingRoom` | integer | Number of living rooms | 0 – 3 |
| `kitchen` | integer | Number of kitchens | 0 – 4 |
| `bathRoom` | integer | Number of bathrooms | 0 – 6 |
| `floor` | integer | Floors in the building | 1 – 42 |
| `buildingType` | categorical | 1 tower, 2 bungalow, 3 plate and tower, 4 plate | 1 – 4 |
| `renovationCondition` | categorical | 1 other, 2 rough, 3 simplicity, 4 hardcover | 1 – 4 |
| `buildingStructure` | categorical | 1 unknown, 2 mixed, 3 brick and wood, 4 brick and concrete, 5 steel, 6 steel and concrete | 1 – 6 |
| `ladderRatio` | numeric | Elevators per resident on the floor | 0.02 – 10 |
| `elevator` | binary | 1 has an elevator | 0 / 1 |
| `fiveYearsProperty` | binary | 1 owner has held the property for under five years | 0 / 1 |
| `subway` | binary | 1 near a subway station | 0 / 1 |
| `price` | numeric | Price per m², CNY | 2 – 156,250 |
| `totalPrice` | numeric | **Target.** Total price, in units of 10,000 CNY | 0.1 – 4,650 |

`totalPrice` ≈ `price` × `square` / 10,000. Because both `price` and `square` are predictors, models can rebuild the target almost exactly; see the leakage note in the main README.
