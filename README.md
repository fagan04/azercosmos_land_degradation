# Land Degradation Classification from ΔNDVI

Classifies per-pixel NDVI change (ΔNDVI) between two years as degraded, stable, or recovered, using threshold labels and a scikit-learn decision tree.

<!-- TODO: one line of context, e.g. "Developed during <internship/project> with Azercosmos." -->

## What it does

1. Reads up to 50,000 rows of `(x, y, ΔNDVI)` pixel data from a CSV of NDVI change between two years.
2. Labels each pixel by threshold:
   - ΔNDVI < −0.1 → **Degraded**
   - ΔNDVI > 0.1 → **Recovered**
   - otherwise → **Stable**
3. Trains a `DecisionTreeClassifier` (max depth 3) on an 80/20 train/test split and prints a classification report.
4. Writes each pixel's label and prediction (also as −1/0/1) to a CSV for mapping.

## Outputs in this repository

| File | Period |
|---|---|
| `deltaNDVI_2022_2023_with_predictions.csv` | 2022 → 2023 |
| `deltaNDVI_2017_2023_with_predictions.csv` | 2017 → 2023 |

Columns: `x, y, deltaNDVI, label, prediction, prediction_num`.

## Tech stack

Python, pandas, scikit-learn.

## Run

The input ΔNDVI files (`change2022_2023.csv`, `change2017_2023.csv`: three columns x, y, ΔNDVI, no header) are not included in this repository.

```bash
pip install pandas scikit-learn
python model.py      # reads change2022_2023.csv and writes deltaNDVI_2022_2023_with_predictions.csv
```

To process the 2017–2023 period, switch to the commented-out `read_csv` line in `model.py` and change the output filename.
