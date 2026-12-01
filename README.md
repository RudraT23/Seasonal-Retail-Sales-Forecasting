# RetailPulse Spatial

RetailPulse Spatial is a Streamlit command center for Rossmann multi-horizon retail demand forecasting. It combines store-day sales history, calendar and promotion signals, seasonal decomposition, a 42-day model benchmark, and a recursive per-store scenario simulator.

The project uses the Rossmann training period from **2013-01-01 through 2015-07-31**. Forecast evaluation is a strict, chronological 42-day holdout from **2015-06-20 through 2015-07-31**. Dashboard values are historical model results and exploratory scenarios, not live forecasts.

## Setup

Use Python 3.13 or newer, then install the project dependencies into the virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The saved estimator was trained with scikit-learn 1.9.0; the pinned version in `requirements.txt` keeps its joblib artifact compatible.

Ensure the Rossmann source files `data/train.csv` and `data/store.csv` are present. Run notebook Modules 1–5 in order to create the cleaned data, evaluation forecasts, and `models/best_forecaster.pkl`. Then launch the dashboard from the project root:

```powershell
streamlit run app.py
```

## Dashboard

The **RetailPulse Spatial** interface uses a dark, layered glass visual system and provides three interactive views:

1. **Seasonal & Segment Intelligence** — date-filterable network sales with promotion/holiday markers and StoreType/Assortment demand-lift comparisons.
2. **42-Day Model Benchmark & Residuals** — actual-versus-forecast model selection, the evaluation leaderboard, and residual diagnostics for the winning model.
3. **Store-Level What-If Simulator** — store metadata, configurable promotion/holiday scenarios, and recursive forecasts for a 7–28 day horizon. The store model was trained on active store-days; operating weekdays are inferred from recent history and inferred closed days are shown as zero sales.

## Seven-module project structure

1. **Retail Sales Dataset Collection** — load Rossmann `train.csv` and enrich it with store metadata.
2. **Sales Data Preprocessing** — remove exact duplicates, normalize holiday signals, impute competition distance, and create active-day and daily aggregate datasets.
3. **Product and Seasonal Analysis** — additive weekly decomposition, month/weekday patterns, and promotion/holiday lifts by store segment.
4. **Feature Engineering** — leak-free store/day lags, shifted rolling statistics, calendar cycles, and categorical encodings.
5. **Forecasting Model Development** — compare SARIMA, Prophet, Random Forest, and Gradient Boosting on a chronological six-week holdout; train a separate store-level gradient-boosting model.
6. **Forecast Evaluation and Comparison** — compare MAE, RMSE, WAPE, Open-Day MAPE, and R², with forecast and residual plots.
7. **Retail Sales Forecasting Dashboard** — explore seasonal intelligence, the benchmark, and per-store scenarios in Streamlit.

## 42-day holdout benchmark

The daily models are ranked below by WAPE, then MAE. Open-Day MAPE ignores days with zero actual sales.

| Model | MAE | RMSE | WAPE | Open-Day MAPE | R² |
|---|---:|---:|---:|---:|---:|
| GradientBoosting | 428,966.40 | 593,331.32 | 6.41% | 14.13% | 0.9618 |
| Prophet | 443,612.03 | 643,768.89 | 6.63% | 15.93% | 0.9550 |
| SARIMA | 485,002.22 | 611,495.38 | 7.25% | 19.08% | 0.9594 |
| RandomForest | 736,297.90 | 980,360.29 | 11.00% | 10.05% | 0.8957 |

GradientBoosting is the champion by WAPE and MAE. Active-store average sales are about 38.8% higher on promotion days in this dataset; this descriptive association is not a causal estimate.

## Generated artifacts

- `data/cleaned_store_sales.parquet` — active store-day rows used by the store-level simulator.
- `data/daily_agg_sales.csv` — continuous network-level daily series.
- `data/featured_store_sales.parquet` — leak-free engineered store-day features.
- `data/test_forecasts.csv` and `data/model_evaluation_summary.csv` — holdout predictions and metrics.
- `models/best_forecaster.pkl` — selected daily champion and store-level gradient-boosting model bundle.

The notebook, `app.py`, data artifacts, and model artifact should be kept together at the project root so the relative data layout remains valid.
