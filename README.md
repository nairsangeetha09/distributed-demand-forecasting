# Distributed Demand Forecasting with PySpark and Delta Lake

Independent academic project for AMOD 5410. I built a PySpark and Delta Lake pipeline to forecast daily retail sales across 17 product category–subcategory groups and compare six forecasting methods on a 31-day holdout.

## Data and evaluation

The local input contains 9,800 transaction rows and 1,861 distinct product IDs across Furniture, Office Supplies, and Technology. I grouped products by category and subcategory, summed daily sales, and filled missing dates with zeros. The data comes from [R. Sahoo’s Superstore Sales Dataset on Kaggle](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting).

| Window | Dates |
| --- | --- |
| Training | January 1, 2015 to November 30, 2018 |
| Holdout | December 1–31, 2018 |

The pipeline compares two moving-average methods (MA30 and MAR30), Holt, Holt–Winters, XGBoost, and Chronos-2. It consolidates predictions and error metrics into Delta tables for analysis in Jupyter and optional export to PostgreSQL. The [academic report](docs/distributed-demand-forecasting-report.md) discusses the model comparisons and includes dashboard examples.

## Project layout

| Path | Contents |
| --- | --- |
| [`pipeline/`](pipeline/) | CSV ingestion, preprocessing, forecasting, evaluation, and PostgreSQL export |
| [`notebooks/`](notebooks/) | Analysis notebook with metric comparisons and forecast plots |
| [`docs/`](docs/) | Academic project report |
| `data/item_sales_data.csv` | Local CSV input |
| `artifacts/delta_warehouse/` | Local Delta tables, including intermediate and final results |
| [`requirements.txt`](requirements.txt), [`docker-compose.yml`](docker-compose.yml) | Python dependencies and optional local PostgreSQL service |

## Run the pipeline

Use Python 3.11 and Java on Linux or WSL2 with Ubuntu. The pinned dependencies reflect the project's Linux environment. The first run may download Spark packages and the Chronos model. Run the commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline/run_full_pipeline.py --device cpu --skip-export
```

Use `--device cuda` for a CUDA-enabled environment. The run rebuilds local Delta tables. If the input CSV is missing, obtain the Kaggle data and place it at `data/item_sales_data.csv`. The ingestion script expects order and ship dates in `dd/MM/yyyy` or `yyyy-MM-dd`, and uses underscore-separated headers such as `ORDER_DATE` and `SUB_CATEGORY`. Rename space- or hyphen-separated headers to match before running.

Open [`notebooks/forecast_analysis.ipynb`](notebooks/forecast_analysis.ipynb) using the same Python environment to inspect the consolidated outputs.

### Optional PostgreSQL export

Start the local service and export the two consolidated tables.

```bash
docker compose up -d
python pipeline/export_deltalake_to_postgres.py \
  --pg-database metastore --pg-user hive --pg-password hive
```

The exporter creates `forecast_schema.order_byitem_forecasteval_cat` and `forecast_schema.order_byitem_forecastmetrics_cat`. These tables can serve as Superset datasets.
