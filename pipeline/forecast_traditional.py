import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:
    ExponentialSmoothing = None


DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")


class ForecastTraditionalPredictor:
    """
    Traditional forecasting models on local Delta Lake.
    Uses one prediction table and one metrics table with columns per model.
    """

    def __init__(
        self,
        app_name: str,
        db_name: str,
        warehouse_path: str = DEFAULT_WAREHOUSE,
        temp_dir: Path | None = None,
    ) -> None:
        self.db_name = db_name
        self.warehouse_path = Path(warehouse_path)
        self.warehouse_path.joinpath(db_name).mkdir(parents=True, exist_ok=True)

        self.id_column = "product_id"
        self.timestamp_column = "order_date"
        self.target_column = "sales"

        self.train_table = "order_details_byitem_wtattr"
        self.forecast_ip_table = "order_byitem_forecastip"
        self.forecast_test_table = "order_byitem_forecasttest"

        self.prediction_table = "order_byitem_forecastpred_traditional"
        self.eval_table = "order_byitem_forecasteval_traditional"
        self.metrics_table = "order_byitem_forecastmetrics_traditional"

        active_session = SparkSession.getActiveSession()
        if active_session is not None:
            active_session.stop()

        builder = (
            SparkSession.builder.appName(app_name)
            .master("local[8]")
            .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        )
        if temp_dir:
            builder = builder.config("spark.local.dir", str(temp_dir))
        self.spark = builder.getOrCreate()

    def _table_path(self, table_name: str) -> str:
        return str(self.warehouse_path / self.db_name / table_name.lower())

    def table(self, table_name: str) -> DataFrame:
        return self.spark.read.format("delta").load(self._table_path(table_name))

    def _write(self, df: DataFrame, table_name: str) -> None:
        df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
            self._table_path(table_name)
        )

    def _clear_output_tables(self) -> None:
        for table_name in [self.prediction_table, self.eval_table, self.metrics_table]:
            p = Path(self._table_path(table_name))
            if p.exists():
                shutil.rmtree(p)
                print(f"Cleared table: {table_name}")

    @staticmethod
    def _moving_average(values: np.ndarray, window: int = 30) -> float:
        # Point forecast from trailing window mean.
        if len(values) == 0:
            return 0.0
        tail = values[-window:] if len(values) >= window else values
        return float(np.mean(tail))

    @staticmethod
    def _recursive_ma(values: np.ndarray, horizon: int, window: int = 30) -> np.ndarray:
        # Multi-step forecast that recursively appends each predicted value.
        series = list(values.astype(float))
        preds: list[float] = []
        for _ in range(horizon):
            tail = series[-window:] if len(series) >= window else series
            pred = float(np.mean(tail)) if len(tail) > 0 else 0.0
            pred = max(0.0, pred)
            preds.append(pred)
            series.append(pred)
        return np.array(preds, dtype=float)

    @staticmethod
    def _trend_fallback(values: np.ndarray, horizon: int) -> np.ndarray:
        # Lightweight fallback used when smoothing models cannot be fitted.
        if len(values) == 0:
            return np.zeros(horizon, dtype=float)
        if len(values) == 1:
            return np.full(horizon, max(0.0, float(values[-1])), dtype=float)
        last_val = float(values[-1])
        diffs = np.diff(values)
        trend = float(np.mean(diffs[-min(30, len(diffs)):])) if len(diffs) > 0 else 0.0
        preds = np.array([max(0.0, last_val + trend * (i + 1)) for i in range(horizon)], dtype=float)
        return preds

    def _holt_forecast(self, values: np.ndarray, horizon: int) -> np.ndarray:
        values = values.astype(float)
        if horizon <= 0:
            return np.array([], dtype=float)
        if ExponentialSmoothing is None or len(values) < 10:
            return self._trend_fallback(values, horizon)
        try:
            model = ExponentialSmoothing(values, trend="add", seasonal=None, damped_trend=False)
            fit = model.fit(optimized=True)
            preds = np.asarray(fit.forecast(horizon), dtype=float)
            return np.maximum(preds, 0.0)
        except Exception:
            return self._trend_fallback(values, horizon)

    def _holt_winters_forecast(
        self, values: np.ndarray, horizon: int, seasonal_period: int = 7
    ) -> np.ndarray:
        values = values.astype(float)
        if horizon <= 0:
            return np.array([], dtype=float)
        min_obs = seasonal_period * 2
        if ExponentialSmoothing is None or len(values) < min_obs:
            # If seasonality fit is not possible, reuse recent seasonal pattern when available.
            if len(values) >= seasonal_period:
                pattern = values[-seasonal_period:]
                return np.array([max(0.0, float(pattern[i % seasonal_period])) for i in range(horizon)])
            return self._trend_fallback(values, horizon)

        try:
            model = ExponentialSmoothing(
                values,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_period,
                damped_trend=False,
            )
            fit = model.fit(optimized=True)
            preds = np.asarray(fit.forecast(horizon), dtype=float)
            return np.maximum(preds, 0.0)
        except Exception:
            return self._holt_forecast(values, horizon)

    def _predict_one_product(self, train_pdf: pd.DataFrame, future_pdf: pd.DataFrame) -> pd.DataFrame:
        train_pdf = train_pdf.sort_values(self.timestamp_column).copy()
        future_pdf = future_pdf.sort_values(self.timestamp_column).copy()
        if train_pdf.empty or future_pdf.empty:
            return pd.DataFrame()

        y = pd.to_numeric(train_pdf[self.target_column], errors="coerce").dropna().values.astype(float)
        horizon = len(future_pdf)
        if horizon == 0:
            return pd.DataFrame()

        ma30_val = self._moving_average(y, 30)
        ma30 = np.full(horizon, max(0.0, ma30_val), dtype=float)
        mar30 = self._recursive_ma(y, horizon, 30)
        holt = self._holt_forecast(y, horizon)
        holt_w = self._holt_winters_forecast(y, horizon, seasonal_period=7)

        out = future_pdf.copy()
        out["ma30"] = ma30
        out["mar30"] = mar30
        out["holt"] = holt
        out["holt_w"] = holt_w
        return out

    def _predict_batch(self, batch_id: int) -> pd.DataFrame:
        future_pdf = (
            self.table(self.forecast_ip_table)
            .where(F.col("batch_id") == batch_id)
            .select(self.id_column, self.timestamp_column, "product_name", "batch_id")
            .toPandas()
        )
        if future_pdf.empty:
            return pd.DataFrame()

        item_ids = future_pdf[self.id_column].dropna().unique().tolist()
        train_pdf = (
            self.table(self.train_table)
            .where(F.col(self.id_column).isin(item_ids))
            .select(self.id_column, self.timestamp_column, self.target_column)
            .toPandas()
        )
        if train_pdf.empty:
            return pd.DataFrame()

        train_pdf[self.timestamp_column] = pd.to_datetime(train_pdf[self.timestamp_column])
        future_pdf[self.timestamp_column] = pd.to_datetime(future_pdf[self.timestamp_column])
        train_pdf[self.target_column] = pd.to_numeric(train_pdf[self.target_column], errors="coerce")
        train_pdf = train_pdf.dropna(subset=[self.id_column, self.timestamp_column, self.target_column])

        train_pdf = (
            train_pdf.groupby([self.id_column, self.timestamp_column], as_index=False)[self.target_column]
            .sum()
            .sort_values([self.id_column, self.timestamp_column])
        )
        future_pdf = (
            future_pdf.sort_values([self.id_column, self.timestamp_column])
            .drop_duplicates(subset=[self.id_column, self.timestamp_column], keep="first")
        )
        if train_pdf.empty or future_pdf.empty:
            return pd.DataFrame()

        rows = []
        for product_id, future_g in future_pdf.groupby(self.id_column):
            train_g = train_pdf[train_pdf[self.id_column] == product_id]
            pred_g = self._predict_one_product(train_g, future_g)
            if not pred_g.empty:
                rows.append(pred_g)

        if not rows:
            return pd.DataFrame()

        out = pd.concat(rows, ignore_index=True)
        out[self.target_column] = 0.0
        return out[
            [
                self.timestamp_column,
                self.id_column,
                "product_name",
                self.target_column,
                "batch_id",
                "ma30",
                "mar30",
                "holt",
                "holt_w",
            ]
        ]

    def _build_eval_and_metrics(self, pred_spark: DataFrame) -> None:
        # Persist point-wise evaluation rows first, then aggregate per item/batch.
        actuals = self.table(self.forecast_test_table).select(
            self.id_column,
            self.timestamp_column,
            "batch_id",
            F.col(self.target_column).alias("actual_sales"),
        )
        eval_df = (
            pred_spark.alias("p")
            .join(
                actuals.alias("a"),
                (F.col(f"p.{self.id_column}") == F.col(f"a.{self.id_column}"))
                & (F.col(f"p.{self.timestamp_column}") == F.col(f"a.{self.timestamp_column}"))
                & (F.col("p.batch_id") == F.col("a.batch_id")),
                "left",
            )
            .select(
                "p.*",
                F.coalesce(F.col("a.actual_sales"), F.lit(0.0)).cast("double").alias("actual_sales"),
            )
        )
        self._write(eval_df, self.eval_table)

        actual = F.coalesce(F.col("actual_sales"), F.lit(0.0))
        ma30_err = F.coalesce(F.col("ma30"), F.lit(0.0)) - actual
        mar30_err = F.coalesce(F.col("mar30"), F.lit(0.0)) - actual
        holt_err = F.coalesce(F.col("holt"), F.lit(0.0)) - actual
        holt_w_err = F.coalesce(F.col("holt_w"), F.lit(0.0)) - actual

        smape_den = (F.abs(actual) + F.abs(F.coalesce(F.col("holt_w"), F.lit(0.0)))) / 2.0
        holt_w_smape_expr = F.when(smape_den == 0, F.lit(0.0)).otherwise((F.abs(holt_w_err) / smape_den) * 100.0)

        lag_w = Window.partitionBy(self.id_column, "batch_id").orderBy(self.timestamp_column)
        # Naive lag-1 baseline is used for MASE denominator.
        eval_with_lag = eval_df.withColumn("prev_actual", F.lag("actual_sales", 1).over(lag_w))
        naive_err = F.when(F.col("prev_actual").isNotNull(), F.abs(F.col("actual_sales") - F.col("prev_actual")))

        metrics_df = (
            eval_with_lag.groupBy(self.id_column, "batch_id")
            .agg(
                F.first("product_name", ignorenulls=True).alias("product_name"),
                F.avg(F.abs(ma30_err)).alias("ma30_mae"),
                F.sqrt(F.avg(F.pow(ma30_err, F.lit(2)))).alias("ma30_rmse"),
                F.avg(F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(ma30_err) / actual) * 100.0)).alias("ma30_mape"),
                F.avg(F.abs(mar30_err)).alias("mar30_mae"),
                F.sqrt(F.avg(F.pow(mar30_err, F.lit(2)))).alias("mar30_rmse"),
                F.avg(F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(mar30_err) / actual) * 100.0)).alias("mar30_mape"),
                F.avg(F.abs(holt_err)).alias("holt_mae"),
                F.sqrt(F.avg(F.pow(holt_err, F.lit(2)))).alias("holt_rmse"),
                F.avg(F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(holt_err) / actual) * 100.0)).alias("holt_mape"),
                F.avg(F.abs(holt_w_err)).alias("holt_w_mae"),
                F.sqrt(F.avg(F.pow(holt_w_err, F.lit(2)))).alias("holt_w_rmse"),
                F.avg(F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(holt_w_err) / actual) * 100.0)).alias("holt_w_mape"),
                F.avg(holt_w_smape_expr).alias("holt_w_smape"),
                F.avg(F.abs(holt_w_err)).alias("holt_w_mae_component"),
                F.avg(naive_err).alias("mae_naive"),
                F.count(F.lit(1)).alias("n"),
            )
            .withColumn(
                "holt_w_mase",
                F.when(
                    (F.col("mae_naive").isNull()) | (F.col("mae_naive") <= 0.0001),
                    F.lit(None).cast("double"),
                ).otherwise(F.col("holt_w_mae_component") / F.col("mae_naive")),
            )
            .drop("holt_w_mae_component", "mae_naive")
            .select(
                F.col(self.id_column).cast("string").alias(self.id_column),
                F.col("product_name").cast("string").alias("product_name"),
                F.col("batch_id").cast("long").alias("batch_id"),
                "ma30_mae", "ma30_rmse", "ma30_mape",
                "mar30_mae", "mar30_rmse", "mar30_mape",
                "holt_mae", "holt_rmse", "holt_mape",
                "holt_w_mae", "holt_w_rmse", "holt_w_mape",
                "holt_w_smape", "holt_w_mase",
                F.col("n").cast("long").alias("n"),
            )
        )
        self._write(metrics_df, self.metrics_table)

    def run(self, batch_id: int | None = None) -> None:
        self._clear_output_tables()
        overall_start = time.perf_counter()

        if batch_id is None:
            batch_ids = [
                int(r["batch_id"])
                for r in self.table(self.forecast_ip_table)
                .select("batch_id")
                .where(F.col("batch_id").isNotNull())
                .distinct()
                .orderBy("batch_id")
                .collect()
            ]
        else:
            batch_ids = [batch_id]

        batch_ids = sorted(batch_ids)
        total_batches = len(batch_ids)
        if total_batches == 0:
            raise RuntimeError("No batch IDs found to process.")

        print("=" * 80)
        print(f"Traditional run started at : {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total batches to process: {total_batches}")
        print("=" * 80)

        out = []
        for i, bid in enumerate(batch_ids, start=1):
            batch_start = time.perf_counter()
            print(f"[{i}/{total_batches}] Batch {bid} started")
            pred_pdf = self._predict_batch(bid)
            if not pred_pdf.empty:
                out.append(pred_pdf)
                rows = len(pred_pdf)
            else:
                rows = 0
            batch_elapsed = time.perf_counter() - batch_start
            print(f"[{i}/{total_batches}] Batch {bid} done in {batch_elapsed:.2f}s (rows={rows:,})")

        if not out:
            raise RuntimeError("No traditional-model predictions generated.")

        pred_spark = self.spark.createDataFrame(pd.concat(out, ignore_index=True)).select(
            F.col(self.timestamp_column).cast("date").alias(self.timestamp_column),
            F.col(self.id_column).cast("string").alias(self.id_column),
            F.col("product_name").cast("string").alias("product_name"),
            F.col(self.target_column).cast("double").alias(self.target_column),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("ma30").cast("double").alias("ma30"),
            F.col("mar30").cast("double").alias("mar30"),
            F.col("holt").cast("double").alias("holt"),
            F.col("holt_w").cast("double").alias("holt_w"),
        )
        self._write(pred_spark, self.prediction_table)
        self._build_eval_and_metrics(pred_spark)

        total_elapsed = time.perf_counter() - overall_start
        print("=" * 80)
        print(f"Traditional run completed in {total_elapsed:.2f}s ({total_elapsed/60:.2f} min)")
        print("=" * 80)

    def stop(self) -> None:
        self.spark.stop()


if __name__ == "__main__":
    predictor = None
    try:
        parser = argparse.ArgumentParser(
            description="Run traditional forecasting models on local Delta tables"
        )
        parser.add_argument("--warehouse", default=DEFAULT_WAREHOUSE)
        parser.add_argument("--batch-id", type=int, default=None)
        args = parser.parse_args()

        predictor = ForecastTraditionalPredictor(
            app_name="TRADITIONAL_FORECASTING_PIPELINE",
            db_name="stage",
            warehouse_path=args.warehouse,
            temp_dir=Path("/tmp/spark-delta-tmp"),
        )
        predictor.run(batch_id=args.batch_id)
    finally:
        if predictor is not None:
            predictor.stop()
