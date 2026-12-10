import argparse
from pathlib import Path
import shutil
import time
import torch
import torch.cuda

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

import xgboost as xgb



DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")


class ForecastXGBPredictor:
    """
    Local Delta Lake XGBoost forecasting pipeline.
    Mirrors forecast_chronos.py workflow:
      1) read train + forecast input tables
      2) generate predictions
      3) write prediction table
      4) join with actuals and write eval table
      5) compute/write metrics table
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

        self.prediction_table = "order_byitem_forecastpred_xgb"
        self.eval_table = "order_byitem_forecasteval_xgb"
        self.metrics_table = "order_byitem_forecastmetrics_xgb"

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
            # Arrow can crash in WSL2/Netty-restricted setups; use safe fallback path.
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
        """Always start with fresh XGB output tables for each run."""
        for table_name in [
            self.prediction_table,
            self.eval_table,
            self.metrics_table,
        ]:
            path = Path(self._table_path(table_name))
            if path.exists():
                shutil.rmtree(path)
                print(f"Cleared table: {table_name}")

    def _fallback_mean_predictions(
        self, train_pdf: pd.DataFrame, future_pdf: pd.DataFrame
    ) -> pd.DataFrame:
        # Safe fallback keeps pipeline running when model fit is not feasible.
        mean_val = (
            float(train_pdf[self.target_column].mean())
            if not train_pdf.empty
            else 0.0
        )
        out = future_pdf.copy()
        out["prediction"] = mean_val
        return out

    def _predict_one_product(
        self,
        product_id: str,
        train_pdf: pd.DataFrame,
        future_pdf: pd.DataFrame,
    ) -> pd.DataFrame:
        train_pdf = train_pdf.sort_values(self.timestamp_column).copy()
        future_pdf = future_pdf.sort_values(self.timestamp_column).copy()

        if train_pdf.empty or future_pdf.empty:
            return pd.DataFrame()

        if xgb is None or len(train_pdf) < 20:
            reason = "xgboost_not_available" if xgb is None else f"insufficient_train_rows:{len(train_pdf)}"
            print(f"    [skip-fit] product={product_id} reason={reason} -> fallback_mean")
            return self._fallback_mean_predictions(train_pdf, future_pdf)

        target = train_pdf[self.target_column].astype(float).copy()
        # Build autoregressive features from recent sales history.
        train_pdf["lag_1"] = target.shift(1)
        train_pdf["lag_2"] = target.shift(2)
        train_pdf["lag_3"] = target.shift(3)
        train_pdf["lag_7"] = target.shift(7)
        train_pdf["rolling_mean_7"] = target.rolling(7, min_periods=1).mean()
        train_pdf["rolling_std_7"] = target.rolling(7, min_periods=1).std().fillna(0.0)

        feature_cols = [
            "dow",
            "month",
            "dom",
            "is_weekend",
            "is_month_start",
            "is_month_end",
            "is_holiday",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_7",
            "rolling_mean_7",
            "rolling_std_7",
        ]

        train_fit = train_pdf.dropna(subset=feature_cols + [self.target_column]).copy()
        if len(train_fit) < 10:
            print(
                f"    [skip-fit] product={product_id} "
                f"reason=insufficient_train_fit_rows:{len(train_fit)} -> fallback_mean"
            )
            return self._fallback_mean_predictions(train_pdf, future_pdf)

        model = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
            verbosity=0,
            device="cuda",        
            tree_method="hist",
        )
        fit_start = time.perf_counter()
        print(
            f"    [fit] product={product_id} "
            f"train_rows={len(train_fit):,} horizon={len(future_pdf):,} started"
        )
        model.fit(train_fit[feature_cols].values, train_fit[self.target_column].values)
        fit_elapsed = time.perf_counter() - fit_start
        print(f"    [fit] product={product_id} completed in {fit_elapsed:.2f}s")
        print("XGB params:", model.get_xgb_params())

        history = list(target.tail(30).values)
        preds = []
        # Recursive inference: each predicted point is fed back as future lag input.
        for _, row in future_pdf.iterrows():
            lag_1 = history[-1] if len(history) >= 1 else float(target.iloc[-1])
            lag_2 = history[-2] if len(history) >= 2 else lag_1
            lag_3 = history[-3] if len(history) >= 3 else lag_1
            lag_7 = history[-7] if len(history) >= 7 else lag_1
            rolling = history[-7:] if len(history) >= 7 else history
            rolling_mean_7 = float(np.mean(rolling)) if rolling else lag_1
            rolling_std_7 = float(np.std(rolling)) if rolling else 0.0

            x_row = np.array(
                [
                    [
                        int(row["dow"]),
                        int(row["month"]),
                        int(row["dom"]),
                        int(row["is_weekend"]),
                        int(row["is_month_start"]),
                        int(row["is_month_end"]),
                        int(row["is_holiday"]),
                        float(lag_1),
                        float(lag_2),
                        float(lag_3),
                        float(lag_7),
                        float(rolling_mean_7),
                        float(rolling_std_7),
                    ]
                ]
            )

            pred = float(model.predict(x_row)[0])
            pred = max(0.0, pred)
            preds.append(pred)
            history.append(pred)

        out = future_pdf.copy()
        out["prediction"] = preds
        return out

    def _predict_batch(self, batch_id: int) -> pd.DataFrame:
        # Batch-level processing keeps memory bounded when many items are present.
        future_spark = (
            self.table(self.forecast_ip_table)
            .where(F.col("batch_id") == batch_id)
            .select(
                self.id_column,
                self.timestamp_column,
                "product_name",
                "batch_id",
                "dow",
                "month",
                "dom",
                "is_weekend",
                "is_month_start",
                "is_month_end",
                "is_holiday",
            )
        )
        future_pdf = future_spark.toPandas()
        if future_pdf.empty:
            return pd.DataFrame()

        item_ids = future_pdf[self.id_column].dropna().unique().tolist()
        train_pdf = (
            self.table(self.train_table)
            .where(F.col(self.id_column).isin(item_ids))
            .select(
                self.id_column,
                self.timestamp_column,
                self.target_column,
                "dow",
                "month",
                "dom",
                "is_weekend",
                "is_month_start",
                "is_month_end",
                "is_holiday",
            )
            .toPandas()
        )
        if train_pdf.empty:
            return pd.DataFrame()

        train_pdf[self.timestamp_column] = pd.to_datetime(train_pdf[self.timestamp_column])
        future_pdf[self.timestamp_column] = pd.to_datetime(future_pdf[self.timestamp_column])
        train_pdf[self.target_column] = pd.to_numeric(train_pdf[self.target_column], errors="coerce")
        train_pdf = train_pdf.dropna(subset=[self.id_column, self.timestamp_column, self.target_column])
        if train_pdf.empty:
            return pd.DataFrame()

        rows = []
        for product_id, future_g in future_pdf.groupby(self.id_column):
            train_g = train_pdf[train_pdf[self.id_column] == product_id]
            pred_g = self._predict_one_product(str(product_id), train_g, future_g)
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
                "prediction",
            ]
        ]

    def _build_evaluation_tables(self, pred_spark: DataFrame) -> None:
        # Reuse the same eval/metrics schema shape as other model pipelines.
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
                F.col(f"p.{self.timestamp_column}").alias(self.timestamp_column),
                F.col(f"p.{self.id_column}").alias(self.id_column),
                F.col("p.product_name").alias("product_name"),
                F.col("p.batch_id").alias("batch_id"),
                F.col("p.prediction").alias("prediction"),
                F.coalesce(F.col("a.actual_sales"), F.lit(0.0)).cast("double").alias("actual_sales"),
            )
        )
        self._write(eval_df, self.eval_table)

        actual = F.coalesce(F.col("actual_sales"), F.lit(0.0))
        pred = F.coalesce(F.col("prediction"), F.lit(0.0))
        err = pred - actual

        metrics_df = (
            eval_df.groupBy(self.id_column, "batch_id")
            .agg(
                F.first("product_name", ignorenulls=True).alias("product_name"),
                F.avg(F.abs(err)).alias("mae"),
                F.sqrt(F.avg(F.pow(err, F.lit(2)))).alias("rmse"),
                F.avg(
                    F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(err) / actual) * 100.0)
                ).alias("mape"),
                F.count(F.lit(1)).alias("n"),
            )
            .select(
                F.col(self.id_column).cast("string").alias(self.id_column),
                F.col("product_name").cast("string").alias("product_name"),
                F.col("batch_id").cast("long").alias("batch_id"),
                F.col("mae").cast("double").alias("mae"),
                F.col("rmse").cast("double").alias("rmse"),
                F.col("mape").cast("double").alias("mape"),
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
        print(f"XGB run started at : {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total batches to process: {total_batches}")
        print("=" * 80)

        all_pred = []
        processed = 0
        for idx, bid in enumerate(batch_ids, start=1):
            batch_start = time.perf_counter()
            print(f"[{idx}/{total_batches}] Batch {bid} started at {time.strftime('%Y-%m-%d %H:%M:%S')}")
            pred_pdf = self._predict_batch(bid)
            if not pred_pdf.empty:
                all_pred.append(pred_pdf)
                row_count = len(pred_pdf)
            else:
                row_count = 0

            processed += 1
            batch_elapsed = time.perf_counter() - batch_start
            elapsed_total = time.perf_counter() - overall_start
            avg_per_batch = elapsed_total / processed if processed else 0.0
            remaining_batches = total_batches - processed
            eta_seconds = avg_per_batch * remaining_batches
            print(
                f"[{idx}/{total_batches}] Batch {bid} done in {batch_elapsed:.2f}s "
                f"(rows={row_count:,}, ETA={eta_seconds/60:.1f} min)"
            )

        if not all_pred:
            raise RuntimeError("No XGBoost predictions generated.")

        pred_spark = self.spark.createDataFrame(pd.concat(all_pred, ignore_index=True)).select(
            F.col(self.timestamp_column).cast("date").alias(self.timestamp_column),
            F.col(self.id_column).cast("string").alias(self.id_column),
            F.col("product_name").cast("string").alias("product_name"),
            F.col(self.target_column).cast("double").alias(self.target_column),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("prediction").cast("double").alias("prediction"),
        )

        self._write(pred_spark, self.prediction_table)
        self._build_evaluation_tables(pred_spark)

        total_elapsed = time.perf_counter() - overall_start
        print("=" * 80)
        print(f"XGB run completed in {total_elapsed:.2f}s ({total_elapsed/60:.2f} min)")
        print("=" * 80)

    def stop(self) -> None:
        self.spark.stop()


if __name__ == "__main__":
    predictor = None
    try:
        parser = argparse.ArgumentParser(
            description="Run XGBoost forecasting on local Delta tables"
        )
        parser.add_argument("--warehouse", default=DEFAULT_WAREHOUSE)
        parser.add_argument("--batch-id", type=int, default=None)
        args = parser.parse_args()

        predictor = ForecastXGBPredictor(
            app_name="XGB_FORECASTING_PIPELINE",
            db_name="stage",
            warehouse_path=args.warehouse,
            temp_dir=Path("/tmp/spark-delta-tmp"),
        )
        predictor.run(batch_id=args.batch_id)
    finally:
        if predictor is not None:
            predictor.stop()
