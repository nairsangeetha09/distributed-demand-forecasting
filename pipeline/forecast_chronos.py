import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
#from chronos import BaseChronosPipeline
from chronos import BaseChronosPipeline, Chronos2Pipeline
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")


class ForecastPredictor:
    def __init__(
        self,
        app_name: str,
        db_name: str,
        warehouse_path: str = DEFAULT_WAREHOUSE,
        temp_dir: Path | None = None,
        model_name: str = "amazon/chronos-2",
        device_map: str = "cuda",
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

        self.prediction_table = "order_byitem_forecastpred_chronos"
        self.eval_table = "order_byitem_forecasteval_chronos"
        self.metrics_table = "order_byitem_forecastmetrics_chronos"

        active_session = SparkSession.getActiveSession()
        if active_session is not None:
            active_session.stop()

        builder = (
            SparkSession.builder.appName(app_name)
            .master("local[8]")
            .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        )
        if temp_dir:
            builder = builder.config("spark.local.dir", str(temp_dir))
        self.spark = builder.getOrCreate()
        #self.pipeline = BaseChronosPipeline.from_pretrained(model_name, device_map=device_map)
        self.pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
            model_name, device_map=device_map
        )

    def _table_path(self, table_name: str) -> str:
        return str(self.warehouse_path / self.db_name / table_name.lower())

    def table(self, table_name: str) -> DataFrame:
        return self.spark.read.format("delta").load(self._table_path(table_name))

    def _write(self, df: DataFrame, table_name: str) -> None:
        df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(self._table_path(table_name))

    def _clear_output_tables(self) -> None:
        """Always start with fresh Chronos output tables for each run."""
        for table_name in [
            self.prediction_table,
            self.eval_table,
            self.metrics_table,
        ]:
            path = Path(self._table_path(table_name))
            if path.exists():
                shutil.rmtree(path)
                print(f"Cleared table: {table_name}")

    def _predict_batch(self, batch_id: int) -> pd.DataFrame:
        # Calendar flags are passed as known future covariates to the Chronos model.
        feature_columns = [
            "is_weekend",
            "is_month_start",
            "is_month_end",
            "is_holiday",
        ]
        future = self.table(self.forecast_ip_table).where(F.col("batch_id") == batch_id)
        ids = [r[self.id_column] for r in future.select(self.id_column).distinct().collect()]
        if not ids:
            return pd.DataFrame()

        train_pd = (
            self.table(self.train_table)
            .where(F.col(self.id_column).isin(ids))
            .select(self.id_column, self.timestamp_column, self.target_column, *feature_columns)
            .toPandas()
        )
        future_pd = future.select(
            self.id_column,
            self.timestamp_column,
            "product_name",
            "batch_id",
            *feature_columns,
        ).toPandas()
        if train_pd.empty or future_pd.empty:
            return pd.DataFrame()

        train_pd[self.timestamp_column] = pd.to_datetime(train_pd[self.timestamp_column])
        future_pd[self.timestamp_column] = pd.to_datetime(future_pd[self.timestamp_column])
        train_pd[self.target_column] = pd.to_numeric(train_pd[self.target_column], errors="coerce")
        train_pd = train_pd.dropna(subset=[self.id_column, self.timestamp_column, self.target_column])

        # Chronos requires regular time index per series.
        # If duplicates exist for (id, date), aggregate train and dedupe future.
        train_agg = {self.target_column: "sum"}
        train_agg.update({col: "max" for col in feature_columns})
        train_pd = (
            train_pd.groupby([self.id_column, self.timestamp_column], as_index=False)
            .agg(train_agg)
            .sort_values([self.id_column, self.timestamp_column])
        )
        future_pd = (
            future_pd.sort_values([self.id_column, self.timestamp_column])
            .drop_duplicates(subset=[self.id_column, self.timestamp_column], keep="first")
        )

        if train_pd.empty:
            return pd.DataFrame()

        # Horizon equals the maximum number of future dates requested per series in this batch.
        pred_len = int(future_pd.groupby(self.id_column)[self.timestamp_column].size().max())
        #print(f"Prediction length: {pred_len}")
        #print(f"Train length: {len(train_pd)}")
        #print(f"Future length: {len(future_pd)}")
        
        #train_pd.to_excel(f"train_pd{batch_id}.xlsx", index=False)
        #future_pd.to_excel(f"future_pd{batch_id}.xlsx", index=False)
        train_input = train_pd[[self.id_column, self.timestamp_column, self.target_column, *feature_columns]]
        future_input = future_pd[[self.id_column, self.timestamp_column, *feature_columns]]
        #train_input.to_excel(f"train_input{batch_id}.xlsx", index=False)
        #future_input.to_excel(f"future_input{batch_id}.xlsx", index=False)
        #freq="D",        
        pred = self.pipeline.predict_df(
                train_input,
                future_df=future_input,
                prediction_length=pred_len,
                quantile_levels=[0.1, 0.5, 0.9],
                id_column=self.id_column,
                timestamp_column=self.timestamp_column,
                target=self.target_column,
            )
        
        pred = pred.rename(
            columns={
                "predictions": "prediction",
                "0.1": "prediction_p10",
                "0.5": "prediction_p50",
                "0.9": "prediction_p90",
            }
        )

        # Demand forecasts should be non-negative.
        for c in ["prediction", "prediction_p10", "prediction_p50", "prediction_p90"]:
            pred[c] = pd.to_numeric(pred[c], errors="coerce").fillna(0.0).clip(lower=0.0)

        # Keep quantiles monotonic after clamping.
        pred["prediction_p50"] = np.maximum(pred["prediction_p50"], pred["prediction_p10"])
        pred["prediction_p90"] = np.maximum(pred["prediction_p90"], pred["prediction_p50"])

        merged = future_pd.merge(
            pred[[self.id_column, self.timestamp_column, "prediction", "prediction_p10", "prediction_p50", "prediction_p90"]],
            on=[self.id_column, self.timestamp_column],
            how="left",
        )
        merged[self.target_column] = 0.0
        return merged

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

        run_start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print("=" * 80)
        print(f"Chronos run started at : {run_start_ts}")
        print(f"Total batches to process: {total_batches}")
        print("=" * 80)

        out = []
        processed = 0
        for idx, bid in enumerate(batch_ids, start=1):
            batch_start = time.perf_counter()
            batch_start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{idx}/{total_batches}] Batch {bid} started at {batch_start_ts}")

            pred_df = self._predict_batch(bid)
            if not pred_df.empty:
                out.append(pred_df)
                row_count = len(pred_df)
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

        if not out:
            raise RuntimeError("No predictions generated.")

        # Materialize combined pandas predictions back into Spark/Delta for downstream joins.
        pred_spark = self.spark.createDataFrame(pd.concat(out, ignore_index=True)).select(
            F.col(self.timestamp_column).cast("date").alias(self.timestamp_column),
            F.col(self.id_column).cast("string").alias(self.id_column),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col(self.target_column).cast("double").alias(self.target_column),
            F.col("prediction").cast("double").alias("prediction"),
            F.col("prediction_p10").cast("double").alias("prediction_p10"),
            F.col("prediction_p50").cast("double").alias("prediction_p50"),
            F.col("prediction_p90").cast("double").alias("prediction_p90"),
        )
        self._write(pred_spark, self.prediction_table)

        actuals = self.table(self.forecast_test_table).select(
            self.id_column,
            self.timestamp_column,
            "batch_id",
            F.col(self.target_column).alias("actual_sales"),
        )
        eval_df = pred_spark.alias("p").join(
            actuals.alias("a"),
            (F.col(f"p.{self.id_column}") == F.col(f"a.{self.id_column}"))
            & (F.col(f"p.{self.timestamp_column}") == F.col(f"a.{self.timestamp_column}"))
            & (F.col("p.batch_id") == F.col("a.batch_id")),
            "left",
        ).select("p.*", F.coalesce(F.col("a.actual_sales"), F.lit(0.0)).cast("double").alias("actual_sales"))
        self._write(eval_df, self.eval_table)

        # Metrics are computed at (product_id, batch_id) granularity for model comparison.
        actual = F.coalesce(F.col("actual_sales"), F.lit(0.0))
        pred = F.coalesce(F.col("prediction"), F.lit(0.0))
        err = pred - actual
        metrics_df = eval_df.groupBy(self.id_column, "batch_id").agg(
            F.first("product_name", ignorenulls=True).alias("product_name"),
            F.avg(F.abs(err)).alias("mae"),
            F.sqrt(F.avg(F.pow(err, F.lit(2)))).alias("rmse"),
            F.avg(F.when(actual == 0, F.lit(0.0)).otherwise((F.abs(err) / actual) * 100.0)).alias("mape"),
            F.count(F.lit(1)).alias("n"),
        )
        self._write(metrics_df, self.metrics_table)

        total_elapsed = time.perf_counter() - overall_start
        print("=" * 80)
        print(f"Chronos run completed in {total_elapsed:.2f}s ({total_elapsed/60:.2f} min)")
        print("=" * 80)

    def stop(self) -> None:
        self.spark.stop()


if __name__ == "__main__":
    predictor = None
    try:
        parser = argparse.ArgumentParser(description="Chronos forecast on local Delta tables")
        parser.add_argument("--warehouse", default=DEFAULT_WAREHOUSE)
        parser.add_argument("--batch-id", type=int, default=None)
        parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
        args = parser.parse_args()

        predictor = ForecastPredictor(
            app_name="CHRONOS_FORECASTING_PIPELINE",
            db_name="stage",
            warehouse_path=args.warehouse,
            temp_dir=Path("/tmp/spark-delta-tmp"),
            device_map=args.device,
        )
        predictor.run(batch_id=args.batch_id)
    finally:
        if predictor is not None:
            predictor.stop()
