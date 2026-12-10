import argparse
import shutil
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")


class ForecastConsolidator:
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

        active_session = SparkSession.getActiveSession()
        if active_session is not None:
            active_session.stop()

        builder = (
            SparkSession.builder.appName(app_name)
            .master("local[4]")
            .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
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

    def clear_consolidated_outputs(self) -> None:
        # Rebuild targets from scratch to avoid mixing old/new model outputs.
        tables_to_clear = [
            "order_byitem_forecasteval",
            "order_byitem_forecastmetrics",
        ]
        for table_name in tables_to_clear:
            table_path = Path(self._table_path(table_name))
            if table_path.exists():
                shutil.rmtree(table_path)
                print(f"Cleared table path: {table_path}")
            else:
                print(f"Table path not found, skipping clear: {table_path}")

    def build_consolidated_eval(self) -> DataFrame:
        # Standardize column types/names across model-specific eval tables.
        trad = self.table("order_byitem_forecasteval_traditional").select(
            F.col("order_date").cast("date").alias("order_date"),
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("actual_sales").cast("double").alias("actual_sales"),
            F.col("ma30").cast("double").alias("ma30"),
            F.col("mar30").cast("double").alias("mar30"),
            F.col("holt").cast("double").alias("holt"),
            F.col("holt_w").cast("double").alias("holt_w"),
        ).alias("t")

        chron = self.table("order_byitem_forecasteval_chronos").select(
            F.col("order_date").cast("date").alias("order_date"),
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("actual_sales").cast("double").alias("actual_sales"),
            F.col("prediction").cast("double").alias("chronos_prediction"),
            F.col("prediction_p10").cast("double").alias("chronos_prediction_p10"),
            F.col("prediction_p50").cast("double").alias("chronos_prediction_p50"),
            F.col("prediction_p90").cast("double").alias("chronos_prediction_p90"),
        ).alias("c")

        xgb = self.table("order_byitem_forecasteval_xgb").select(
            F.col("order_date").cast("date").alias("order_date"),
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("actual_sales").cast("double").alias("actual_sales"),
            F.col("prediction").cast("double").alias("xgb_prediction"),
        ).alias("x")

        key_join_tc = (
            # Join keys are date + item + batch to align predictions per horizon point.
            (F.col("t.order_date") == F.col("c.order_date"))
            & (F.col("t.product_id") == F.col("c.product_id"))
            & (F.col("t.batch_id") == F.col("c.batch_id"))
        )
        key_join_tcx = (
            (F.coalesce(F.col("t.order_date"), F.col("c.order_date")) == F.col("x.order_date"))
            & (F.coalesce(F.col("t.product_id"), F.col("c.product_id")) == F.col("x.product_id"))
            & (F.coalesce(F.col("t.batch_id"), F.col("c.batch_id")) == F.col("x.batch_id"))
        )

        merged = trad.join(chron, key_join_tc, "full_outer").join(xgb, key_join_tcx, "full_outer")

        result = merged.select(
            F.coalesce(F.col("t.order_date"), F.col("c.order_date"), F.col("x.order_date"))
            .cast("date")
            .alias("order_date"),
            F.coalesce(F.col("t.product_id"), F.col("c.product_id"), F.col("x.product_id"))
            .cast("string")
            .alias("product_id"),
            F.coalesce(F.col("t.product_name"), F.col("c.product_name"), F.col("x.product_name"))
            .cast("string")
            .alias("product_name"),
            F.coalesce(F.col("t.batch_id"), F.col("c.batch_id"), F.col("x.batch_id"))
            .cast("long")
            .alias("batch_id"),
            F.coalesce(F.col("t.actual_sales"), F.col("c.actual_sales"), F.col("x.actual_sales"), F.lit(0.0))
            .cast("double")
            .alias("actual_sales"),
            F.col("t.ma30").cast("double").alias("ma30"),
            F.col("t.mar30").cast("double").alias("mar30"),
            F.col("t.holt").cast("double").alias("holt"),
            F.col("t.holt_w").cast("double").alias("holt_w"),
            F.col("x.xgb_prediction").cast("double").alias("xgb_prediction"),
            F.col("c.chronos_prediction").cast("double").alias("chronos_prediction"),
            F.col("c.chronos_prediction_p10").cast("double").alias("chronos_prediction_p10"),
            F.col("c.chronos_prediction_p50").cast("double").alias("chronos_prediction_p50"),
            F.col("c.chronos_prediction_p90").cast("double").alias("chronos_prediction_p90"),
        )

        self._write(result, "order_byitem_forecasteval")
        return result

    def build_consolidated_metrics(self) -> DataFrame:
        # Metrics tables are one row per (product_id, batch_id) for each model family.
        trad = self.table("order_byitem_forecastmetrics_traditional").select(
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("ma30_mae").cast("double").alias("ma30_mae"),
            F.col("ma30_rmse").cast("double").alias("ma30_rmse"),
            F.col("ma30_mape").cast("double").alias("ma30_mape"),
            F.col("mar30_mae").cast("double").alias("mar30_mae"),
            F.col("mar30_rmse").cast("double").alias("mar30_rmse"),
            F.col("mar30_mape").cast("double").alias("mar30_mape"),
            F.col("holt_mae").cast("double").alias("holt_mae"),
            F.col("holt_rmse").cast("double").alias("holt_rmse"),
            F.col("holt_mape").cast("double").alias("holt_mape"),
            F.col("holt_w_mae").cast("double").alias("holt_w_mae"),
            F.col("holt_w_rmse").cast("double").alias("holt_w_rmse"),
            F.col("holt_w_mape").cast("double").alias("holt_w_mape"),
            F.col("holt_w_smape").cast("double").alias("holt_w_smape"),
            F.col("holt_w_mase").cast("double").alias("holt_w_mase"),
            F.col("n").cast("long").alias("traditional_n"),
        ).alias("t")

        chron = self.table("order_byitem_forecastmetrics_chronos").select(
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("mae").cast("double").alias("chronos_mae"),
            F.col("rmse").cast("double").alias("chronos_rmse"),
            F.col("mape").cast("double").alias("chronos_mape"),
            F.col("n").cast("long").alias("chronos_n"),
        ).alias("c")

        xgb = self.table("order_byitem_forecastmetrics_xgb").select(
            F.col("product_id").cast("string").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("batch_id").cast("long").alias("batch_id"),
            F.col("mae").cast("double").alias("xgb_mae"),
            F.col("rmse").cast("double").alias("xgb_rmse"),
            F.col("mape").cast("double").alias("xgb_mape"),
            F.col("n").cast("long").alias("xgb_n"),
        ).alias("x")

        key_join_tc = (
            (F.col("t.product_id") == F.col("c.product_id"))
            & (F.col("t.batch_id") == F.col("c.batch_id"))
        )
        key_join_tcx = (
            (F.coalesce(F.col("t.product_id"), F.col("c.product_id")) == F.col("x.product_id"))
            & (F.coalesce(F.col("t.batch_id"), F.col("c.batch_id")) == F.col("x.batch_id"))
        )

        merged = trad.join(chron, key_join_tc, "full_outer").join(xgb, key_join_tcx, "full_outer")

        result = merged.select(
            F.coalesce(F.col("t.product_id"), F.col("c.product_id"), F.col("x.product_id"))
            .cast("string")
            .alias("product_id"),
            F.coalesce(F.col("t.product_name"), F.col("c.product_name"), F.col("x.product_name"))
            .cast("string")
            .alias("product_name"),
            F.coalesce(F.col("t.batch_id"), F.col("c.batch_id"), F.col("x.batch_id"))
            .cast("long")
            .alias("batch_id"),
            F.col("t.ma30_mae"),
            F.col("t.ma30_rmse"),
            F.col("t.ma30_mape"),
            F.col("t.mar30_mae"),
            F.col("t.mar30_rmse"),
            F.col("t.mar30_mape"),
            F.col("t.holt_mae"),
            F.col("t.holt_rmse"),
            F.col("t.holt_mape"),
            F.col("t.holt_w_mae"),
            F.col("t.holt_w_rmse"),
            F.col("t.holt_w_mape"),
            F.col("t.holt_w_smape"),
            F.col("t.holt_w_mase"),
            F.col("c.chronos_mae"),
            F.col("c.chronos_rmse"),
            F.col("c.chronos_mape"),
            F.col("x.xgb_mae"),
            F.col("x.xgb_rmse"),
            F.col("x.xgb_mape"),
            F.col("t.traditional_n"),
            F.col("c.chronos_n"),
            F.col("x.xgb_n"),
        )

        self._write(result, "order_byitem_forecastmetrics")
        return result

    def run(self) -> None:
        # Orchestrate the two consolidation outputs expected by downstream export/dashboarding.
        print("Clearing old consolidated outputs ...")
        self.clear_consolidated_outputs()

        print("Building consolidated eval table ...")
        eval_df = self.build_consolidated_eval()
        print(f"  order_byitem_forecasteval rows: {eval_df.count():,}")

        print("Building consolidated metrics table ...")
        metrics_df = self.build_consolidated_metrics()
        print(f"  order_byitem_forecastmetrics rows: {metrics_df.count():,}")

    def stop(self) -> None:
        self.spark.stop()


if __name__ == "__main__":
    consolidator = None
    try:
        parser = argparse.ArgumentParser(
            description="Consolidate Chronos/XGB/Traditional forecast eval + metrics tables"
        )
        parser.add_argument("--warehouse", default=DEFAULT_WAREHOUSE)
        args = parser.parse_args()

        consolidator = ForecastConsolidator(
            app_name="CONSOLIDATE_FORECAST_AND_MATRICS",
            db_name="stage",
            warehouse_path=args.warehouse,
            temp_dir=Path("/tmp/spark-delta-tmp"),
        )
        consolidator.run()
    finally:
        if consolidator is not None:
            consolidator.stop()
