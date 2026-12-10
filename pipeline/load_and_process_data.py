from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window
import holidays


DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")
DEFAULT_STAGE_LOCATION = str(Path(__file__).resolve().parents[1] / "data")


class DataProcessor:
    """
    Local data pipeline using Delta Lake on the local filesystem.
    Replaces the previous Iceberg/Polaris setup which caused JVM crashes
    in WSL2 due to Netty's unsafe memory probes in the Iceberg runtime JAR.
    """

    def __init__(
        self,
        app_name: str,
        db_name: str,
        base_stage_location: str,
        warehouse_path: str = DEFAULT_WAREHOUSE,
        temp_dir: Path | None = None,
    ) -> None:
        self.db_name = db_name
        self.base_stage_location = base_stage_location
        self.warehouse_path = Path(warehouse_path)
        (self.warehouse_path / db_name).mkdir(parents=True, exist_ok=True)

        active_session = SparkSession.getActiveSession()
        if active_session is not None:
            active_session.stop()

        builder = (
            SparkSession.builder.appName(app_name)
            .master("local[8]")
            .config(
                "spark.jars.packages",
                "io.delta:delta-spark_2.12:3.2.0",
            )
            .config(
                "spark.sql.extensions",
                "io.delta.sql.DeltaSparkSessionExtension",
            )
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
            .config("spark.driver.memory", "2g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        )
        if temp_dir:
            builder = builder.config("spark.local.dir", str(temp_dir))

        self.spark = builder.getOrCreate()

    # ------------------------------------------------------------------ helpers

    def _table_path(self, table_name: str) -> str:
        """Return the local filesystem path for a Delta table."""
        return str(self.warehouse_path / self.db_name / table_name.lower())

    def table(self, table_name: str) -> DataFrame:
        """Read a Delta table by name."""
        return self.spark.read.format("delta").load(self._table_path(table_name))

    def _write(self, df: DataFrame, table_name: str) -> None:
        # This pipeline performs full-table rebuilds; allow schema evolution on overwrite.
        df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
            self._table_path(table_name)
        )

    def _daily_sales_by_product(self, df: DataFrame) -> DataFrame:
        """
        Canonical daily aggregation:
        one row per (order_date, product_id, product_name) with summed sales.
        """
        return (
            df.groupBy(
                F.to_date(F.col("order_date")).alias("order_date"),
                F.col("product_id"),
                F.col("product_name"),
            )
            .agg(
                F.sum(
                    F.coalesce(F.col("sales").cast("double"), F.lit(0.0))
                ).alias("sales")
            )
            .select(
                F.col("order_date").cast("date").alias("order_date"),
                F.col("product_id").cast("string").alias("product_id"),
                F.col("product_name").cast("string").alias("product_name"),
                F.col("sales").cast("double").alias("sales"),
            )
        )

    def display_table_count(self, table_name: str) -> None:
        count = self.table(table_name).count()
        print(f"  Row count [{table_name}]: {count:,}")

    def truncate_all_tables(self) -> None:
        """
        Remove all managed Delta table directories under this DB path.
        This provides a clean slate for full reload runs.
        """
        table_names = [
            "item_sales_data",
            "order_details_byitem_all",
            "order_details_byitem_stage",
            "order_details_byitem_wtattr",
            "order_byitem_forecastip",
            "order_byitem_forecasttest",
        ]

        for table_name in table_names:
            # Tables are stored as Delta directories under the local warehouse path.
            table_path = Path(self._table_path(table_name))
            if table_path.exists():
                shutil.rmtree(table_path)
                print(f"  Truncated [{table_name}]")
            else:
                print(f"  Skip truncate [{table_name}] (not found)")

    # ------------------------------------------------------------------ load

    def load_csv(self, file_name: str, table_name: str) -> None:
        """Read a CSV and write it as a Delta table (full replace).
        All column names are normalised to lowercase on load.
        """
        csv_path = Path(self.base_stage_location) / file_name
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = (
            self.spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(str(csv_path))
        )
        df = df.toDF(*[c.lower() for c in df.columns])

        # Cast date columns explicitly.
        # Source files use DD/MM/YYYY; keep a fallback parser for existing YYYY-MM-DD data.
        for date_col in ("order_date", "ship_date"):
            if date_col in df.columns:
                clean_col = F.trim(F.col(date_col).cast("string"))
                df = df.withColumn(
                    date_col,
                    F.coalesce(
                        F.to_date(clean_col, "dd/MM/yyyy"),
                        F.to_date(clean_col, "yyyy-MM-dd"),
                    ),
                )

        # Ensure sales is numeric before writing raw table.
        # Handles cases where CSV stores numbers with commas.
        if "sales" in df.columns:
            clean_sales = F.regexp_replace(F.trim(F.col("sales").cast("string")), ",", "")
            df = df.withColumn("sales", clean_sales.cast("double"))

        self._write(df, table_name)
        self.display_table_count(table_name)

    def load_all_data(self) -> None:
        self.load_csv(
            file_name="item_sales_data.csv",
            table_name="item_sales_data",
        )
        print("item_sales_data loaded to Delta Lake successfully")

    def adjust_columns_for_grouped_modeling(
        self,
        table_name: str = "item_sales_data",
        left_col: str = "category",
        right_col: str = "sub_category",
        separator: str = "-",
    ) -> DataFrame:
        """
        Build a grouped modeling key and copy it into product_id/product_name.
        Default key: category-sub_category.
        This lets existing downstream code run unchanged with denser series.
        """
        df = self.table(table_name)
        required = {left_col, right_col}
        missing = sorted(required.difference(set(df.columns)))
        if missing:
            raise ValueError(f"Missing required columns for ADJUST_COLUMNS: {missing}")

        group_key = F.concat_ws(
            separator,
            F.coalesce(F.trim(F.col(left_col).cast("string")), F.lit("UNKNOWN")),
            F.coalesce(F.trim(F.col(right_col).cast("string")), F.lit("UNKNOWN")),
        )

        # Keep original ids for future experiments without changing other pipelines.
        adjusted = (
            df.withColumn("original_product_id", F.col("product_id").cast("string"))
            .withColumn("original_product_name", F.col("product_name").cast("string"))
            .withColumn("product_id", group_key)
            .withColumn("product_name", group_key)
        )

        self._write(adjusted, table_name)
        self.display_table_count(table_name)
        return adjusted

    def adjust_columns_for_category_modeling(
        self,
        table_name: str = "item_sales_data",
        category_col: str = "category",
    ) -> DataFrame:
        """
        Build a category-only modeling key and copy it into product_id/product_name.
        This keeps downstream logic unchanged while modeling at category level.
        """
        df = self.table(table_name)
        if category_col not in df.columns:
            raise ValueError(
                f"Missing required column for ADJUST_COLUMN_CATEGORY: {category_col}"
            )

        category_key = F.coalesce(
            F.trim(F.col(category_col).cast("string")),
            F.lit("UNKNOWN"),
        )

        # Keep original ids for future experiments without changing other pipelines.
        adjusted = (
            df.withColumn("original_product_id", F.col("product_id").cast("string"))
            .withColumn("original_product_name", F.col("product_name").cast("string"))
            .withColumn("product_id", category_key)
            .withColumn("product_name", category_key)
        )

        self._write(adjusted, table_name)
        self.display_table_count(table_name)
        return adjusted

    # ------------------------------------------------------------------ derived tables

    def build_order_details_byitem_all(self) -> DataFrame:
        """Aggregate all-time daily sales per product."""
        df = self.table("item_sales_data")
        result = self._daily_sales_by_product(df)
        self._write(result, "order_details_byitem_all")
        return result

    def build_order_details_byitem_stage(
        self,
        start_date: str,
        end_date: str,
    ) -> DataFrame:
        """
        Build a date-windowed stage table from order_details_byitem_all.
        Date range is inclusive.
        """
        if not start_date or not end_date:
            raise ValueError("start_date and end_date are required (YYYY-MM-DD)")

        src = self.table("order_details_byitem_all")
        result = (
            src.where(
                (F.col("order_date") >= F.to_date(F.lit(start_date)))
                & (F.col("order_date") <= F.to_date(F.lit(end_date)))
            )
            .select(
                F.col("order_date").cast("date").alias("order_date"),
                F.col("product_id").cast("string").alias("product_id"),
                F.col("product_name").cast("string").alias("product_name"),
                F.col("sales").cast("double").alias("sales"),
            )
        )
        self._write(result, "order_details_byitem_stage")
        return result

    def build_order_details_byitem_wtattr(
        self,
        src_table: str = "order_details_byitem_stage",
        tgt_table: str = "order_details_byitem_wtattr",
    ) -> DataFrame:
        """Dense date-spine table: one row per product per day, zeros for missing days."""
        df = self.table(src_table).withColumn(
            "order_date", F.to_date(F.col("order_date"))
        )

        # Build the continuous date range once, then cross-join with distinct products.
        bounds = df.agg(
            F.min("order_date").alias("min_dt"),
            F.max("order_date").alias("max_dt"),
        )
        date_spine = bounds.select(
            F.explode(
                F.sequence(F.col("min_dt"), F.col("max_dt"), F.expr("interval 1 day"))
            ).alias("order_date")
        )

        items = df.select("product_id", "product_name").distinct()
        base = items.crossJoin(date_spine)

        facts = self._daily_sales_by_product(df)

        result = (
            # Left join keeps the full product-date spine and fills missing sales as zero.
            base.join(facts, on=["order_date", "product_id", "product_name"], how="left")
            .withColumn("sales", F.coalesce(F.col("sales"), F.lit(0.0)))
            .select(
                F.col("order_date").cast("date").alias("order_date"),
                F.col("product_id").cast("string").alias("product_id"),
                F.col("product_name").cast("string").alias("product_name"),
                F.col("sales").cast("double").alias("sales"),
            )
        )
        self._write(result, tgt_table)
        return result

    @staticmethod
    def get_us_holiday_set(start_year: int = 2000, end_year: int = 2025) -> set[str]:
        years = list(range(start_year, end_year + 1))
        return set(str(d) for d in holidays.US(years=years).keys())

    def update_order_date_attributes(
        self, table_name: str = "order_details_byitem_wtattr"
    ) -> DataFrame:
        """Add calendar / holiday flag columns to an existing table."""
        df = self.table(table_name)
        holiday_list = list(self.get_us_holiday_set(2000, 2025))

        updated = (
            df.withColumn(
                "dow",
                F.pmod(F.dayofweek("order_date") + F.lit(5), F.lit(7)).cast("smallint"),
            )
            .withColumn("month", F.month("order_date").cast("smallint"))
            .withColumn("dom", F.dayofmonth("order_date").cast("smallint"))
            .withColumn(
                "is_weekend",
                F.when(F.dayofweek("order_date").isin(1, 7), 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_start",
                F.when(F.dayofmonth("order_date") == 1, 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_end",
                F.when(F.col("order_date") == F.last_day("order_date"), 1)
                .otherwise(0)
                .cast("smallint"),
            )
            .withColumn(
                "is_holiday",
                F.when(F.date_format("order_date", "yyyy-MM-dd").isin(holiday_list), 1)
                .otherwise(0)
                .cast("smallint"),
            )
        )
        self._write(updated, table_name)
        return updated

    def create_item_batchs(
        self, batch_size: int, table_name: str = "order_details_byitem_wtattr"
    ) -> DataFrame:
        if batch_size is None or int(batch_size) <= 0:
            raise ValueError("batch_size must be a positive integer")
        batch_size = int(batch_size)

        df = self.table(table_name)
        if "product_id" not in df.columns:
            raise ValueError("table must include product_id for batching")

        items = df.select("product_id").distinct()
        w = Window.orderBy("product_id")
        item_batches = (
            # Deterministic batch assignment by product_id sort order.
            items.withColumn("rn", F.row_number().over(w))
            .withColumn(
                "batch_id",
                F.floor((F.col("rn") - 1) / F.lit(batch_size)) + F.lit(1),
            )
            .select("product_id", "batch_id")
        )

        result = df.join(item_batches, on="product_id", how="left")
        self._write(result, table_name)
        return result

    def generate_forecast_inputs(self, from_date: str, to_date: str) -> DataFrame:
        """Generate future-date placeholder rows (sales=0) per product for forecasting."""
        df = self.table("order_details_byitem_wtattr").withColumn(
            "order_date", F.to_date(F.col("order_date"))
        )
        w_last = Window.partitionBy("product_id").orderBy(F.col("order_date").desc())
        last_rows = (
            df.withColumn("rn", F.row_number().over(w_last))
            .where(F.col("rn") == 1)
            .select("product_id", "product_name", "batch_id", F.col("order_date").alias("last_dt"))
        )

        from_dt = F.to_date(F.lit(from_date))
        to_dt = F.to_date(F.lit(to_date))

        items_with_start = last_rows.withColumn(
            "start_dt",
            F.when(
                F.col("last_dt") < F.date_sub(from_dt, 1),
                F.date_add(F.col("last_dt"), 1),
            ).otherwise(from_dt),
        ).where(F.col("start_dt") <= to_dt)

        # One future row per product per day in the requested inference window.
        date_rows = items_with_start.select(
            "product_id",
            "product_name",
            "batch_id",
            F.explode(
                F.sequence(F.col("start_dt"), to_dt, F.expr("interval 1 day"))
            ).alias("order_date"),
        )

        holiday_list = list(self.get_us_holiday_set(2000, 2025))

        result = (
            date_rows.withColumn("sales", F.lit(0.0))
            .withColumn(
                "dow",
                F.pmod(F.dayofweek("order_date") + F.lit(5), F.lit(7)).cast("smallint"),
            )
            .withColumn("month", F.month("order_date").cast("smallint"))
            .withColumn("dom", F.dayofmonth("order_date").cast("smallint"))
            .withColumn(
                "is_weekend",
                F.when(F.dayofweek("order_date").isin(1, 7), 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_start",
                F.when(F.dayofmonth("order_date") == 1, 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_end",
                F.when(F.col("order_date") == F.last_day("order_date"), 1)
                .otherwise(0)
                .cast("smallint"),
            )
            .withColumn(
                "is_holiday",
                F.when(F.date_format("order_date", "yyyy-MM-dd").isin(holiday_list), 1)
                .otherwise(0)
                .cast("smallint"),
            )
            .select(
                "order_date", "product_id", "product_name", "sales",
                "dow", "month", "dom",
                "is_weekend", "is_month_start", "is_month_end", "is_holiday",
                "batch_id",
            )
        )
        self._write(result, "order_byitem_forecastip")
        return result

    def generate_forecast_testset(self) -> DataFrame:
        """Join forecast-input dates with actuals to build a labelled test set."""
        forecast_df = self.table("order_byitem_forecastip").select(
            "order_date", "product_id", "product_name", "batch_id"
        )
        actuals_df = self.table("order_details_byitem_all").select(
            "order_date", "product_id", "sales"
        )
        joined = (
            forecast_df.alias("f")
            .join(
                actuals_df.alias("a"),
                (F.col("f.product_id") == F.col("a.product_id"))
                & (F.col("f.order_date") == F.col("a.order_date")),
                "left",
            )
            .select(
                F.col("f.order_date").cast("date").alias("order_date"),
                F.col("f.product_id").cast("string").alias("product_id"),
                F.col("f.product_name").cast("string").alias("product_name"),
                F.coalesce(F.col("a.sales"), F.lit(0.0)).cast("double").alias("sales"),
                F.col("f.batch_id").cast("int").alias("batch_id"),
            )
        )

        holiday_list = list(self.get_us_holiday_set(2000, 2025))

        result = (
            joined.withColumn(
                "dow",
                F.pmod(F.dayofweek("order_date") + F.lit(5), F.lit(7)).cast("smallint"),
            )
            .withColumn("month", F.month("order_date").cast("smallint"))
            .withColumn("dom", F.dayofmonth("order_date").cast("smallint"))
            .withColumn(
                "is_weekend",
                F.when(F.dayofweek("order_date").isin(1, 7), 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_start",
                F.when(F.dayofmonth("order_date") == 1, 1).otherwise(0).cast("smallint"),
            )
            .withColumn(
                "is_month_end",
                F.when(F.col("order_date") == F.last_day("order_date"), 1)
                .otherwise(0)
                .cast("smallint"),
            )
            .withColumn(
                "is_holiday",
                F.when(F.date_format("order_date", "yyyy-MM-dd").isin(holiday_list), 1)
                .otherwise(0)
                .cast("smallint"),
            )
            .select(
                "order_date", "product_id", "product_name", "sales",
                "dow", "month", "dom",
                "is_weekend", "is_month_start", "is_month_end", "is_holiday",
                "batch_id",
            )
        )
        self._write(result, "order_byitem_forecasttest")
        return result

    # ------------------------------------------------------------------ admin

    def preprocess_all_data(
        self,
        from_date: str,
        to_date: str,
        forecast_from_date: str,
        forecast_to_date: str,
    ) -> None:
        # Keep preprocessing order explicit because later steps depend on earlier outputs.
        self.build_order_details_byitem_all()
        self.build_order_details_byitem_stage(
            start_date=from_date,
            end_date=to_date,
        )
        self.build_order_details_byitem_wtattr()
        self.update_order_date_attributes()
        self.create_item_batchs(5)
        self.generate_forecast_inputs(from_date=forecast_from_date, to_date=forecast_to_date)
        self.generate_forecast_testset()

    def stop(self) -> None:
        self.spark.stop()


# Keep the old class name as an alias so existing notebooks don't break
IcebergDataProcessor = DataProcessor


# ---------------------------------------------------------------------------- CLI

if __name__ == "__main__":
    processor = None
    try:
        parser = argparse.ArgumentParser(
            description="Load and preprocess item_sales_data into Delta Lake (local)"
        )
        parser.add_argument(
            "mode",
            choices=["LOAD", "ADJUST_COLUMNS", "ADJUST_COLUMN_CATEGORY", "PREPROCESS"],
            help=(
                "LOAD to ingest CSV, ADJUST_COLUMNS to remap product_id/product_name by "
                "category-sub_category, ADJUST_COLUMN_CATEGORY to remap by category only, "
                "PREPROCESS to build derived/forecast tables"
            ),
        )
        parser.add_argument(
            "--from-date",
            default="2015-01-01",
            help="Stage table start date (YYYY-MM-DD)",
        )
        parser.add_argument(
            "--to-date",
            default="2018-12-31",
            help="Stage table end date (YYYY-MM-DD)",
        )
        parser.add_argument(
            "--forecast-from-date",
            default="2018-12-01",
            help="Forecast input start date (YYYY-MM-DD)",
        )
        parser.add_argument(
            "--forecast-to-date",
            default="2018-12-31",
            help="Forecast input end date (YYYY-MM-DD)",
        )
        parser.add_argument(
            "--warehouse",
            default=DEFAULT_WAREHOUSE,
            help="Local path for the Delta Lake warehouse directory",
        )
        args = parser.parse_args()

        print(f"Mode          : {args.mode}")
        print(f"From date     : {args.from_date}")
        print(f"To date       : {args.to_date}")
        print(f"Forecast from : {args.forecast_from_date}")
        print(f"Forecast to   : {args.forecast_to_date}")
        print(f"Warehouse     : {args.warehouse}")

        processor = DataProcessor(
            app_name="ORDER_FORECASTING_PIPELINE",
            db_name="stage",
            base_stage_location=DEFAULT_STAGE_LOCATION,
            warehouse_path=args.warehouse,
            temp_dir=Path("/tmp/spark-delta-tmp"),
        )

        if args.mode == "LOAD":
            print("Truncating all managed Delta tables ...")
            processor.truncate_all_tables()
            processor.load_all_data()
        elif args.mode == "ADJUST_COLUMNS":
            processor.adjust_columns_for_grouped_modeling(
                table_name="item_sales_data",
                left_col="category",
                right_col="sub_category",
                separator="-",
            )
        elif args.mode == "ADJUST_COLUMN_CATEGORY":
            processor.adjust_columns_for_category_modeling(
                table_name="item_sales_data",
                category_col="category",
            )
        elif args.mode == "PREPROCESS":
            processor.preprocess_all_data(
                from_date=args.from_date,
                to_date=args.to_date,
                forecast_from_date=args.forecast_from_date,
                forecast_to_date=args.forecast_to_date,
            )
    finally:
        if processor is not None:
            processor.stop()
