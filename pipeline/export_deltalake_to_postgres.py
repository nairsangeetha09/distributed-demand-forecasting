from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from pyspark.sql import DataFrame, SparkSession


DEFAULT_WAREHOUSE = str(Path(__file__).resolve().parents[1] / "artifacts" / "delta_warehouse")


@dataclass
class PostgresConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "forecastdb"
    user: str = "forecast_user"
    password: str = "forecast_user"
    schema: str = "forecast_schema"

    @property
    def jdbc_url(self) -> str:
        return f"jdbc:postgresql://{self.host}:{self.port}/{self.database}"

    @property
    def sqlalchemy_url(self) -> str:
        # URL-encode credentials/host to safely handle special characters.
        user = quote_plus(self.user)
        password = quote_plus(self.password)
        host = quote_plus(self.host)
        database = quote_plus(self.database)
        return f"postgresql+psycopg2://{user}:{password}@{host}:{self.port}/{database}"


class DeltaToPostgresExporter:
    """
    Export Delta Lake tables (stored on local filesystem) into PostgreSQL tables.
    If the target PostgreSQL table does not exist, Spark JDBC creates it on write.
    """

    def __init__(
        self,
        warehouse_path: str = DEFAULT_WAREHOUSE,
        db_name: str = "stage",
        postgres: PostgresConfig | None = None,
        app_name: str = "DELTA_TO_POSTGRES_EXPORTER",
    ) -> None:
        self.warehouse_path = Path(warehouse_path)
        self.db_name = db_name
        self.postgres = postgres or PostgresConfig()

        self.spark = (
            SparkSession.builder.appName(app_name)
            .master("local[2]")
            .config(
                "spark.jars.packages",
                "io.delta:delta-spark_2.12:3.2.0,org.postgresql:postgresql:42.7.4",
            )
            .config(
                "spark.sql.extensions",
                "io.delta.sql.DeltaSparkSessionExtension",
            )
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
            .getOrCreate()
        )

    def _table_path(self, delta_table: str) -> str:
        return str(self.warehouse_path / self.db_name / delta_table.lower())

    def _read_delta_table(self, delta_table: str) -> DataFrame:
        # Delta tables in this project are path-based (not metastore-registered).
        table_path = self._table_path(delta_table)
        if not Path(table_path).exists():
            raise FileNotFoundError(f"Delta table path not found: {table_path}")
        return self.spark.read.format("delta").load(table_path)

    def ensure_schema_exists(self) -> None:
        """
        Ensure PostgreSQL schema exists before JDBC writes.
        """
        try:
            from sqlalchemy import create_engine, text  # type: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(
                "SQLAlchemy is required to auto-create schema. "
                "Install with: pip install sqlalchemy psycopg2-binary"
            ) from exc

        # Keep schema name safe before interpolating into SQL identifier position.
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.postgres.schema):
            raise ValueError(
                "Invalid schema name. Use letters, numbers, and underscores only."
            )

        engine = create_engine(self.postgres.sqlalchemy_url, future=True)
        with engine.begin() as conn:
            # Spark JDBC can create tables, but schema should exist up front.
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {self.postgres.schema}"))
        engine.dispose()

    def export_table(
        self,
        delta_table: str,
        postgres_table: str,
        mode: str = "overwrite",
    ) -> None:
        """
        Export one Delta table into PostgreSQL.
        mode:
          - overwrite: replace table contents
          - append: append rows
        """
        df = self._read_delta_table(delta_table)
        target = f"{self.postgres.schema}.{postgres_table}"
        row_count = df.count()

        (
            df.write.format("jdbc")
            .option("url", self.postgres.jdbc_url)
            .option("dbtable", target)
            .option("user", self.postgres.user)
            .option("password", self.postgres.password)
            .option("driver", "org.postgresql.Driver")
            .mode(mode)
            .save()
        )

        print(
            f"Exported Delta table [{delta_table}] ({row_count:,} rows) "
            f"to PostgreSQL [{target}] using mode={mode}"
        )

    def export_required_tables(self, mode: str = "overwrite") -> None:
        # Keep table mapping centralized to avoid mismatches across callers.
        self.ensure_schema_exists()
        self.export_table(
            delta_table="order_byitem_forecasteval",
            postgres_table="order_byitem_forecasteval_cat",
            mode=mode,
        )
        self.export_table(
            delta_table="order_byitem_forecastmetrics",
            postgres_table="order_byitem_forecastmetrics_cat",
            mode=mode,
        )

    def stop(self) -> None:
        self.spark.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export Delta Lake tables to PostgreSQL."
    )
    parser.add_argument(
        "--warehouse",
        default=DEFAULT_WAREHOUSE,
        help="Local Delta warehouse path",
    )
    parser.add_argument(
        "--db-name",
        default="stage",
        help="Delta database folder name under warehouse",
    )
    parser.add_argument("--pg-host", default="localhost")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-database", default="forecastdb")
    parser.add_argument("--pg-user", default="forecast_user")
    parser.add_argument("--pg-password", default="forecast_user")
    parser.add_argument("--pg-schema", default="forecast_schema")
    parser.add_argument(
        "--mode",
        choices=["overwrite", "append"],
        default="overwrite",
        help="Write mode for PostgreSQL tables",
    )
    args = parser.parse_args()

    exporter = DeltaToPostgresExporter(
        warehouse_path=args.warehouse,
        db_name=args.db_name,
        postgres=PostgresConfig(
            host=args.pg_host,
            port=args.pg_port,
            database=args.pg_database,
            user=args.pg_user,
            password=args.pg_password,
            schema=args.pg_schema,
        ),
    )
    try:
        exporter.export_required_tables(mode=args.mode)
    finally:
        exporter.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
