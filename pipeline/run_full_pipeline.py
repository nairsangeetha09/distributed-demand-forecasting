import argparse
import subprocess
import sys
from time import perf_counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class StepStatus:
    # Captures a uniform step result for final pipeline reporting.
    name: str
    command: list[str]
    status: str
    exit_code: int | None = None
    duration_seconds: float | None = None


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds:.2f}s"


def run_step(
    step_name: str, command: list[str], cwd: Path
) -> tuple[subprocess.CompletedProcess[str], float]:
    # Execute a single step as a subprocess and return both output and elapsed time.
    print("\n" + "=" * 90)
    print(f"Running: {step_name}")
    print("Command:", " ".join(command))
    print("=" * 90)
    started = perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        check=True,
        text=True,
        capture_output=True,
    )
    elapsed = perf_counter() - started
    if completed.stdout:
        print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
    if completed.stderr:
        print(completed.stderr, end="" if completed.stderr.endswith("\n") else "\n")
    print(f"Completed: {step_name} in {format_duration(elapsed)}")
    return completed, elapsed


def print_summary(results: list[StepStatus]) -> None:
    # Print a compact post-run report including status and runtime per step.
    print("\n" + "=" * 90)
    print("Pipeline status summary")
    print("=" * 90)
    for item in results:
        code_text = "-" if item.exit_code is None else str(item.exit_code)
        print(
            f"{item.name:<24} status={item.status:<9} exit_code={code_text:<4} "
            f"duration={format_duration(item.duration_seconds)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the demand forecasting pipeline.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Chronos device")
    parser.add_argument("--skip-export", action="store_true", help="Skip the PostgreSQL export")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    python = sys.executable

    steps: list[tuple[str, list[str]]] = [
        # The sequence below is the canonical end-to-end workflow order.
        ("LOAD", [python, "load_and_process_data.py", "LOAD"]),
        ("ADJUST_COLUMNS", [python, "load_and_process_data.py", "ADJUST_COLUMNS"]),
        (
            "PREPROCESS",
            [
                python,
                "load_and_process_data.py",
                "PREPROCESS",
                "--from-date",
                "2015-01-01",
                "--to-date",
                "2018-11-30",
                "--forecast-from-date",
                "2018-12-01",
                "--forecast-to-date",
                "2018-12-31",
            ],
        ),
        ("FORECAST_CHRONOS", [python, "forecast_chronos.py", "--device", args.device]),
        ("FORECAST_XGB", [python, "forecast_xgb_regres.py"]),
        ("FORECAST_TRADITIONAL", [python, "forecast_traditional.py"]),
        ("CONSOLIDATE", [python, "consolidate_forecast_and_matrics.py"]),
    ]
    if not args.skip_export:
        steps.append(("EXPORT_TO_POSTGRES", [python, "export_deltalake_to_postgres.py"]))

    results: list[StepStatus] = []
    for index, (step_name, command) in enumerate(steps):
        started = perf_counter()
        try:
            completed, elapsed = run_step(step_name, command, base_dir)
            results.append(
                StepStatus(
                    name=step_name,
                    command=command,
                    status="SUCCESS",
                    exit_code=completed.returncode,
                    duration_seconds=elapsed,
                )
            )
        except subprocess.CalledProcessError as exc:
            # Fail-fast behavior: stop pipeline on first failed command.
            elapsed = perf_counter() - started
            if exc.stdout:
                print(exc.stdout, end="" if exc.stdout.endswith("\n") else "\n")
            if exc.stderr:
                print(exc.stderr, end="" if exc.stderr.endswith("\n") else "\n")
            if not exc.stdout and not exc.stderr:
                print(exc)
            results.append(
                StepStatus(
                    name=step_name,
                    command=command,
                    status="FAILED",
                    exit_code=exc.returncode,
                    duration_seconds=elapsed,
                )
            )
            for pending_name, pending_cmd in steps[index + 1 :]:
                # Mark remaining steps as skipped for a complete summary table.
                results.append(
                    StepStatus(
                        name=pending_name,
                        command=pending_cmd,
                        status="SKIPPED",
                    )
                )
            print_summary(results)
            print("\nPipeline failed.")
            return exc.returncode

    print_summary(results)
    print("\nPipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
