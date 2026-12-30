"""Run the complete AirWatch pipeline from the repository root.

Usage:
    python detect.py

Stages:
    1. Data quality checks
    2. Anomaly detection
    3. Episode grouping
    4. Alert generation
    5. Chronological forecast evaluation

The script stops immediately if a stage fails or does not create its
expected output. It uses the same Python interpreter that runs detect.py,
so the active virtual environment is respected.
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

SOURCE_DATA = ROOT / "data" / "coimbatore_2025.csv"

STAGES = [
    {
        "name": "Data quality checks",
        "script": ROOT / "src" / "quality_checks.py",
        "outputs": [
            ROOT / "data" / "processed" / "quality_checked_data.csv",
            ROOT / "reports" / "data_quality_summary.txt",
        ],
    },
    {
        "name": "Anomaly detection",
        "script": ROOT / "src" / "anomaly_detection.py",
        "outputs": [
            ROOT / "data" / "processed" / "anomaly_detection_results.csv",
            ROOT / "models" / "isolation_forest_model.joblib",
            ROOT / "reports" / "anomaly_detection_summary.txt",
        ],
    },
    {
        "name": "Episode grouping",
        "script": ROOT / "src" / "event_grouping.py",
        "outputs": [
            ROOT / "data" / "processed" / "potential_pollution_episodes.csv",
            ROOT / "reports" / "potential_pollution_episodes.txt",
        ],
    },
    {
        "name": "Alert generation",
        "script": ROOT / "src" / "alert_generation.py",
        "outputs": [
            ROOT / "alerts.csv",
            ROOT / "reports" / "alert_generation_summary.txt",
        ],
    },
    {
        "name": "Chronological forecast evaluation",
        "script": ROOT / "src" / "forecast_evaluation.py",
        "outputs": [
            ROOT / "reports" / "model_evaluation_summary.txt",
        ],
    },
]


def validate_project() -> bool:
    """Check required source files before starting the pipeline."""
    if not SOURCE_DATA.is_file():
        print(f"ERROR: Source dataset not found: {SOURCE_DATA}")
        print("Expected: data/coimbatore_2025.csv")
        return False

    missing_scripts = [
        stage["script"]
        for stage in STAGES
        if not stage["script"].is_file()
    ]

    if missing_scripts:
        print("ERROR: The following pipeline scripts are missing:")
        for path in missing_scripts:
            print(f"  - {path}")
        return False

    return True


def run_stage(stage: dict) -> bool:
    """Run one stage and verify that its expected files were created."""
    name = stage["name"]
    script = stage["script"]

    print("\n" + "=" * 68, flush=True)
    print(f"STAGE: {name}", flush=True)
    print(f"FILE:  {script.relative_to(ROOT)}", flush=True)
    print("=" * 68, flush=True)

    try:
        result = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            check=False,
        )
    except OSError as error:
        print(f"ERROR: Could not start {name}: {error}")
        return False

    if result.returncode != 0:
        print(
            f"\nERROR: {name} failed with exit code "
            f"{result.returncode}."
        )
        print("Fix the error shown above before running the next stage.")
        return False

    missing_outputs = [
        path for path in stage["outputs"]
        if not path.is_file() or path.stat().st_size == 0
    ]

    if missing_outputs:
        print(f"ERROR: {name} finished but expected output is missing/empty:")
        for path in missing_outputs:
            print(f"  - {path.relative_to(ROOT)}")
        return False

    print(f"SUCCESS: {name} completed.", flush=True)
    return True


def main() -> int:
    print("AIRWATCH - AI-BASED POLLUTION PATTERN ANALYSIS")
    print(f"Project folder: {ROOT}")
    print(f"Python executable: {sys.executable}")

    if not validate_project():
        return 1

    # Ensure output directories exist before the first stage runs.
    for folder in (
        ROOT / "data" / "processed",
        ROOT / "models",
        ROOT / "reports",
    ):
        folder.mkdir(parents=True, exist_ok=True)

    for stage in STAGES:
        if not run_stage(stage):
            print("\nPIPELINE STOPPED. No later stages were executed.")
            return 1

    print("\n" + "=" * 68)
    print("AIRWATCH PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 68)
    print("Generated alert file: alerts.csv")
    print("To open the dashboard, run:")
    print("streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
