"""Run the complete AirWatch processing pipeline in the correct order.

Usage:
    python detect.py

The pipeline intentionally uses quality_checks.py as the single
quality-screening stage. extreme_value_analysis.py currently duplicates
that functionality and is not run separately.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("Data quality checks", ROOT / "src" / "quality_checks.py"),
    ("Anomaly detection", ROOT / "src" / "anomaly_detection.py"),
    ("Episode grouping", ROOT / "src" / "event_grouping.py"),
    ("Alert generation", ROOT / "src" / "alert_generation.py"),
]


def main() -> int:
    for label, script in STAGES:
        if not script.is_file():
            print(f"ERROR: Missing pipeline stage: {script}")
            return 1

    for label, script in STAGES:
        print(f"\n{'=' * 64}\n{label}\n{'=' * 64}", flush=True)
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT,
            check=False,
        )
        if result.returncode != 0:
            print(
                f"\nPipeline stopped: {label} failed "
                f"with exit code {result.returncode}."
            )
            return result.returncode

    print("\nAirWatch pipeline completed successfully.")
    print("Launch the dashboard with: streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
