"""Write chronological forecast evaluation results for supported source targets."""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.analytics import forecast_series, read_dataset


DATA_PATH = BASE_DIR / "data" / "coimbatore_2025.csv"
REPORT_PATH = BASE_DIR / "reports" / "model_evaluation_summary.txt"

frame = read_dataset(DATA_PATH.read_bytes())
targets = [column for column in ["PM2.5 (µg/m³)", "PM10 (µg/m³)", "AQI"] if column in frame]
lines = [
    "AIRWATCH CHRONOLOGICAL FORECAST EVALUATION",
    "=" * 48,
    "Split: chronological 80% training / final 20% holdout",
    "Evaluation: one-step-ahead rolling predictions",
    "Baseline: persistence (last observed value)",
    "Forecast horizon displayed by the app: 24 h, 48 h, or 7 d",
    "",
]

for target in targets:
    try:
        result = forecast_series(frame, target, horizon=24)
    except ValueError as exc:
        lines.extend([f"{target}: not evaluated", f"Reason: {exc}", ""])
        continue

    metrics = result["metrics"]
    holdout_comparison = (
        "Random Forest outperformed persistence on holdout RMSE."
        if metrics["rmse"] < metrics["baseline_rmse"]
        else "Persistence outperformed Random Forest on holdout RMSE."
    )
    lines.extend([
        f"Target: {target}",
        f"Training rows: {result['train_rows']}",
        f"Holdout rows: {result['test_rows']}",
        f"Random Forest MAE: {metrics['mae']:.4f}",
        f"Persistence MAE: {metrics['baseline_mae']:.4f}",
        f"Random Forest RMSE: {metrics['rmse']:.4f}",
        f"Persistence RMSE: {metrics['baseline_rmse']:.4f}",
        f"Random Forest R²: {metrics['r2']:.4f}",
        f"Persistence R²: {metrics['baseline_r2']:.4f}",
        f"Forecast selected by training calibration: {result['selected_model']}",
        holdout_comparison,
        result["selection_note"],
        "",
    ])

lines.extend([
    "INTERPRETATION AND LIMITATIONS",
    "- Metrics describe this dataset's held-out period only.",
    "- The model is not claimed to outperform persistence unless the reported metrics show it.",
    "- Holdout predictions use prior observed readings at each hour.",
    "- Future forecasts are recursive and can accumulate error.",
    "- AQI is forecast as supplied; its source calculation is unverified.",
    "- The empirical forecast band is not a guaranteed prediction interval.",
    "- No labeled anomaly or confirmed sensor-fault outcomes are available.",
])

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nEvaluation report: {REPORT_PATH}")
