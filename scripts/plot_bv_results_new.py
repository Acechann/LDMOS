from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from model import FEATURE_NAMES, LdmosPredictor  # noqa: E402


TARGET_LABEL = "击穿电压退化率"
TARGET_COLUMNS = ["BV_Pre", "BV_Post"]
TITLE_FONT = "Microsoft YaHei"
BASE_FONT = "Microsoft YaHei"


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": BASE_FONT,
            "font.sans-serif": [BASE_FONT, "SimHei", "Arial"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.unicode_minus": False,
        }
    )


def bold_axis_text(ax) -> None:
    ax.title.set_fontweight("bold")
    ax.title.set_fontfamily(BASE_FONT)
    ax.xaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontfamily(BASE_FONT)
    ax.yaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontfamily(BASE_FONT)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontweight("bold")
        tick_label.set_fontfamily(BASE_FONT)


def to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text == "--":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def compute_ratio(bv_pre: float, bv_post: float) -> float:
    if abs(bv_pre) < 1e-12:
        return 1.0
    return max(0.0, min(1.0, (bv_pre - bv_post) / bv_pre))


def load_rows(data_path: Path, drop_breakdown: bool, breakdown_threshold: float) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    invalid_count = 0
    breakdown_count = 0

    with data_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = [*FEATURE_NAMES, *TARGET_COLUMNS]
        missing = [column for column in required if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        for raw_row in reader:
            parsed = {column: to_float(raw_row.get(column)) for column in required}
            if any(value is None for value in parsed.values()):
                invalid_count += 1
                continue

            row = {column: float(value) for column, value in parsed.items()}
            row["ratio"] = compute_ratio(row["BV_Pre"], row["BV_Post"])
            if drop_breakdown and row["ratio"] >= breakdown_threshold:
                breakdown_count += 1
                continue
            rows.append(row)

    print(f"Loaded {len(rows)} valid rows.")
    if invalid_count:
        print(f"Dropped {invalid_count} rows with invalid numeric values.")
    if drop_breakdown:
        print(f"Dropped {breakdown_count} rows with ratio >= {breakdown_threshold}.")
    else:
        print("Kept ratio=1 breakdown samples for prediction and plotting.")

    if not rows:
        raise ValueError("No rows remain after cleaning/filtering.")
    return rows


def predict_rows(rows: List[Dict[str, float]], predictor: LdmosPredictor) -> None:
    for row in rows:
        params = [row[name] for name in FEATURE_NAMES]
        prediction = predictor.predict(params).to_dict()
        row["pred_BV_Pre"] = prediction["BV_Pre"]
        row["pred_BV_Post"] = prediction["BV_Post"]
        row["pred_ratio"] = prediction[TARGET_LABEL]
        row["err_BV_Pre"] = row["pred_BV_Pre"] - row["BV_Pre"]
        row["err_BV_Post"] = row["pred_BV_Post"] - row["BV_Post"]
        row["err_ratio"] = row["pred_ratio"] - row["ratio"]


def values(rows: Iterable[Dict[str, float]], key: str) -> np.ndarray:
    return np.array([row[key] for row in rows], dtype=float)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    error = y_pred - y_true
    mse = float(np.mean(error**2))
    mae = float(np.mean(np.abs(error)))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / denominator if denominator > 0 else 0.0
    return {
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
    }


def parity_plot(ax, y_true: np.ndarray, y_pred: np.ndarray, label: str, metrics: Dict[str, float]) -> None:
    ax.scatter(y_true, y_pred, s=18, alpha=0.68, edgecolors="none", color="#1769aa")
    lower = min(float(np.min(y_true)), float(np.min(y_pred)))
    upper = max(float(np.max(y_true)), float(np.max(y_pred)))
    pad = (upper - lower) * 0.06 if upper > lower else 1.0
    lower -= pad
    upper += pad
    ax.plot([lower, upper], [lower, upper], color="#d62728", linewidth=1.4, linestyle="--")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel(f"真实值 {label}")
    ax.set_ylabel(f"预测值 {label}")
    ax.set_title(label, fontweight="bold", fontfamily=BASE_FONT)
    ax.text(
        0.04,
        0.96,
        f"MAE={metrics['mae']:.4g}\nRMSE={metrics['rmse']:.4g}\nR2={metrics['r2']:.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        fontweight="bold",
        fontfamily=BASE_FONT,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )
    ax.grid(True, alpha=0.24)
    bold_axis_text(ax)


def residual_plot(ax, y_true: np.ndarray, y_pred: np.ndarray, label: str) -> None:
    residual = y_pred - y_true
    ax.hist(residual, bins=28, color="#1769aa", alpha=0.78, edgecolor="white")
    ax.axvline(0, color="#d62728", linewidth=1.3, linestyle="--")
    ax.set_xlabel(f"{label} 预测误差")
    ax.set_ylabel("样本数量")
    ax.set_title(label, fontweight="bold", fontfamily=BASE_FONT)
    ax.grid(True, axis="y", alpha=0.24)
    bold_axis_text(ax)


def save_prediction_table(rows: List[Dict[str, float]], output_path: Path) -> None:
    columns = [
        *FEATURE_NAMES,
        "BV_Pre",
        "BV_Post",
        "ratio",
        "pred_BV_Pre",
        "pred_BV_Post",
        "pred_ratio",
        "err_BV_Pre",
        "err_BV_Post",
        "err_ratio",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row[column] for column in columns} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BV degradation prediction figures with the packaged PhysHGT model.")
    parser.add_argument("--data", default=str(ROOT / "SLDMOS_TID.csv"), help="Path to SLDMOS_TID.csv")
    parser.add_argument("--output-dir", default=str(ROOT / "figures_new"), help="Directory for output figures")
    parser.add_argument("--drop-breakdown", action="store_true", help="Drop ratio close to 1 before prediction")
    parser.add_argument("--breakdown-threshold", type=float, default=0.999)
    args = parser.parse_args()

    apply_plot_style()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(Path(args.data), args.drop_breakdown, args.breakdown_threshold)
    predictor = LdmosPredictor()
    predict_rows(rows, predictor)

    metrics = {
        "BV_Pre": compute_metrics(values(rows, "BV_Pre"), values(rows, "pred_BV_Pre")),
        "BV_Post": compute_metrics(values(rows, "BV_Post"), values(rows, "pred_BV_Post")),
        "ratio": compute_metrics(values(rows, "ratio"), values(rows, "pred_ratio")),
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), constrained_layout=True)
    parity_plot(axes[0], values(rows, "BV_Pre"), values(rows, "pred_BV_Pre"), "BV_Pre", metrics["BV_Pre"])
    parity_plot(axes[1], values(rows, "BV_Post"), values(rows, "pred_BV_Post"), "BV_Post", metrics["BV_Post"])
    parity_plot(axes[2], values(rows, "ratio"), values(rows, "pred_ratio"), "ratio", metrics["ratio"])
    fig.suptitle("真实值与预测值对比", fontsize=14, fontweight="bold", fontfamily=TITLE_FONT)
    fig.savefig(output_dir / "prediction_parity.png", bbox_inches="tight")
    fig.savefig(output_dir / "prediction_parity.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.0), constrained_layout=True)
    residual_plot(axes[0], values(rows, "BV_Pre"), values(rows, "pred_BV_Pre"), "BV_Pre")
    residual_plot(axes[1], values(rows, "BV_Post"), values(rows, "pred_BV_Post"), "BV_Post")
    residual_plot(axes[2], values(rows, "ratio"), values(rows, "pred_ratio"), "ratio")
    fig.suptitle("预测误差分布", fontsize=14, fontweight="bold", fontfamily=TITLE_FONT)
    fig.savefig(output_dir / "prediction_residuals.png", bbox_inches="tight")
    fig.savefig(output_dir / "prediction_residuals.pdf", bbox_inches="tight")
    plt.close(fig)

    save_prediction_table(rows, output_dir / "prediction_table.csv")
    with (output_dir / "plot_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved figures and tables to: {output_dir}")


if __name__ == "__main__":
    main()
