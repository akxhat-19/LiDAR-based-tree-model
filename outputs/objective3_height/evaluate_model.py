"""Evaluate the saved height model on every held-out Quebec Trees test example."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_height import HeightRegressor, TreeHeightDataset, collect_samples, metrics


BASE = Path(__file__).resolve().parent
DATA = Path(r"C:\data\quebec_trees")
CHECKPOINT = BASE / "full_dataset" / "best_height_model.pt"
OUT = BASE / "model_evaluation"


def detailed_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    err = predicted - actual
    abs_err = np.abs(err)
    result = metrics(actual, predicted)
    if np.std(actual) == 0 or np.std(predicted) == 0:
        pearson_r = None
    else:
        pearson_r = float(np.corrcoef(actual, predicted)[0, 1])
    result.update({
        "mean_error_m_pred_minus_actual": float(np.mean(err)),
        "median_absolute_error_m": float(np.median(abs_err)),
        "p90_absolute_error_m": float(np.percentile(abs_err, 90)),
        "within_1m_pct": float(np.mean(abs_err <= 1) * 100),
        "within_2m_pct": float(np.mean(abs_err <= 2) * 100),
        "within_3m_pct": float(np.mean(abs_err <= 3) * 100),
        "pearson_r": pearson_r,
    })
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    samples = collect_samples(DATA, "test")
    dataset = TreeHeightDataset(samples, int(checkpoint["image_size"]), augment=False)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    model = HeightRegressor().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    actual_parts, prediction_parts = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader, start=1):
            pred = model(x.to(device)).clamp_min(0).cpu().numpy()
            actual_parts.append(y.numpy())
            prediction_parts.append(pred)
            if i % 20 == 0:
                print(f"Evaluated {min(i * 64, len(dataset)):,}/{len(dataset):,} test trees", flush=True)
    actual = np.concatenate(actual_parts)
    predicted = np.concatenate(prediction_parts)
    model_metrics = detailed_metrics(actual, predicted)

    train_samples = collect_samples(DATA, "train")
    train_mean = float(np.mean([item.height_m for item in train_samples]))
    baseline = np.full_like(actual, train_mean)
    baseline_metrics = detailed_metrics(actual, baseline)

    edges = [0, 5, 10, 15, 20, 25, 30]
    band_rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (actual >= low) & (actual < high)
        if mask.any():
            band = detailed_metrics(actual[mask], predicted[mask])
            band_rows.append({"height_band_m": f"{low}-{high}", "n": int(mask.sum()),
                              "mae_m": band["mae_m"], "rmse_m": band["rmse_m"],
                              "mean_error_m_pred_minus_actual": band["mean_error_m_pred_minus_actual"]})

    metrics_doc = {
        "dataset": "BIRCH-Trees Quebec Trees",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "target": "chm_p99_b10 (LiDAR CHM P99 height), meters",
        "device": str(device),
        "test_count": len(actual),
        "model": model_metrics,
        "training_mean_baseline": baseline_metrics,
        "height_bands": band_rows,
        "interpretation": "MAE and RMSE are in meters. Positive mean error means over-prediction; negative means under-prediction.",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    with (OUT / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rgb_tile", "actual_chm_p99_m", "predicted_height_m", "error_m_pred_minus_actual", "absolute_error_m"])
        for sample, y, p in zip(samples, actual, predicted):
            writer.writerow([sample.image_path, float(y), float(p), float(p-y), float(abs(p-y))])

    fig, ax = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle(f"Height model evaluation — held-out test trees (n={len(actual):,})", fontsize=17, fontweight="bold")

    hb = ax[0, 0].hexbin(actual, predicted, gridsize=45, mincnt=1, cmap="Blues", bins="log")
    lo, hi = 0, max(float(np.max(actual)), float(np.max(predicted))) + 1
    ax[0, 0].plot([lo, hi], [lo, hi], color="#dc2626", linewidth=1.8, label="Perfect prediction")
    ax[0, 0].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="LiDAR reference height (m)", ylabel="Model prediction (m)",
                 title=f"Predicted vs actual  |  MAE {model_metrics['mae_m']:.2f} m")
    ax[0, 0].legend(frameon=False)
    fig.colorbar(hb, ax=ax[0, 0], label="Tree count (log scale)")
    ax[0, 0].grid(alpha=0.15)

    residual = predicted - actual
    ax[0, 1].hist(residual, bins=np.arange(-15, 15.5, 0.5), color="#6366f1", alpha=0.82)
    ax[0, 1].axvline(0, color="#111827", linewidth=1.5, label="No error")
    ax[0, 1].axvline(model_metrics["mean_error_m_pred_minus_actual"], color="#dc2626", linewidth=1.5,
                     label=f"Mean error {model_metrics['mean_error_m_pred_minus_actual']:.2f} m")
    ax[0, 1].set(xlabel="Prediction − LiDAR reference (m)", ylabel="Tree count", title="Residual error distribution")
    ax[0, 1].legend(frameon=False)
    ax[0, 1].grid(axis="y", alpha=0.15)

    ax[1, 0].scatter(actual, np.abs(residual), s=8, alpha=0.14, color="#2563eb", edgecolors="none",
                     label="Individual trees")
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    maes = [r["mae_m"] for r in band_rows]
    counts = [r["n"] for r in band_rows]
    ax2 = ax[1, 0].twinx()
    ax2.plot(centers[:len(maes)], maes, color="#dc2626", marker="o", linewidth=2, label="MAE by height band")
    ax2.set_ylabel("MAE by height band (m)", color="#b91c1c")
    ax[1, 0].set(xlabel="LiDAR reference height (m)", ylabel="Absolute error (m)", title="Error by tree height")
    ax[1, 0].grid(alpha=0.15)
    for row in band_rows:
        low, high = map(float, row["height_band_m"].split("-"))
        ax[1, 0].text((low + high) / 2, 0.98, f"n={row['n']}", transform=ax[1, 0].get_xaxis_transform(),
                      ha="center", va="top", fontsize=8, color="#334155")
    h1, l1 = ax[1, 0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1, 0].legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")

    ax[1, 1].axis("off")
    lines = [
        ["Metric", "Model", "Mean baseline"],
        ["MAE (m)", f"{model_metrics['mae_m']:.2f}", f"{baseline_metrics['mae_m']:.2f}"],
        ["RMSE (m)", f"{model_metrics['rmse_m']:.2f}", f"{baseline_metrics['rmse_m']:.2f}"],
        ["R²", f"{model_metrics['r2']:.3f}", f"{baseline_metrics['r2']:.3f}"],
        ["Mean error (m)", f"{model_metrics['mean_error_m_pred_minus_actual']:.2f}", f"{baseline_metrics['mean_error_m_pred_minus_actual']:.2f}"],
        ["Within 1 m", f"{model_metrics['within_1m_pct']:.1f}%", f"{baseline_metrics['within_1m_pct']:.1f}%"],
        ["Within 2 m", f"{model_metrics['within_2m_pct']:.1f}%", f"{baseline_metrics['within_2m_pct']:.1f}%"],
        ["Within 3 m", f"{model_metrics['within_3m_pct']:.1f}%", f"{baseline_metrics['within_3m_pct']:.1f}%"],
        ["90th pct abs error", f"{model_metrics['p90_absolute_error_m']:.2f} m", f"{baseline_metrics['p90_absolute_error_m']:.2f} m"],
    ]
    table = ax[1, 1].table(cellText=lines[1:], colLabels=lines[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.55)
    ax[1, 1].set_title("Held-out test metrics vs training-mean baseline", pad=18)

    fig.savefig(OUT / "model_test_evaluation.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(metrics_doc, indent=2), flush=True)
    print(f"Plot: {OUT / 'model_test_evaluation.png'}", flush=True)
    print(f"Per-tree predictions: {OUT / 'test_predictions.csv'}", flush=True)


if __name__ == "__main__":
    main()
