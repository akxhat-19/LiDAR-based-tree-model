"""Interactive Streamlit dashboard for the saved tree-height test predictions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


HERE = Path(__file__).resolve().parent
PREDICTIONS_PATH = HERE / "test_predictions.csv"
METRICS_PATH = HERE / "metrics.json"

st.set_page_config(page_title="Tree Height Model | Test Evaluation", page_icon="🌲", layout="wide")


@st.cache_data
def load_artifacts() -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(PREDICTIONS_PATH)
    metrics_doc = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    frame["actual_chm_p99_m"] = pd.to_numeric(frame["actual_chm_p99_m"], errors="coerce")
    frame["predicted_height_m"] = pd.to_numeric(frame["predicted_height_m"], errors="coerce")
    frame = frame.dropna(subset=["actual_chm_p99_m", "predicted_height_m"]).copy()
    frame["error_m"] = frame["predicted_height_m"] - frame["actual_chm_p99_m"]
    frame["absolute_error_m"] = frame["error_m"].abs()
    return frame, metrics_doc


def calculate_metrics(frame: pd.DataFrame) -> dict[str, float]:
    actual = frame["actual_chm_p99_m"].to_numpy(dtype=float)
    predicted = frame["predicted_height_m"].to_numpy(dtype=float)
    error = predicted - actual
    denom = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / denom) if denom > 0 else float("nan"),
        "bias": float(np.mean(error)),
        "within_1": float(np.mean(np.abs(error) <= 1) * 100),
        "within_2": float(np.mean(np.abs(error) <= 2) * 100),
        "within_3": float(np.mean(np.abs(error) <= 3) * 100),
    }


def main() -> None:
    if not PREDICTIONS_PATH.exists() or not METRICS_PATH.exists():
        st.error("Evaluation files are missing. Run evaluate_model.py first.")
        st.stop()

    frame, metrics_doc = load_artifacts()
    full_metrics = metrics_doc["model"]
    baseline_metrics = metrics_doc["training_mean_baseline"]
    baseline_value = float(frame["actual_chm_p99_m"].mean() + baseline_metrics["mean_error_m_pred_minus_actual"])

    st.title("Tree height model evaluation")
    st.caption("Objective 3 · RGB to LiDAR CHM P99 height · Quebec Trees held-out test set")

    with st.sidebar:
        st.header("Filter test trees")
        height_bounds = st.slider(
            "LiDAR reference height (m)", 0.0, 30.0, (0.0, 30.0), 0.5,
            help="Keep trees within this reference-height range.",
        )
        error_top = max(1.0, float(np.ceil(frame["absolute_error_m"].max())))
        max_error = st.slider(
            "Maximum absolute error (m)", 0.0, error_top, error_top, 0.5,
            help="Hide predictions whose absolute error is above this value.",
        )
        st.divider()
        st.caption(f"Checkpoint: epoch {metrics_doc['checkpoint_epoch']} · {metrics_doc['device']}")
        st.caption(f"Complete test set: {len(frame):,} trees")

    filtered = frame[
        frame["actual_chm_p99_m"].between(height_bounds[0], height_bounds[1])
        & (frame["absolute_error_m"] <= max_error)
    ].copy()

    if filtered.empty:
        st.warning("No trees match these filters. Widen the height range or error limit.")
        st.stop()

    m = calculate_metrics(filtered)
    st.subheader(f"Filtered results · {len(filtered):,} of {len(frame):,} trees")
    cols = st.columns(5)
    cols[0].metric("MAE", f"{m['mae']:.2f} m", help="Average absolute prediction error; lower is better.")
    cols[1].metric("RMSE", f"{m['rmse']:.2f} m", help="Penalizes larger errors more strongly; lower is better.")
    cols[2].metric("R²", f"{m['r2']:.3f}", help="Variance explained relative to predicting the filtered test mean.")
    cols[3].metric("Mean error", f"{m['bias']:+.2f} m", help="Positive means over-prediction; negative means under-prediction.")
    cols[4].metric("Within 3 m", f"{m['within_3']:.1f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Predicted vs LiDAR reference")
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        scatter = ax.scatter(
            filtered["actual_chm_p99_m"], filtered["predicted_height_m"],
            c=filtered["absolute_error_m"], cmap="viridis", s=14, alpha=0.58, linewidths=0,
        )
        low = min(0.0, float(filtered["actual_chm_p99_m"].min()), float(filtered["predicted_height_m"].min()))
        high = max(float(filtered["actual_chm_p99_m"].max()), float(filtered["predicted_height_m"].max())) + 0.5
        ax.plot([low, high], [low, high], color="#dc2626", linestyle="--", linewidth=1.5, label="Perfect prediction")
        ax.set(xlim=(low, high), ylim=(low, high), xlabel="LiDAR reference (m)", ylabel="Model prediction (m)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper left")
        fig.colorbar(scatter, ax=ax, label="Absolute error (m)")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("#### Prediction errors")
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        ax.hist(filtered["error_m"], bins=36, color="#6366f1", alpha=0.82)
        ax.axvline(0, color="#111827", linewidth=1.4, label="No error")
        ax.axvline(m["bias"], color="#dc2626", linewidth=1.4, label=f"Mean error {m['bias']:+.2f} m")
        ax.set(xlabel="Prediction − LiDAR reference (m)", ylabel="Tree count")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    lower, upper = st.columns([1.4, 1])
    with lower:
        st.markdown("#### Error by reference-height band")
        bins = [0, 5, 10, 15, 20, 25, 30]
        bands = filtered.copy()
        bands["height_band_m"] = pd.cut(bands["actual_chm_p99_m"], bins=bins, right=False, include_lowest=True)
        summary = bands.groupby("height_band_m", observed=False).agg(
            trees=("error_m", "size"),
            mae_m=("absolute_error_m", "mean"),
            rmse_m=("error_m", lambda values: float(np.sqrt(np.mean(values**2))) if len(values) else np.nan),
            mean_error_m=("error_m", "mean"),
        ).reset_index()
        summary["height_band_m"] = summary["height_band_m"].astype(str)
        summary = summary[summary["trees"] > 0]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.bar(summary["height_band_m"], summary["mae_m"], color="#2563eb", alpha=0.85)
        ax.set(xlabel="LiDAR reference height (m)", ylabel="MAE (m)")
        ax.grid(axis="y", alpha=0.2)
        for i, row in summary.reset_index(drop=True).iterrows():
            ax.text(i, row["mae_m"], f"n={int(row['trees'])}", ha="center", va="bottom", fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.dataframe(summary.round(3), hide_index=True, use_container_width=True)

    with upper:
        st.markdown("#### Filtered metrics vs baseline")
        baseline = pd.DataFrame({
            "Metric": ["MAE (m)", "RMSE (m)", "R²", "Mean error (m)", "Within 1 m", "Within 2 m", "Within 3 m"],
            "Model": [m["mae"], m["rmse"], m["r2"], m["bias"], m["within_1"], m["within_2"], m["within_3"]],
        })
        baseline_actual = filtered["actual_chm_p99_m"].to_numpy(dtype=float)
        baseline_errors = baseline_value - baseline_actual
        denom = float(np.sum((baseline_actual - baseline_actual.mean()) ** 2))
        baseline_values = [
            float(np.mean(np.abs(baseline_errors))),
            float(np.sqrt(np.mean(baseline_errors**2))),
            float(1 - np.sum(baseline_errors**2) / denom) if denom > 0 else np.nan,
            float(np.mean(baseline_errors)),
            float(np.mean(np.abs(baseline_errors) <= 1) * 100),
            float(np.mean(np.abs(baseline_errors) <= 2) * 100),
            float(np.mean(np.abs(baseline_errors) <= 3) * 100),
        ]
        baseline["Training-mean baseline"] = baseline_values
        st.dataframe(baseline.round(3), hide_index=True, use_container_width=True)
        st.caption(f"Mean-baseline prediction: {baseline_value:.2f} m for every tree.")

    st.markdown("#### Individual test trees")
    sort_by = st.selectbox("Sort rows by", ["Largest absolute error", "Shortest reference height", "Tallest reference height"])
    if sort_by == "Largest absolute error":
        rows = filtered.sort_values("absolute_error_m", ascending=False)
    elif sort_by == "Shortest reference height":
        rows = filtered.sort_values("actual_chm_p99_m")
    else:
        rows = filtered.sort_values("actual_chm_p99_m", ascending=False)
    display = rows[["rgb_tile", "actual_chm_p99_m", "predicted_height_m", "error_m", "absolute_error_m"]].head(1000)
    st.dataframe(display.round(3), hide_index=True, use_container_width=True, height=360)
    st.download_button(
        "Download filtered predictions as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_tree_height_predictions.csv",
        mime="text/csv",
    )

    with st.expander("About these metrics"):
        st.markdown(
            "MAE and RMSE are measured in meters. Positive error means the model predicted too high; "
            "negative error means it predicted too low. R² is recomputed for the selected trees. "
            "The test trees are held out from model training. The full-set reference metrics were "
            f"MAE **{full_metrics['mae_m']:.2f} m**, RMSE **{full_metrics['rmse_m']:.2f} m**, "
            f"and R² **{full_metrics['r2']:.3f}**."
        )


main()
