"""Professor-ready Streamlit demo for tree-height evaluation and image inference."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import torch
from PIL import Image
from rasterio.io import MemoryFile

from model import HeightRegressor, prepare_crop


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
CHECKPOINT_PATH = ARTIFACTS / "best_height_model.pt"
PREDICTIONS_PATH = ARTIFACTS / "test_predictions.csv"
METRICS_PATH = ARTIFACTS / "metrics.json"
EVALUATION_FIGURE = ARTIFACTS / "model_test_evaluation.png"

st.set_page_config(page_title="Objective 3 | Tree Height Demo", page_icon="🌲", layout="wide")


@st.cache_data
def load_evaluation() -> tuple[pd.DataFrame, dict]:
    data = pd.read_csv(PREDICTIONS_PATH)
    metrics_doc = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    data["actual_chm_p99_m"] = pd.to_numeric(data["actual_chm_p99_m"], errors="coerce")
    data["predicted_height_m"] = pd.to_numeric(data["predicted_height_m"], errors="coerce")
    data = data.dropna(subset=["actual_chm_p99_m", "predicted_height_m"]).copy()
    data["tile_name"] = data["rgb_tile"].map(lambda path: Path(str(path)).name)
    data["error_m"] = data["predicted_height_m"] - data["actual_chm_p99_m"]
    data["absolute_error_m"] = data["error_m"].abs()
    return data, metrics_doc


@st.cache_resource
def load_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model = HeightRegressor()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / denominator) if denominator > 0 else float("nan"),
        "bias": float(np.mean(error)),
        "within3": float(np.mean(np.abs(error) <= 3) * 100),
    }


def decode_image(upload) -> np.ndarray:
    raw = upload.getvalue()
    if upload.name.lower().endswith((".tif", ".tiff")):
        try:
            with MemoryFile(raw) as mem:
                with mem.open() as src:
                    if src.count >= 3:
                        return np.moveaxis(src.read(indexes=[1, 2, 3]), 0, -1).astype(np.uint8)
                    band = src.read(1).astype(np.uint8)
                    return np.repeat(band[:, :, None], 3, axis=2)
        except Exception:
            pass
    with Image.open(upload) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def show_dashboard(data: pd.DataFrame, doc: dict) -> None:
    model_stats = doc["model"]
    baseline_stats = doc["training_mean_baseline"]
    st.header("Held-out test performance")
    st.caption(f"BIRCH-Trees Quebec Trees · {len(data):,} test trees · checkpoint epoch {doc['checkpoint_epoch']}")
    cards = st.columns(5)
    cards[0].metric("MAE", f"{model_stats['mae_m']:.2f} m", help="Average absolute height error; lower is better.")
    cards[1].metric("RMSE", f"{model_stats['rmse_m']:.2f} m", help="Penalizes larger errors more strongly; lower is better.")
    cards[2].metric("R²", f"{model_stats['r2']:.3f}", help="Variance explained compared with predicting the test mean.")
    cards[3].metric("Within 3 m", f"{model_stats['within_3m_pct']:.1f}%")
    cards[4].metric("Mean baseline MAE", f"{baseline_stats['mae_m']:.2f} m")

    if EVALUATION_FIGURE.exists():
        st.image(EVALUATION_FIGURE, caption="Prediction, residual, height-band, and baseline diagnostics")

    with st.expander("Inspect per-tree test errors"):
        cutoff = st.slider("Show trees with absolute error at least (m)", 0.0, 15.0, 0.0, 0.5)
        rows = data[data["absolute_error_m"] >= cutoff].sort_values("absolute_error_m", ascending=False)
        shown = rows[["tile_name", "actual_chm_p99_m", "predicted_height_m", "error_m", "absolute_error_m"]].head(1000)
        st.dataframe(shown.round(3), hide_index=True, use_container_width=True)
        st.download_button("Download test predictions", data=rows.to_csv(index=False).encode("utf-8"),
                           file_name="test_predictions.csv", mime="text/csv")


def show_picture_test() -> None:
    st.header("Try the model on a picture")
    st.write("Upload one RGB aerial/drone image. For a single centered tree, use the whole image; for a scene with multiple trees, enter the target crown box in pixels.")
    st.info("The model was trained on high-resolution Quebec UAV imagery. A phone close-up, satellite image, or very different camera scale may produce unreliable predictions.")

    upload = st.file_uploader("Choose an RGB image", type=["jpg", "jpeg", "png", "tif", "tiff"])
    if not upload:
        return

    try:
        rgb = decode_image(upload)
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
        return
    height, width = rgb.shape[:2]
    st.caption(f"Image size: {width} × {height} pixels")
    use_full_image = st.checkbox("This image contains one centered tree", value=True)
    if use_full_image:
        bbox = (0.0, 0.0, float(width), float(height))
    else:
        st.caption("Enter the crown rectangle as x, y, width, height, measured from the image's top-left corner.")
        cols = st.columns(4)
        x = cols[0].number_input("X", min_value=0, max_value=max(0, width - 1), value=0, step=1)
        y = cols[1].number_input("Y", min_value=0, max_value=max(0, height - 1), value=0, step=1)
        box_w = cols[2].number_input("Width", min_value=1, max_value=width, value=max(1, width // 2), step=1)
        box_h = cols[3].number_input("Height", min_value=1, max_value=height, value=max(1, height // 2), step=1)
        bbox = (float(x), float(y), float(box_w), float(box_h))

    ref_col, ref_box = st.columns([1, 2])
    has_reference = ref_col.checkbox("I have a LiDAR reference height")
    reference = ref_box.number_input("Reference height (m)", min_value=0.0, max_value=60.0, value=10.0, step=0.1, disabled=not has_reference)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb)
    x, y, box_w, box_h = bbox
    ax.add_patch(plt.Rectangle((x, y), box_w, box_h, fill=False, edgecolor="#ef4444", linewidth=2))
    ax.set_title("Image region used for the target tree")
    ax.set_axis_off()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    if st.button("Predict tree height", type="primary"):
        try:
            model, checkpoint = load_model()
            tensor = prepare_crop(rgb, bbox, int(checkpoint["image_size"]))
            with torch.no_grad():
                prediction = max(0.0, float(model(tensor).item()))
            st.success(f"Predicted LiDAR CHM P99 height: **{prediction:.2f} m**")
            if has_reference:
                error = prediction - reference
                st.metric("Absolute error", f"{abs(error):.2f} m", delta=f"{error:+.2f} m prediction − reference")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def main() -> None:
    missing = [p.name for p in [CHECKPOINT_PATH, PREDICTIONS_PATH, METRICS_PATH] if not p.exists()]
    if missing:
        st.error("Demo artifacts are missing: " + ", ".join(missing))
        st.stop()
    data, doc = load_evaluation()
    st.title("Objective 3 · Tree Height from RGB")
    st.caption("Estimate LiDAR canopy height from RGB imagery and review held-out test performance.")
    overview, try_picture = st.tabs(["Model results", "Test a picture"])
    with overview:
        show_dashboard(data, doc)
    with try_picture:
        show_picture_test()


main()
