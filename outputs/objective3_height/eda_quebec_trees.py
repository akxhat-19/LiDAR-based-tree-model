"""Explore the Quebec Trees annotations used for Objective 3."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle


DATA = Path(r"C:\data\quebec_trees")
OUT = Path(__file__).resolve().parent / "eda"
SPLITS = ("train", "valid", "test")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cat_doc = json.loads((DATA / "quebec_trees_categories.json").read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in cat_doc.get("categories", [])}
    heights: dict[str, list[float]] = defaultdict(list)
    labels: dict[str, Counter] = defaultdict(Counter)
    sites: dict[str, Counter] = defaultdict(Counter)
    missing_labels = missing_images = 0
    example = None

    for split in SPLITS:
        for manifest in sorted(DATA.rglob(f"*rgb*coco_sf1p0_{split}.json")):
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            images = {im["id"]: im for im in doc.get("images", [])}
            site = manifest.parent.parent.name
            for ann in doc.get("annotations", []):
                attrs = ann.get("other_attributes") or {}
                value = attrs.get("chm_p99_b10")
                if value is None:
                    missing_labels += 1
                    continue
                im = images.get(ann.get("image_id"))
                path = manifest.parent / "tiles" / split / (im["file_name"] if im else "")
                if not im or not path.is_file():
                    missing_images += 1
                    continue
                h = float(value)
                heights[split].append(h)
                labels[split][categories.get(ann.get("category_id"), "Unknown")] += 1
                sites[split][site] += 1
                if example is None and split == "train":
                    example = (path, ann["bbox"], h, categories.get(ann.get("category_id"), "Unknown"))

    colors = {"train": "#3b82f6", "valid": "#f59e0b", "test": "#10b981"}
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    fig.suptitle("Quebec Trees: exploratory data analysis", fontsize=18, fontweight="bold")

    ax = axes[0, 0]
    bins = np.arange(0, 32, 1)
    for split in SPLITS:
        ax.hist(heights[split], bins=bins, alpha=0.52, color=colors[split], label=f"{split} (n={len(heights[split]):,})")
    ax.set(title="LiDAR canopy-height labels", xlabel="CHM P99 height (m)", ylabel="Tree count")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[0, 1]
    ax.boxplot([heights[s] for s in SPLITS], tick_labels=[s.title() for s in SPLITS], showfliers=False,
               patch_artist=True, medianprops={"color": "#111827", "linewidth": 1.5},
               boxprops={"facecolor": "#bfdbfe", "edgecolor": "#64748b"},
               whiskerprops={"color": "#64748b"}, capprops={"color": "#64748b"})
    ax.set(title="Height spread by split", ylabel="CHM P99 height (m)")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 0]
    top = labels["train"].most_common(12)
    names = [name for name, _ in top][::-1]
    counts = [count for _, count in top][::-1]
    ax.barh(names, counts, color="#3b82f6")
    ax.set(title="Most common tree categories in training", xlabel="Tree count")
    ax.grid(axis="x", alpha=0.2)

    ax = axes[1, 1]
    if example:
        path, bbox, h, category = example
        with rasterio.open(path) as src:
            rgb = np.moveaxis(src.read(indexes=[1, 2, 3]), 0, -1)
        ax.imshow(rgb)
        x, y, w, ht = bbox
        ax.add_patch(Rectangle((x, y), w, ht, fill=False, linewidth=2, edgecolor="#ef4444"))
        ax.set_title(f"Example RGB crown: {category}\nLiDAR CHM P99 = {h:.2f} m")
        ax.set_axis_off()

    fig.savefig(OUT / "quebec_trees_eda.png", dpi=180, facecolor="white")
    plt.close(fig)

    summary = {"dataset": "BIRCH-Trees Quebec Trees", "target": "chm_p99_b10, meters", "missing_height_labels": missing_labels,
               "missing_rgb_tiles": missing_images, "splits": {}}
    for split in SPLITS:
        values = np.asarray(heights[split], dtype=np.float64)
        summary["splits"][split] = {
            "n_trees": int(values.size), "mean_m": float(values.mean()), "median_m": float(np.median(values)),
            "std_m": float(values.std(ddof=1)), "min_m": float(values.min()), "p95_m": float(np.percentile(values, 95)),
            "max_m": float(values.max()), "categories": len(labels[split]), "sites": dict(sites[split]),
        }
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Plot: {OUT / 'quebec_trees_eda.png'}")


if __name__ == "__main__":
    main()
