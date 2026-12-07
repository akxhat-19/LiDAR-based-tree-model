"""Predict one tree's LiDAR-derived canopy height from an RGB GeoTIFF crop."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.windows import Window

from train_height import HeightRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="RGB GeoTIFF tile")
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Target tree crown box in tile pixels, e.g. --bbox 120 80 220 260")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "full_run" / "best_height_model.pt")
    args = parser.parse_args()

    x, y, w, h = args.bbox
    if not all(math.isfinite(v) for v in args.bbox) or w <= 0 or h <= 0:
        raise ValueError("Bounding box values must be finite, with positive width and height")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    image_size = int(checkpoint["image_size"])
    with rasterio.open(args.image) as src:
        cx, cy = x + w / 2.0, y + h / 2.0
        side = max(w, h) * 1.35
        left = max(0, int(math.floor(cx - side / 2.0)))
        top = max(0, int(math.floor(cy - side / 2.0)))
        right = min(src.width, int(math.ceil(cx + side / 2.0)))
        bottom = min(src.height, int(math.ceil(cy + side / 2.0)))
        if right <= left or bottom <= top:
            raise ValueError("The bounding box does not overlap the image")
        crop = src.read(indexes=[1, 2, 3], window=Window(left, top, right - left, bottom - top))
    crop = np.moveaxis(crop, 0, -1)
    crop = np.clip(crop, 0, 255).astype(np.uint8, copy=False)
    image = Image.fromarray(crop, mode="RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 0))).unsqueeze(0).to(device)

    model = HeightRegressor().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.no_grad():
        height_m = float(model(tensor).clamp_min(0).item())
    print(json.dumps({
        "predicted_chm_p99_height_m": round(height_m, 3),
        "image": str(args.image),
        "bbox_xywh_pixels": args.bbox,
        "device": str(device),
    }, indent=2))


if __name__ == "__main__":
    main()
