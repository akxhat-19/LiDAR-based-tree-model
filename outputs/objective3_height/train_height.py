"""Train an RGB-to-tree-height regression model on the BIRCH Quebec Trees data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.windows import Window
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class Sample:
    image_path: str
    bbox: tuple[float, float, float, float]
    height_m: float
    source_json: str


def collect_samples(data_root: Path, split: str) -> list[Sample]:
    """Read the RGB COCO manifests; height labels are precomputed LiDAR CHM P99."""
    result: list[Sample] = []
    manifests = sorted(data_root.rglob(f"*rgb*coco_sf1p0_{split}.json"))
    if not manifests:
        raise FileNotFoundError(f"No RGB COCO manifests found for split {split!r} under {data_root}")
    for manifest in manifests:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        images = {item["id"]: item for item in doc.get("images", [])}
        for ann in doc.get("annotations", []):
            attrs = ann.get("other_attributes") or {}
            height = attrs.get("chm_p99_b10")
            image = images.get(ann.get("image_id"))
            if height is None or image is None:
                continue
            image_path = manifest.parent / "tiles" / split / image["file_name"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Image listed in {manifest} is missing: {image_path}")
            bbox = tuple(float(v) for v in ann["bbox"])
            if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
                continue
            result.append(Sample(str(image_path), bbox, float(height), str(manifest)))
    if not result:
        raise ValueError(f"No valid height examples found for split {split!r}")
    return result


def limit_evenly(samples: list[Sample], limit: int | None) -> list[Sample]:
    if limit is None or limit <= 0 or len(samples) <= limit:
        return samples
    ids = np.linspace(0, len(samples) - 1, num=limit, dtype=np.int64)
    return [samples[int(i)] for i in ids]


class TreeHeightDataset(Dataset):
    def __init__(self, samples: list[Sample], image_size: int, augment: bool):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        with rasterio.open(sample.image_path) as src:
            x, y, w, h = sample.bbox
            cx, cy = x + w / 2.0, y + h / 2.0
            side = max(w, h) * 1.35
            left = max(0, int(math.floor(cx - side / 2.0)))
            top = max(0, int(math.floor(cy - side / 2.0)))
            right = min(src.width, int(math.ceil(cx + side / 2.0)))
            bottom = min(src.height, int(math.ceil(cy + side / 2.0)))
            if right <= left or bottom <= top:
                left, top, right, bottom = 0, 0, src.width, src.height
            crop = src.read(indexes=[1, 2, 3], window=Window(left, top, right - left, bottom - top))
        crop = np.moveaxis(crop, 0, -1)
        crop = np.clip(crop, 0, 255).astype(np.uint8, copy=False)
        image = Image.fromarray(crop, mode="RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            image = image.rotate(90 * random.randrange(4))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 0)))
        return tensor, torch.tensor(sample.height_m, dtype=torch.float32)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels))
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + residual)


class HeightRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, 2), ResidualBlock(64, 64),
            ResidualBlock(64, 128, 2), ResidualBlock(128, 128),
            ResidualBlock(128, 192, 2), ResidualBlock(192, 192),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "mae_m": float(np.mean(np.abs(errors))),
        "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "r2": float(1.0 - np.sum(errors ** 2) / denominator) if denominator > 0 else float("nan"),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    actual, predicted = [], []
    for x, y in loader:
        pred = model(x.to(device)).clamp_min(0).cpu().numpy()
        actual.append(y.numpy())
        predicted.append(pred)
    y_true = np.concatenate(actual)
    y_pred = np.concatenate(predicted)
    return metrics(y_true, y_pred), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"C:\data\quebec_trees"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "full_run")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-train", type=int, default=8000, help="Evenly sampled cap; use 0 for every training tile")
    parser.add_argument("--max-valid", type=int, default=1500, help="Evenly sampled cap; use 0 for the full validation set")
    parser.add_argument("--max-test", type=int, default=1500, help="Evenly sampled cap; use 0 for the full test set")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-op threads; ignored by CUDA")
    parser.add_argument("--resume", type=Path, default=None, help="Resume weights and optimizer from a saved checkpoint")
    parser.add_argument("--reset-best", action="store_true",
                        help="When resuming on a new split size, score the starting checkpoint on the current validation split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    train = limit_evenly(collect_samples(args.data_root, "train"), args.max_train)
    valid = limit_evenly(collect_samples(args.data_root, "valid"), args.max_valid)
    test = limit_evenly(collect_samples(args.data_root, "test"), args.max_test)
    print(f"Samples: train={len(train)}, valid={len(valid)}, test={len(test)}", flush=True)
    train_loader = DataLoader(TreeHeightDataset(train, args.image_size, True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    valid_loader = DataLoader(TreeHeightDataset(valid, args.image_size, False), batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(TreeHeightDataset(test, args.image_size, False), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = HeightRegressor().to(device)
    train_mean = float(np.mean([s.height_m for s in train]))
    with torch.no_grad():
        model.head[-1].bias.fill_(train_mean)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    best_valid = float("inf")
    best_path = args.output_dir / "best_height_model.pt"
    latest_path = args.output_dir / "latest_height_model.pt"
    start_epoch = 1
    if args.resume:
        resume = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume["model_state"])
        if "optimizer_state" in resume:
            optimizer.load_state_dict(resume["optimizer_state"])
        if "scheduler_state" in resume:
            scheduler.load_state_dict(resume["scheduler_state"])
        start_epoch = int(resume.get("epoch", 0)) + 1
        best_valid = float(resume.get("best_valid_mae", float("inf")))
        print(f"Resuming from epoch {start_epoch - 1}, batch {resume.get('batch', 'complete')}", flush=True)
        if args.reset_best:
            initial_metrics, _, _ = evaluate(model, valid_loader, device)
            best_valid = initial_metrics["mae_m"]
            torch.save({"model_state": model.state_dict(), "epoch": start_epoch - 1,
                        "valid_metrics": initial_metrics, "image_size": args.image_size,
                        "model": "HeightRegressor", "target": "chm_p99_b10 meters"}, best_path)
            print(f"Starting checkpoint on current validation split: MAE={best_valid:.3f} m", flush=True)
    log_path = args.output_dir / "training_log.csv"
    with log_path.open("a" if args.resume else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_smooth_l1", "valid_mae_m", "valid_rmse_m", "valid_r2", "seconds"])
        if not args.resume or log_path.stat().st_size == 0:
            writer.writeheader()
            f.flush()
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.time()
            model.train()
            loss_sum, seen = 0.0, 0
            for batch_i, (x, y) in enumerate(train_loader, start=1):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = model(x)
                loss = nn.functional.smooth_l1_loss(pred, y)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * y.shape[0]
                seen += y.shape[0]
                if batch_i % 10 == 0:
                    print(f"  epoch {epoch}: {seen}/{len(train)} examples", flush=True)
                    torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                                "scheduler_state": scheduler.state_dict(), "epoch": epoch,
                                "batch": batch_i, "best_valid_mae": best_valid,
                                "image_size": args.image_size, "model": "HeightRegressor",
                                "target": "chm_p99_b10 meters"}, latest_path)
            val_metrics, _, _ = evaluate(model, valid_loader, device)
            train_loss = loss_sum / max(seen, 1)
            scheduler.step(val_metrics["mae_m"])
            elapsed = time.time() - started
            row = {"epoch": epoch, "train_smooth_l1": train_loss, "valid_mae_m": val_metrics["mae_m"],
                   "valid_rmse_m": val_metrics["rmse_m"], "valid_r2": val_metrics["r2"], "seconds": elapsed}
            writer.writerow(row)
            f.flush()
            print("Epoch {epoch}: train SmoothL1={train_smooth_l1:.3f}, validation MAE={valid_mae_m:.3f} m, "
                  "RMSE={valid_rmse_m:.3f} m, R2={valid_r2:.3f}, {seconds:.0f}s".format(**row), flush=True)
            if val_metrics["mae_m"] < best_valid:
                best_valid = val_metrics["mae_m"]
                torch.save({"model_state": model.state_dict(), "epoch": epoch,
                            "valid_metrics": val_metrics, "image_size": args.image_size,
                            "model": "HeightRegressor", "target": "chm_p99_b10 meters"}, best_path)
            torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "epoch": epoch,
                        "batch": "complete", "best_valid_mae": best_valid,
                        "image_size": args.image_size, "model": "HeightRegressor",
                        "target": "chm_p99_b10 meters"}, latest_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics, y_true, y_pred = evaluate(model, test_loader, device)
    test_baseline = np.full_like(y_true, train_mean)
    baseline_metrics = metrics(y_true, test_baseline)
    result = {
        "objective": "RGB-to-tree-height regression",
        "dataset": "BIRCH-Trees Quebec Trees",
        "target": "chm_p99_b10 (99th-percentile canopy height from LiDAR CHM), meters",
        "device": str(device), "image_size": args.image_size, "best_epoch": checkpoint["epoch"],
        "counts": {"train": len(train), "valid": len(valid), "test": len(test)},
        "validation_at_best_epoch": checkpoint["valid_metrics"],
        "test_metrics": test_metrics,
        "test_train_mean_baseline": baseline_metrics,
        "limitation": "This run uses the configured deterministic subset caps. Set all --max-* values to 0 for full official splits.",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Final held-out test metrics:", json.dumps(result, indent=2), flush=True)
    print(f"Saved checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
