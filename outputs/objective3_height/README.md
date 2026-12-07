# Objective 3: tree height from RGB imagery

This local workflow trains a compact convolutional regressor on the **BIRCH-Trees Quebec Trees** split in `C:\data\quebec_trees`. It uses each tree's RGB GeoTIFF crop as input and the annotation field `chm_p99_b10` as the target. That value is the 99th percentile canopy height derived from the LiDAR canopy height model (CHM), in meters.

The workflow reads the COCO JSON manifests and RGB tiles only. It does not copy or upload the dataset, and it does not need to read the DSM GeoTIFFs because the LiDAR-derived target is already recorded in the annotations. The other BIRCH subsets (BCI and Quebec Plantations) are not mixed into this first model so the initial evaluation stays within one forest type.

## Run from the project workspace

```powershell
cd C:\Users\hacks\Documents\Codex\2026-11-26\how-x20
.\work\height_env\Scripts\python.exe outputs\objective3_height\train_height.py
```

The default run uses deterministic evenly sampled subsets (8,000 train, 1,500 validation, 1,500 test) to keep the local run manageable. Results are written to `outputs\objective3_height\full_run`. To train and evaluate on every official split, use:

```powershell
.\work\height_env\Scripts\python.exe outputs\objective3_height\train_height.py --max-train 0 --max-valid 0 --max-test 0
```

The script automatically uses CUDA if the installed PyTorch build and NVIDIA driver support it; otherwise it runs on CPU. Outputs are `best_height_model.pt`, `latest_height_model.pt`, `training_log.csv`, and `metrics.json` in the output folder. Periodic checkpoints allow recovery if a long run is interrupted.

## Result from this local run

The run used 8,000 train, 1,500 validation, and 1,500 held-out test trees for 5 epochs on CPU. The selected checkpoint (epoch 5) scored 2.45 m validation MAE. Held-out test performance was 2.74 m MAE, 3.36 m RMSE, and R-squared 0.455. A constant predictor using the training-set mean scored 5.05 m MAE on the same test sample. See `full_run\metrics.json` and `full_run\training_log.csv` for the recorded metrics and epoch history.

## What the model does

- Reads RGB bands 1-3 from 512 x 512 GeoTIFF tiles; the constant alpha band is ignored.
- Uses the COCO crown bounding box to crop the target tree with surrounding context, then resizes the crop to 128 x 128.
- Applies flips and right-angle rotations during training.
- Trains a small residual CNN to predict one height in meters per tree.
- Selects the checkpoint using validation MAE, then reports held-out test MAE, RMSE, and R-squared alongside a training-mean baseline.

The subset caps can be changed from the command line. For research reporting, compare full-split results and document that the test split includes a different zone, which makes it a useful check on transfer across sites.

## Predict one tree

Provide the RGB tile and the tree crown bounding box in pixel coordinates. In a complete pipeline, the detector from Objective 1 can provide this box.

```powershell
.\work\height_env\Scripts\python.exe outputs\objective3_height\predict_height.py `
  --image "C:\path\to\rgb_tile.tif" --bbox 120 80 220 260
```

By default, prediction uses `full_run\best_height_model.pt`. The output is one tree's predicted `chm_p99_b10` height in meters.

## Open the presentation-ready Streamlit demo

The self-contained demo is in `outputs\objective3_height\streamlit_demo`. It includes the model checkpoint, test predictions, metrics, and evaluation chart. Its **Model results** tab shows errors on the held-out test set; **Test a picture** lets someone upload an RGB image and request a prediction. It does not retrain the model.

```powershell
cd C:\Users\hacks\Documents\Codex\2026-11-26\how-x20
.\work\height_env\Scripts\python.exe -m streamlit run outputs\objective3_height\streamlit_demo\app.py
```

If using another Python environment, install `outputs\objective3_height\streamlit_demo\requirements.txt` first. In the **Test a picture** tab, upload one RGB aerial/drone image; for multi-tree scenes, enter the target crown box in pixels.

## Dependencies

Python 3.14, PyTorch, Rasterio, NumPy, and Pillow. The Codex workspace environment created for this run is in `work\height_env`; it is separate from the dataset folder.

## Dataset citation

Endres, J., Laliberté, E., Rolnick, D., & Ouaknine, A. *Estimating Individual Tree Height and Species from UAV Imagery* (BIRCH-Trees benchmark). See the [official dataset card](https://huggingface.co/datasets/jannikend/birch-trees) for benchmark details and source dataset citations. The benchmark and its subsets have their own licenses; retain the required attribution when presenting results.
