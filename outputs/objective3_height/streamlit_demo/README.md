# Objective 3 Streamlit demo

This folder is a portable demo of the trained RGB-to-tree-height model. It contains the model checkpoint, full held-out test predictions, evaluation metrics, and the Streamlit app. The app does not retrain the model.

## Run locally

From PowerShell:

```powershell
cd C:\Users\hacks\Documents\Codex\2026-11-26\how-x20\outputs\objective3_height\streamlit_demo
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For this Codex workspace, use the existing environment instead of plain `python`:

```powershell
cd C:\Users\hacks\Documents\Codex\2026-11-26\how-x20
.\work\height_env\Scripts\python.exe -m streamlit run outputs\objective3_height\streamlit_demo\app.py
```

Streamlit opens the dashboard in your browser. Stop it from the terminal with Ctrl+C.

## Show model results

The **Model results** tab shows held-out MAE, RMSE, R-squared, within-3-meter rate, a training-mean baseline, test diagnostics, and per-tree errors. Use the table to sort or export the test predictions.

## Test a picture

In **Test a picture**, upload a JPG, PNG, or TIFF. If the image contains one centered tree, keep the full-image option checked. For a scene with several trees, uncheck it and enter the target crown's bounding rectangle in pixels (`x`, `y`, `width`, `height`, from the top-left). Press **Predict tree height** to get a height estimate in meters. If a LiDAR reference is available, enter it to display the error.

The model was trained and evaluated on high-resolution Quebec drone RGB tiles, using tree-crown boxes. Use comparable aerial imagery for a meaningful demonstration; ordinary close-up or substantially different-resolution imagery is outside its training domain.
