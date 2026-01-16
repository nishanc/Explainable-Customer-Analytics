# Explainable Customer Segmentation (GMM + SHAP) — Streamlit App

## Run locally (Windows / PowerShell)
From this folder (`/app`):

```powershell
.\run_app.ps1
```

This will:
1) Create a `.venv` (if missing)
2) Install dependencies from `requirements.txt`
3) Launch Streamlit in a browser window

## Run manually (alternative)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\streamlit run app.py
```

## Notes
- Models are loaded from `artifacts/` and data from `data/dataset.csv`.
- If port 8501 is busy, stop the other Streamlit process or change the port in `run_app.ps1`.
