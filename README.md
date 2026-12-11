# Krishi AI — Combined Farming Assistant

A single FastAPI application combining the Bengali, rule-based Krishi AI farming advisor with the tomato-leaf image classifier.

## Features
- Bengali farming chat and multi-agent advisory system (no LLM API key required).
- Symptom-based crop disease and pest diagnosis.
- Crop planning, sowing calendar, crop library, and cost/profit calculator.
- Tomato leaf photo diagnosis using the bundled ONNX model (10 output classes), with disease-specific next steps and prevention guidance from the Krishi knowledge base.
- One web interface and one deployment.

## Tomato photo diagnosis
Open the **ছবি দিয়ে টমেটো রোগ শনাক্ত** tab and upload a JPG/PNG image (maximum 10 MB). The model returns its top prediction, confidence, top three classes, immediate actions, and prevention recommendations. Early blight, late blight, bacterial leaf spot, Septoria-like leaf spot, TYLCV, mosaic virus, and spider mites are linked to the project's existing disease/pest knowledge. Leaf Mold and Target Spot receive clearly labelled general care guidance because the knowledge base has no exact disease entry for those classes.

API: `POST /api/tomato/predict` (multipart form field `file`). Other endpoints: `/healthz`, `/api/meta`, `/api/chat`, `/api/diagnose`, `/api/plan`, `/api/calc`.

The tomato model uses ONNX Runtime CPU inference. The Krishi advisor is rule-based and uses its local knowledge base. Neither feature requires an external AI API key. The image model always chooses among its 10 classes, even for non-tomato images; its source notes say it was trained on lab-style single-leaf photos, so field-photo accuracy may be lower. Confidence below 70% is flagged. Confirm results with an agriculture officer.

## Run locally (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Deploy on Render
Push this folder to GitHub, then choose **New + → Blueprint** in Render and select the repository. Render reads `render.yaml`.

## Main structure
`app.py`, `krishi/agents.py`, `krishi/knowledge.py`, `model/labels.json`, `model/tomato_leaf_model.onnx`, `static/index.html`, `test_krishi.py`.

Agricultural guidance is general for Bangladesh; confirm local recommendations with the Upazila Agriculture Office or Krishi Call Centre 16123.
