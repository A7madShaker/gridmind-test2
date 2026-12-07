# GridMind Waveform AI Service
---
title: GridMind Waveform AI
emoji: ⚡
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---
## Folder Structure
- `main.py`: FastAPI server exposing `/health` and `/api/v1/ai/waveform-analyze`.
- `services/waveform_service.py`: Feature extraction, Detection -> Classification pipeline, physics check, and OR incident grouping.
- `models/`: Place your downloaded `gridmind_waveform_bundle.joblib` file inside this folder.
- `requirements.txt`: Python dependencies.

## Setup & Run (Windows PowerShell)
1. Copy `gridmind_waveform_bundle.joblib` into the `models/` folder.
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the server:
   ```powershell
   uvicorn main:app --reload --port 8000
   ```
4. Open `http://127.0.0.1:8000/docs` in your browser to upload a waveform CSV and test.
