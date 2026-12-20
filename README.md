# VISION360 AI (core version)
## Run locally
Python 3.11: `pip install -r requirements.txt`, then `flask --app app run`. Tests: `pytest`.

## Deploy on Render Free
1. Upload the contents of this folder to a GitHub repository.
2. Create a PostgreSQL database (for example Supabase or Neon) and copy its connection URL.
3. In Render choose New > Blueprint, pick the repository and enter DATABASE_URL.
4. Open the site and register your organization, add a site, then upload a file.

## Optional settings
- PPE_MODEL_URL or PPE_MODEL_PATH: YOLOv8 detection model exported to ONNX (640 px) with classes such as Person, Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest. Use only a model you trust and are licensed to use.
- REQUIRED_PPE (default `helmet,vest`), MAX_FRAMES (default 30)
- SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM. Render's free web services may block SMTP ports, so email may fail there.

## What works and what does not
- Without a model: basic person counting only (low accuracy); PPE is reported as uncertain and no violations are raised.
- With a model: PPE status and incidents for the classes the model has.
- Not implemented: live CCTV, smoking/zone/machinery detection, tracking, background progress, password reset, charts, assistant, platform admin.
- Evidence is stored privately in the database. Uploads are deleted after analysis. No facial recognition.
- Free hosting has little memory and CPU; use small images and short clips.
