import os
import time
import logging
import numpy as np
import onnxruntime as ort
import cv2
import base64
import gdown
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="SpineAI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

MODEL_PATH    = os.environ.get("MODEL_PATH", "unet3d_model.onnx")
GDRIVE_FILE_ID = os.environ.get("1ku-8SLZPZDLeGpDQFZuo3oYBi-eap4D", "")
session = None


@app.on_event("startup")
async def load_model():
    global session

    if not os.path.exists(MODEL_PATH):
        if GDRIVE_FILE_ID:
            logger.info("Downloading ONNX model from Google Drive...")
            try:
                gdown.download(
                    f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}",
                    MODEL_PATH,
                    quiet=False
                )
                logger.info("Download complete.")
            except Exception as e:
                logger.error(f"Download failed: {e}")
                return
        else:
            logger.error("No model file and no GDRIVE_FILE_ID set.")
            return

    try:
        session = ort.InferenceSession(
            MODEL_PATH,
            providers=["CPUExecutionProvider"]
        )
        logger.info("ONNX model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load ONNX model: {e}")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": session is not None,
        "device": "cpu"
    }


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    start_time = time.time()

    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await image.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds 20MB limit.")

    if session is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server.")

    try:
        # ── Preprocess ────────────────────────────────────────────
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image.")

        img = cv2.resize(img, (224, 224)).astype(np.float32)
        img = (img - img.mean()) / (img.std() + 1e-6)

        # Stack 7 identical slices → shape (1, 1, 7, 224, 224)
        stack  = np.stack([img] * 7)
        tensor = stack[np.newaxis, np.newaxis, :, :, :].astype(np.float32)

        # ── ONNX Inference ────────────────────────────────────────
        outputs = session.run(["output"], {"input": tensor})
        pred    = outputs[0][0, 0, 3, :, :]  # middle slice

        # ── Normalize heatmap ─────────────────────────────────────
        heatmap_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
        confidence   = float(heatmap_norm.max())

        # ── Risk score ────────────────────────────────────────────
        hot_pixels   = (heatmap_norm > 0.5).sum()
        spread       = hot_pixels / heatmap_norm.size

        cy, cx       = np.unravel_index(heatmap_norm.argmax(), heatmap_norm.shape)
        center_y     = heatmap_norm.shape[0] / 2
        center_x     = heatmap_norm.shape[1] / 2
        max_dist     = np.sqrt(center_x**2 + center_y**2)
        eccentricity = np.sqrt((cy - center_y)**2 + (cx - center_x)**2) / max_dist

        raw_risk     = (confidence * 0.5) + (eccentricity * 0.3) + (spread * 0.2)
        risk_score   = round(float(np.clip(raw_risk * 100, 0.0, 100.0)), 1)

        prediction        = "Injury" if risk_score >= 45 else "Normal"
        confidence_status = "Verified" if confidence >= 0.6 else "Low Confidence"

        # ── Heatmap → base64 PNG ──────────────────────────────────
        hm_uint8  = (heatmap_norm * 255).astype(np.uint8)
        hm_color  = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
        _, buffer = cv2.imencode(".png", hm_color)
        heatmap_b64 = base64.b64encode(buffer).decode("utf-8")

        logger.info(
            f"Analyzed {image.filename} ({len(image_bytes)} bytes) "
            f"in {time.time()-start_time:.3f}s — Risk: {risk_score}%"
        )

        return {
            "prediction":        prediction,
            "risk_score":        risk_score,
            "confidence_status": confidence_status,
            "heatmap_image":     f"data:image/png;base64,{heatmap_b64}"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during analysis.")
