import os
import time
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch

from model import UNet3D
from inference import preprocess_image, compute_risk, heatmap_to_base64

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="SpineAI Backend")

# CORS — allow frontend on localhost:5173 (Vite) and any deployed domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Load model once at startup
MODEL_PATH = os.environ.get("MODEL_PATH", "unet3d_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None  # loaded in startup event

@app.on_event("startup")
async def load_model():
    global model

    gdrive_id = os.environ.get("GDRIVE_FILE_ID", "")

    if not os.path.exists(MODEL_PATH) and gdrive_id:
        logger.info("Model not found locally. Downloading from Google Drive...")

        import gdown

        gdown.download(
            f"https://drive.google.com/uc?id={gdrive_id}",
            MODEL_PATH,
            quiet=False
        )

    logger.info(f"Loading model from {MODEL_PATH} on {device}...")

    try:
        model = UNet3D(c=32)

        if os.path.exists(MODEL_PATH):
            state_dict = torch.load(MODEL_PATH, map_location=device)

            if list(state_dict.keys())[0].startswith("module."):
                state_dict = {k[7:]: v for k, v in state_dict.items()}

            model.load_state_dict(state_dict)

            logger.info("Model loaded successfully.")

        else:
            logger.warning(f"Model file {MODEL_PATH} not found.")

        model.to(device)
        model.eval()

    except Exception as e:
        logger.error(f"Failed to load model: {e}")

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device)
    }

@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    start_time = time.time()
    
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
    
    # Check file size up to 20MB
    MAX_FILE_SIZE = 20 * 1024 * 1024
    image_bytes = await image.read()
    file_size = len(image_bytes)
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds 20MB limit.")
        
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server.")

    try:
        # 1-3. Read, Resize, Normalize, Stack, Tensor
        input_tensor = preprocess_image(image_bytes).to(device)

        # 4. Run model
        with torch.no_grad():
            output = model(input_tensor)
            
        # 5. Extract middle slice heatmap (index 3 out of 7)
        # output shape: (1, 1, 7, 224, 224)
        pred_slice = output[0, 0, 3, :, :].cpu().numpy()
        
        # Normalize heatmap: (hm - hm.min()) / (hm.max() - hm.min() + 1e-6)
        hm_min = pred_slice.min()
        hm_max = pred_slice.max()
        heatmap_norm = (pred_slice - hm_min) / (hm_max - hm_min + 1e-6)
        
        confidence = float(heatmap_norm.max())
        
        # 6. compute_risk()
        risk_score, prediction, confidence_status = compute_risk(heatmap_norm, confidence)
        
        # 7. heatmap_to_base64()
        heatmap_image = heatmap_to_base64(heatmap_norm)
        
        inference_time = time.time() - start_time
        
        # Log request
        logger.info(f"Analyzed {image.filename} ({file_size} bytes) in {inference_time:.3f}s - Risk: {risk_score}")
        
        # 8. Return JSON
        return {
            "prediction": prediction,
            "risk_score": risk_score,
            "confidence_status": confidence_status,
            "heatmap_image": f"data:image/png;base64,{heatmap_image}"
        }
        
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during analysis.")
