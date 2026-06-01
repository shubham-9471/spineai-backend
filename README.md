# SpineAI Backend

This is the FastAPI backend for the SpineAI spinal MRI analysis system. It serves a 3D UNet model designed to analyze MRI slices and predict spinal keypoint heatmaps for injury detection.

## Setup & Installation

Ensure you have Python 3.8+ installed.

```bash
# Install dependencies
pip install -r requirements.txt
```

## Running Locally

You will need the trained weights file (`unet3d_model.pth`). Provide it via the `MODEL_PATH` environment variable.

```bash
# Run locally
MODEL_PATH=unet3d_model.pth uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. 
- **Swagger UI**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

## Testing

You can test the inference endpoint with a sample MRI image using `curl`:

```bash
# Test with curl
curl -X POST http://localhost:8000/analyze \
  -F "image=@your_mri.jpg" | python -m json.tool
```

## Deployment (Render)

To deploy this backend to Render or a similar platform:

1. **Environment Variables**: Set the `MODEL_PATH` environment variable to the path of your weights file (e.g., `unet3d_model.pth`).
2. **Model File**: Either commit `unet3d_model.pth` directly to the repository (if under file size limits, e.g. using Git LFS), or add a pre-build step to download it from an S3 bucket or cloud storage during deployment.
3. **Start Command**: Use `uvicorn main:app --host 0.0.0.0 --port 10000` as the start command (Render assigns the `PORT` dynamically, so just ensure it binds to `0.0.0.0`).
