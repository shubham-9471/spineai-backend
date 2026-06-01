import numpy as np
import cv2
import base64
import torch

IMG_SIZE = 224

def preprocess_image(image_bytes):
    # 1. Read image as grayscale
    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image data")
    
    # 2. Resize to (224, 224)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # 3. Normalize: (img - mean) / (std + 1e-6)
    img = img.astype(np.float32)
    mean = np.mean(img)
    std = np.std(img)
    img = (img - mean) / (std + 1e-6)
    
    # 4. Stack 7 copies of the same slice
    stack = np.stack([img] * 7, axis=0) # Shape: (7, 224, 224)
    
    # 5. Convert to tensor and unsqueeze to (1, 1, 7, 224, 224)
    tensor = torch.from_numpy(stack).unsqueeze(0).unsqueeze(0)
    return tensor

def compute_risk(heatmap_norm, confidence):
    """
    heatmap_norm: normalized heatmap (0-1), shape (224, 224)
    confidence: max value of normalized heatmap (0-1)
    Returns: risk_score (0-100), prediction label, confidence_status
    """
    # How spread out is the heatmap activation? (diffuse = uncertain = higher risk)
    threshold = 0.5
    hot_pixels = (heatmap_norm > threshold).sum()
    total_pixels = heatmap_norm.size
    spread = hot_pixels / total_pixels   # 0-1

    # Distance of peak from image center (off-center = more concerning)
    cy, cx = np.unravel_index(heatmap_norm.argmax(), heatmap_norm.shape)
    center_y, center_x = heatmap_norm.shape[0] / 2, heatmap_norm.shape[1] / 2
    max_dist = np.sqrt(center_x**2 + center_y**2)
    eccentricity = np.sqrt((cy - center_y)**2 + (cx - center_x)**2) / max_dist  # 0-1

    # Combine: high confidence + off-center + diffuse -> high risk
    raw_risk = (confidence * 0.5) + (eccentricity * 0.3) + (spread * 0.2)
    risk_score = round(float(raw_risk * 100), 1)
    risk_score = min(max(risk_score, 0.0), 100.0)

    prediction = "Injury" if risk_score >= 45 else "Normal"
    confidence_status = "Verified" if confidence >= 0.6 else "Low Confidence"

    return risk_score, prediction, confidence_status

def heatmap_to_base64(heatmap_norm):
    hm_uint8 = (heatmap_norm * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    _, buffer = cv2.imencode('.png', hm_color)
    return base64.b64encode(buffer).decode('utf-8')
