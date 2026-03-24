from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import torch
import cv2
import numpy as np
from pathlib import Path
import uuid
import json
from datetime import datetime
import asyncio
import aiofiles

from config import settings
from models import create_model, HybridFeatureExtractor
from preprocessing import RetinalPreprocessor
from explainability import ExplainabilityModule
from unet_model import UNet
import torch.nn.functional as F

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered Diabetic Retinopathy Screening System"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
classification_model = None
segmentation_model = None
preprocessor = None
explainability_module = None
device = None

# Pydantic models
class PredictionResponse(BaseModel):
    prediction_id: str
    image_name: str
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    processing_time: float
    timestamp: str

class ExplainabilityResponse(BaseModel):
    prediction_id: str
    gradcam_path: str
    lime_path: str
    integrated_gradients_path: str
    combined_visualization_path: str

class SegmentationResponse(BaseModel):
    prediction_id: str
    segmentation_mask_path: str
    lesion_area: float
    lesion_percentage: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    version: str

# DR class labels
DR_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR", 
    3: "Severe NPDR",
    4: "Proliferative DR"
}

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global classification_model, segmentation_model, preprocessor, explainability_module, device
    
    print("Starting DR Screening System...")
    
    # Set device
    device = torch.device(settings.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize preprocessor
    preprocessor = RetinalPreprocessor(
        image_size=settings.IMAGE_SIZE,
        use_clahe=settings.USE_CLAHE,
        use_retinex=settings.USE_MULTISCALE_RETINEX
    )
    
    # Load classification model
    try:
        classification_model = create_model(
            num_classes=settings.NUM_CLASSES,
            model_type="hybrid",
            use_lora=True
        )
        
        # Load weights if available
        model_path = settings.MODELS_DIR / f"{settings.MODEL_NAME}.pth"
        if model_path.exists():
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                classification_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                classification_model.load_state_dict(checkpoint)
            print(f"Loaded model weights from {model_path}")
        else:
            print("Warning: No pretrained weights found, using random initialization")
        
        classification_model = classification_model.to(device)
        classification_model.eval()
        
        # Initialize explainability module
        explainability_module = ExplainabilityModule(
            model=classification_model,
            device=str(device)
        )
        
    except Exception as e:
        print(f"Error loading classification model: {e}")
        classification_model = None
    
    # Load segmentation model
    try:
        segmentation_model = UNet(n_channels=3, n_classes=1)
        
        seg_model_path = settings.MODELS_DIR / "segmentation_model.pth"
        if seg_model_path.exists():
            segmentation_model.load_state_dict(torch.load(seg_model_path, map_location=device))
            print(f"Loaded segmentation model from {seg_model_path}")
        else:
            print("Warning: No segmentation model found")
        
        segmentation_model = segmentation_model.to(device)
        segmentation_model.eval()
        
    except Exception as e:
        print(f"Error loading segmentation model: {e}")
        segmentation_model = None
    
    print("Startup complete!")

@app.get("/", response_model=Dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Diabetic Retinopathy Screening System API",
        "version": settings.APP_VERSION,
        "endpoints": {
            "health": "/health",
            "predict": "/api/v1/predict",
            "predict_batch": "/api/v1/predict/batch",
            "explain": "/api/v1/explain/{prediction_id}",
            "segment": "/api/v1/segment",
            "models": "/api/v1/models/info"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if classification_model is not None else "degraded",
        model_loaded=classification_model is not None,
        device=str(device),
        version=settings.APP_VERSION
    )

@app.post(f"{settings.API_V1_PREFIX}/predict", response_model=PredictionResponse)
async def predict_single_image(
    file: UploadFile = File(...),
    use_preprocessing: bool = True,
):
    """
    Predict DR grade for a single fundus image
    
    Args:
        file: Uploaded image file
        use_preprocessing: Whether to apply preprocessing
        
    Returns:
        Prediction results
    """
    if classification_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = datetime.now()
    prediction_id = str(uuid.uuid4())
    
    # Save uploaded file
    file_path = settings.UPLOADS_DIR / f"{prediction_id}_{file.filename}"
    async with aiofiles.open(file_path, 'wb') as out_file:
        content = await file.read()
        await out_file.write(content)
    
    try:
        # Preprocess image
        if use_preprocessing:
            processed_image = preprocessor.preprocess_image(str(file_path))
        else:
            processed_image = cv2.imread(str(file_path))
            processed_image = cv2.resize(processed_image, (settings.IMAGE_SIZE, settings.IMAGE_SIZE))
        
        # Convert to RGB
        processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        val_transform = preprocessor.get_val_transforms()
        transformed = val_transform(image=processed_image)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            output = classification_model(image_tensor)
            if isinstance(output, dict):
                logits = output['logits']
            else:
                logits = output
            
            probs = F.softmax(logits, dim=1)
            predicted_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, predicted_class].item()
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Prepare probabilities dict
        probabilities = {
            DR_LABELS[i]: float(probs[0, i].item())
            for i in range(settings.NUM_CLASSES)
        }
        
        return PredictionResponse(
            prediction_id=prediction_id,
            image_name=file.filename,
            predicted_class=predicted_class,
            predicted_label=DR_LABELS[predicted_class],
            confidence=confidence,
            probabilities=probabilities,
            processing_time=processing_time,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post(f"{settings.API_V1_PREFIX}/predict/batch")
async def predict_batch_images(
    files: List[UploadFile] = File(...),
    use_preprocessing: bool = True,
):
    """
    Predict DR grade for multiple images in batch
    
    Args:
        files: List of uploaded image files
        use_preprocessing: Whether to apply preprocessing
        
    Returns:
        List of prediction results
    """
    if classification_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    results = []
    
    for file in files:
        try:
            result = await predict_single_image(file, use_preprocessing)
            results.append(result.dict())
        except Exception as e:
            results.append({
                "image_name": file.filename,
                "error": str(e)
            })
    
    return results

@app.post(f"{settings.API_V1_PREFIX}/explain/{{prediction_id}}", response_model=ExplainabilityResponse)
async def explain_prediction(
    prediction_id: str,
    methods: List[str] = ["gradcam", "lime", "integrated_gradients"]
):
    """
    Generate explainability visualizations for a prediction
    
    Args:
        prediction_id: ID of the prediction
        methods: List of explanation methods to use
        
    Returns:
        Paths to explanation visualizations
    """
    if explainability_module is None:
        raise HTTPException(status_code=503, detail="Explainability module not loaded")
    
    # Find image file
    image_files = list(settings.UPLOADS_DIR.glob(f"{prediction_id}_*"))
    if not image_files:
        raise HTTPException(status_code=404, detail="Image not found for prediction ID")
    
    image_path = image_files[0]
    
    try:
        # Preprocess image
        processed_image = preprocessor.preprocess_image(str(image_path))
        processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        val_transform = preprocessor.get_val_transforms()
        transformed = val_transform(image=processed_image)
        image_tensor = transformed['image'].unsqueeze(0)
        
        # Create output directory
        explain_dir = settings.OUTPUTS_DIR / prediction_id
        explain_dir.mkdir(exist_ok=True)
        
        # Generate explanations
        combined_path = explain_dir / "combined_explanation.png"
        visualizations = explainability_module.visualize_all_explanations(
            str(image_path),
            image_tensor,
            str(combined_path)
        )
        
        # Save individual visualizations
        gradcam_path = explain_dir / "gradcam.png"
        lime_path = explain_dir / "lime.png"
        ig_path = explain_dir / "integrated_gradients.png"
        
        if 'gradcam' in visualizations:
            cv2.imwrite(str(gradcam_path), cv2.cvtColor(visualizations['gradcam'], cv2.COLOR_RGB2BGR))
        
        if 'lime' in visualizations:
            cv2.imwrite(str(lime_path), cv2.cvtColor(visualizations['lime'], cv2.COLOR_RGB2BGR))
        
        if 'integrated_gradients' in visualizations:
            import matplotlib.pyplot as plt
            plt.imsave(str(ig_path), visualizations['integrated_gradients'], cmap='hot')
        
        return ExplainabilityResponse(
            prediction_id=prediction_id,
            gradcam_path=str(gradcam_path),
            lime_path=str(lime_path),
            integrated_gradients_path=str(ig_path),
            combined_visualization_path=str(combined_path)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation generation failed: {str(e)}")

@app.post(f"{settings.API_V1_PREFIX}/segment", response_model=SegmentationResponse)
async def segment_lesions(
    file: UploadFile = File(...),
):
    """
    Segment lesions in fundus image
    
    Args:
        file: Uploaded image file
        
    Returns:
        Segmentation mask and statistics
    """
    if segmentation_model is None:
        raise HTTPException(status_code=503, detail="Segmentation model not loaded")
    
    prediction_id = str(uuid.uuid4())
    
    # Save uploaded file
    file_path = settings.UPLOADS_DIR / f"seg_{prediction_id}_{file.filename}"
    async with aiofiles.open(file_path, 'wb') as out_file:
        content = await file.read()
        await out_file.write(content)
    
    try:
        # Preprocess image
        processed_image = preprocessor.preprocess_image(str(file_path))
        processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        val_transform = preprocessor.get_val_transforms()
        transformed = val_transform(image=processed_image)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # Segment
        with torch.no_grad():
            mask_logits = segmentation_model(image_tensor)
            mask_probs = torch.sigmoid(mask_logits)
            mask = (mask_probs > 0.5).float()
        
        # Convert to numpy
        mask_np = mask[0, 0].cpu().numpy()
        
        # Calculate statistics
        total_pixels = mask_np.size
        lesion_pixels = np.sum(mask_np)
        lesion_percentage = (lesion_pixels / total_pixels) * 100
        
        # Save mask
        output_path = settings.OUTPUTS_DIR / f"segmentation_{prediction_id}.png"
        mask_uint8 = (mask_np * 255).astype(np.uint8)
        cv2.imwrite(str(output_path), mask_uint8)
        
        return SegmentationResponse(
            prediction_id=prediction_id,
            segmentation_mask_path=str(output_path),
            lesion_area=float(lesion_pixels),
            lesion_percentage=float(lesion_percentage)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")

@app.get(f"{settings.API_V1_PREFIX}/download/{{file_path:path}}")
async def download_file(file_path: str):
    """
    Download a file
    
    Args:
        file_path: Path to file
        
    Returns:
        File response
    """
    full_path = Path(file_path)
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(full_path)

@app.get(f"{settings.API_V1_PREFIX}/models/info")
async def get_model_info():
    """Get information about loaded models"""
    info = {
        "classification_model": {
            "loaded": classification_model is not None,
            "type": "HybridFeatureExtractor",
            "num_classes": settings.NUM_CLASSES,
            "device": str(device)
        },
        "segmentation_model": {
            "loaded": segmentation_model is not None,
            "type": "UNet",
            "device": str(device)
        },
        "preprocessing": {
            "use_clahe": settings.USE_CLAHE,
            "use_retinex": settings.USE_MULTISCALE_RETINEX,
            "image_size": settings.IMAGE_SIZE
        }
    }
    
    if classification_model is not None:
        # Count parameters
        total_params = sum(p.numel() for p in classification_model.parameters())
        trainable_params = sum(p.numel() for p in classification_model.parameters() if p.requires_grad)
        
        info["classification_model"]["total_parameters"] = total_params
        info["classification_model"]["trainable_parameters"] = trainable_params
    
    return info

@app.delete(f"{settings.API_V1_PREFIX}/cleanup/{{prediction_id}}")
async def cleanup_prediction(prediction_id: str):
    """
    Clean up files associated with a prediction
    
    Args:
        prediction_id: Prediction ID
        
    Returns:
        Cleanup status
    """
    deleted_files = []
    
    # Delete uploaded files
    for file in settings.UPLOADS_DIR.glob(f"*{prediction_id}*"):
        file.unlink()
        deleted_files.append(str(file))
    
    # Delete output files
    for file in settings.OUTPUTS_DIR.glob(f"*{prediction_id}*"):
        file.unlink()
        deleted_files.append(str(file))
    
    # Delete output directory
    output_dir = settings.OUTPUTS_DIR / prediction_id
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
        deleted_files.append(str(output_dir))
    
    return {
        "prediction_id": prediction_id,
        "deleted_files": deleted_files,
        "count": len(deleted_files)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
