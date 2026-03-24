# Diabetic Retinopathy Screening System

An AI-powered intelligent screening system for diabetic retinopathy detection using fundus images. This system implements state-of-the-art deep learning techniques with explainability features for clinical deployment.

## 🎯 Features

- **Hybrid Feature Extraction**: Combines RETFound, DINOv2, and EfficientNet-B4
- **Advanced Preprocessing**: Multiscale Retinex + CLAHE for enhanced image quality
- **Class Imbalance Handling**: Weighted sampling and focal loss
- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning
- **Explainability**: Grad-CAM++, SHAP, LIME, and Integrated Gradients
- **Lesion Segmentation**: U-Net based segmentation for lesion detection
- **Model Quantization**: Optimized for deployment with reduced size and latency
- **RESTful API**: FastAPI-based backend for easy integration

## 📋 DR Classification

The system classifies fundus images into 5 categories based on ICDR scale:
- **Class 0**: No DR
- **Class 1**: Mild NPDR (Non-Proliferative Diabetic Retinopathy)
- **Class 2**: Moderate NPDR
- **Class 3**: Severe NPDR
- **Class 4**: Proliferative DR

## 🏗️ Architecture

### Preprocessing Pipeline
1. **Multiscale Retinex**: Illumination normalization
2. **CLAHE**: Contrast enhancement in LAB color space
3. **Circular ROI Extraction**: Focus on retinal region
4. **Data Augmentation**: Rotation, flip, distortion, brightness/contrast

### Model Architecture
```
Input Image (512x512x3)
        ↓
Preprocessing Pipeline
        ↓
    ┌───────────────┬───────────────┬─────────────────┐
    │               │               │                 │
RETFound      DINOv2      EfficientNet-B4
(ViT-Large)   (ViT-Base)     (CNN)
    │               │               │
    └───────────────┴───────────────┘
                    ↓
            Feature Fusion
                    ↓
        Classification Head
                    ↓
         5-Class Output
```

### Loss Function
```python
Total Loss = Focal Loss + λ * Weighted Kappa Loss
```

## 🚀 Installation

```bash
# Clone the repository
git clone <repository-url>
cd dr_screening_system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📊 Dataset Preparation

### EyePACS Dataset Structure
```
data/
├── train/
│   ├── 10_left.jpeg
│   ├── 10_right.jpeg
│   └── ...
├── test/
│   └── ...
└── trainLabels.csv
```

### CSV Format
```csv
image,level
10_left,0
10_right,2
13_left,4
...
```

## 🎓 Training

### Basic Training
```bash
python train.py \
    --data_dir /path/to/data \
    --image_dir /path/to/images \
    --train_csv trainLabels.csv \
    --batch_size 8 \
    --epochs 50 \
    --learning_rate 1e-4 \
    --model_type hybrid \
    --use_lora \
    --use_weighted_sampler
```

### With Weights & Biases Logging
```bash
python train.py \
    --data_dir /path/to/data \
    --image_dir /path/to/images \
    --use_wandb \
    --use_lora
```

### Training Arguments
- `--model_type`: Model architecture (`hybrid`, `efficientnet`, `vit`)
- `--use_lora`: Enable LoRA for parameter-efficient fine-tuning
- `--use_weighted_sampler`: Use weighted sampling for class imbalance
- `--batch_size`: Batch size (default: 8)
- `--epochs`: Number of training epochs (default: 50)
- `--learning_rate`: Learning rate (default: 1e-4)

## 🖥️ Running the API

### Start the Server
```bash
# Development mode
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### API Endpoints

#### 1. Health Check
```bash
curl http://localhost:8000/health
```

#### 2. Single Image Prediction
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -F "file=@fundus_image.jpeg" \
     -F "use_preprocessing=true"
```

**Response:**
```json
{
  "prediction_id": "uuid",
  "image_name": "fundus_image.jpeg",
  "predicted_class": 2,
  "predicted_label": "Moderate NPDR",
  "confidence": 0.87,
  "probabilities": {
    "No DR": 0.02,
    "Mild NPDR": 0.05,
    "Moderate NPDR": 0.87,
    "Severe NPDR": 0.04,
    "Proliferative DR": 0.02
  },
  "processing_time": 1.23,
  "timestamp": "2024-01-01T12:00:00"
}
```

#### 3. Batch Prediction
```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
     -F "files=@image1.jpeg" \
     -F "files=@image2.jpeg" \
     -F "files=@image3.jpeg"
```

#### 4. Generate Explainability
```bash
curl -X POST "http://localhost:8000/api/v1/explain/{prediction_id}" \
     -H "Content-Type: application/json" \
     -d '{"methods": ["gradcam", "lime", "integrated_gradients"]}'
```

**Response:**
```json
{
  "prediction_id": "uuid",
  "gradcam_path": "/outputs/uuid/gradcam.png",
  "lime_path": "/outputs/uuid/lime.png",
  "integrated_gradients_path": "/outputs/uuid/integrated_gradients.png",
  "combined_visualization_path": "/outputs/uuid/combined_explanation.png"
}
```

#### 5. Lesion Segmentation
```bash
curl -X POST "http://localhost:8000/api/v1/segment" \
     -F "file=@fundus_image.jpeg"
```

**Response:**
```json
{
  "prediction_id": "uuid",
  "segmentation_mask_path": "/outputs/segmentation_uuid.png",
  "lesion_area": 12543.0,
  "lesion_percentage": 4.87
}
```

#### 6. Model Information
```bash
curl http://localhost:8000/api/v1/models/info
```

## 🔬 Model Quantization

### Quantize for Deployment
```python
from quantization import quantize_model_for_deployment
from models import create_model

# Load model
model = create_model(num_classes=5, model_type="hybrid")

# Dynamic quantization (fastest, good for BERT-like models)
quantized_model = quantize_model_for_deployment(
    model,
    quantization_type="dynamic"
)

# Static quantization (best compression, requires calibration)
quantized_model = quantize_model_for_deployment(
    model,
    calibration_loader=calibration_loader,
    quantization_type="static",
    backend="fbgemm"
)
```

## 📈 Performance Metrics

The system evaluates models using:
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1 score across classes
- **Quadratic Weighted Kappa**: Primary metric for DR (accounts for ordinal nature)
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Per-class performance analysis

## 🔍 Explainability Methods

### 1. Grad-CAM++
Visualizes which regions of the image the model focuses on for predictions.

### 2. LIME
Local Interpretable Model-agnostic Explanations - shows important superpixels.

### 3. SHAP
SHapley Additive exPlanations - provides feature importance.

### 4. Integrated Gradients
Attribution method showing pixel-level contributions.

## 📁 Project Structure

```
dr_screening_system/
├── main.py                 # FastAPI application
├── config.py              # Configuration settings
├── models.py              # Model architectures
├── unet_model.py          # U-Net for segmentation
├── preprocessing.py        # Image preprocessing
├── dataset.py             # Dataset and data loading
├── training_utils.py       # Training utilities and losses
├── explainability.py       # Explainability methods
├── quantization.py         # Model quantization
├── train.py               # Training script
├── requirements.txt        # Dependencies
├── data/                  # Data directory
├── models/                # Saved models
├── uploads/               # Uploaded images
├── outputs/               # Generated outputs
└── logs/                  # Logs
```

## 🛡️ Best Practices

### For Training
1. Use weighted sampling or focal loss for class imbalance
2. Apply aggressive data augmentation
3. Monitor Quadratic Weighted Kappa (QWK) as primary metric
4. Use early stopping to prevent overfitting
5. Fine-tune with LoRA for efficiency

### For Deployment
1. Quantize models to reduce size and latency
2. Use batch prediction for multiple images
3. Implement proper error handling
4. Cache preprocessed images when possible
5. Monitor API performance metrics

### For Clinical Use
1. Always provide explainability visualizations
2. Display confidence scores alongside predictions
3. Flag low-confidence predictions for manual review
4. Maintain audit logs of all predictions
5. Regular model performance monitoring

## 📊 Expected Results

Based on EyePACS dataset:
- **Quadratic Weighted Kappa**: 0.82-0.85
- **Accuracy**: 78-82%
- **F1-Score**: 0.75-0.80
- **Inference Time**: ~200-300ms per image (GPU)
- **Model Size**: ~150MB (hybrid), ~50MB (quantized)

## 🚨 Limitations

1. Model trained on specific imaging protocols
2. Performance may vary with different fundus cameras
3. Requires good quality images (minimal blur, adequate illumination)
4. Not a replacement for professional diagnosis
5. Should be used as a screening tool only

## 📝 Citation

If you use this system in your research, please cite:

```bibtex
@software{dr_screening_system,
  title={AI-based Diabetic Retinopathy Screening System},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/dr-screening}
}
```

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or support, please contact: your.email@example.com

## 🙏 Acknowledgments

- EyePACS for the dataset
- RETFound team for the foundation model
- Meta AI for DINOv2
- Google for EfficientNet

---

**Disclaimer**: This system is intended for research and screening purposes only. It should not be used as the sole basis for clinical decisions. Always consult with qualified healthcare professionals for diagnosis and treatment.
