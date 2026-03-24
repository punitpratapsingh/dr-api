# Quick Start Guide

## Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (optional but recommended for training)
- 16GB RAM minimum
- 50GB free disk space

## Installation

### 1. Clone and Setup

```bash
# Navigate to project directory
cd dr_screening_system

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
nano .env  # or use your preferred editor
```

**Key settings to update:**
- `DATASET_PATH`: Path to your EyePACS dataset
- `DEVICE`: Set to "cuda" if you have GPU, otherwise "cpu"
- `SECRET_KEY`: Change to a secure random string

## Running the System

### Option 1: Direct Python Execution

```bash
# Start the API server
python -m uvicorn main:app --host 0.0.0.0 --port 8000

# Or for development with auto-reload:
python -m uvicorn main:app --reload
```

### Option 2: Using Docker

```bash
# Build and start the API service
docker-compose up -d api

# View logs
docker-compose logs -f api

# Stop the service
docker-compose down
```

### Option 3: Development Mode

```bash
# Start in development mode with auto-reload
docker-compose --profile dev up
```

## Verify Installation

1. **Check API Health:**
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "version": "1.0.0"
}
```

2. **Get Model Info:**
```bash
curl http://localhost:8000/api/v1/models/info
```

3. **Test with Sample Image:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@sample_fundus.jpeg"
```

## Training a Model

### Step 1: Prepare Dataset

Organize your dataset:
```
data/
├── train/
│   ├── 10_left.jpeg
│   ├── 10_right.jpeg
│   └── ...
└── trainLabels.csv
```

CSV format:
```csv
image,level
10_left,0
10_right,2
```

### Step 2: Start Training

```bash
python train.py \
  --data_dir ./data \
  --image_dir ./data/train \
  --batch_size 8 \
  --epochs 50 \
  --model_type hybrid \
  --use_lora \
  --use_weighted_sampler
```

### Step 3: Monitor Training

**With Weights & Biases:**
```bash
# Set your API key
export WANDB_API_KEY=your_key_here

# Train with logging
python train.py \
  --data_dir ./data \
  --image_dir ./data/train \
  --use_wandb
```

**Using Docker:**
```bash
docker-compose --profile training up
```

## Using the Client Library

```python
from client_example import DRScreeningClient

# Initialize client
client = DRScreeningClient(base_url="http://localhost:8000")

# Check health
health = client.health_check()
print(f"Status: {health['status']}")

# Predict single image
result = client.predict_single("fundus_image.jpeg")
print(f"Predicted: {result['predicted_label']}")
print(f"Confidence: {result['confidence']:.2%}")

# Generate explanations
explain = client.explain_prediction(result['prediction_id'])
print(f"Visualizations: {explain['combined_visualization_path']}")
```

## Common Tasks

### 1. Batch Processing

```python
from client_example import DRScreeningClient

client = DRScreeningClient()

# Process multiple images
image_paths = ["image1.jpeg", "image2.jpeg", "image3.jpeg"]
results = client.predict_batch(image_paths)

for result in results:
    if 'error' not in result:
        print(f"{result['image_name']}: {result['predicted_label']}")
```

### 2. Complete Diagnostic Workflow

```python
client = DRScreeningClient()

# 1. Classify
prediction = client.predict_single("fundus.jpeg")

# 2. Segment (if DR detected)
if prediction['predicted_class'] > 0:
    segmentation = client.segment_lesions("fundus.jpeg")
    print(f"Lesion coverage: {segmentation['lesion_percentage']:.2f}%")

# 3. Explain
explanations = client.explain_prediction(prediction['prediction_id'])

# 4. Cleanup
client.cleanup_prediction(prediction['prediction_id'])
```

### 3. Model Quantization

```python
from quantization import quantize_model_for_deployment
from models import create_model
import torch

# Load model
model = create_model(num_classes=5, model_type="hybrid")
checkpoint = torch.load("models/dr_hybrid_model_epoch50.pth")
model.load_state_dict(checkpoint['model_state_dict'])

# Quantize for deployment
quantized_model = quantize_model_for_deployment(
    model,
    quantization_type="dynamic"
)

# Save quantized model
torch.save(quantized_model.state_dict(), "models/dr_model_quantized.pth")
```

## Troubleshooting

### Issue: CUDA out of memory

**Solution:** Reduce batch size
```bash
python train.py --batch_size 4  # Instead of 8
```

### Issue: Model not loading

**Solution:** Check model path in config.py
```python
# config.py
MODELS_DIR: Path = BASE_DIR / "models"
```

Ensure model files exist:
```bash
ls -la models/
```

### Issue: Slow inference

**Solutions:**
1. Use quantized model
2. Reduce image size (in config.py)
3. Use GPU instead of CPU

### Issue: Import errors

**Solution:** Reinstall dependencies
```bash
pip install --force-reinstall -r requirements.txt
```

## Performance Optimization

### 1. For Inference
- Use quantized models
- Enable batch processing
- Use GPU if available
- Cache preprocessed images

### 2. For Training
- Use mixed precision training
- Increase num_workers for data loading
- Use gradient accumulation for larger effective batch size
- Enable LoRA for faster fine-tuning

### 3. For Deployment
- Use Gunicorn/Uvicorn workers
- Enable caching (Redis)
- Use load balancer for scaling
- Monitor with Prometheus/Grafana

## Next Steps

1. **Read full documentation:**
   - [README.md](README.md) - Complete system overview
   - [API_DOCUMENTATION.md](API_DOCUMENTATION.md) - API reference

2. **Explore examples:**
   - [client_example.py](client_example.py) - Python client examples

3. **Deploy to production:**
   - Use Docker for containerization
   - Set up reverse proxy (nginx)
   - Configure SSL/TLS
   - Set up monitoring and logging

4. **Customize for your needs:**
   - Modify preprocessing pipeline
   - Adjust model architecture
   - Fine-tune hyperparameters
   - Add custom metrics

## Getting Help

- Check logs: `tail -f logs/app.log`
- Enable debug mode: Set `DEBUG=True` in .env
- View API docs: http://localhost:8000/docs (automatic FastAPI docs)
- Check model info: `curl http://localhost:8000/api/v1/models/info`

## Resources

- EyePACS Dataset: https://www.kaggle.com/c/diabetic-retinopathy-detection
- FastAPI Documentation: https://fastapi.tiangolo.com/
- PyTorch Documentation: https://pytorch.org/docs/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/

---

For more detailed information, refer to the complete [README.md](README.md) and [API Documentation](API_DOCUMENTATION.md).
