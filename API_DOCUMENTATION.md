# API Documentation

## Base URL
```
http://localhost:8000
```

## API Endpoints

### 1. Root Endpoint
Get basic API information.

**Endpoint:** `GET /`

**Response:**
```json
{
  "message": "Diabetic Retinopathy Screening System API",
  "version": "1.0.0",
  "endpoints": {
    "health": "/health",
    "predict": "/api/v1/predict",
    "predict_batch": "/api/v1/predict/batch",
    "explain": "/api/v1/explain/{prediction_id}",
    "segment": "/api/v1/segment",
    "models": "/api/v1/models/info"
  }
}
```

---

### 2. Health Check
Check API and model status.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "version": "1.0.0"
}
```

---

### 3. Single Image Prediction
Classify a single fundus image for DR grade.

**Endpoint:** `POST /api/v1/predict`

**Parameters:**
- `file` (required): Image file (JPEG/PNG)
- `use_preprocessing` (optional, default=true): Apply preprocessing pipeline

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@fundus_image.jpeg" \
  -F "use_preprocessing=true"
```

**Python Example:**
```python
import requests

url = "http://localhost:8000/api/v1/predict"
files = {'file': open('fundus_image.jpeg', 'rb')}
data = {'use_preprocessing': True}

response = requests.post(url, files=files, data=data)
result = response.json()
print(f"Predicted: {result['predicted_label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

**Response:**
```json
{
  "prediction_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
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
  "timestamp": "2024-01-01T12:00:00.000000"
}
```

---

### 4. Batch Prediction
Classify multiple images in a single request.

**Endpoint:** `POST /api/v1/predict/batch`

**Parameters:**
- `files` (required): Multiple image files
- `use_preprocessing` (optional, default=true): Apply preprocessing

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
  -F "files=@image1.jpeg" \
  -F "files=@image2.jpeg" \
  -F "files=@image3.jpeg" \
  -F "use_preprocessing=true"
```

**Python Example:**
```python
import requests

url = "http://localhost:8000/api/v1/predict/batch"
files = [
    ('files', open('image1.jpeg', 'rb')),
    ('files', open('image2.jpeg', 'rb')),
    ('files', open('image3.jpeg', 'rb'))
]

response = requests.post(url, files=files)
results = response.json()

for result in results:
    if 'error' not in result:
        print(f"{result['image_name']}: {result['predicted_label']}")
```

**Response:**
```json
[
  {
    "prediction_id": "...",
    "image_name": "image1.jpeg",
    "predicted_class": 0,
    "predicted_label": "No DR",
    "confidence": 0.95,
    ...
  },
  {
    "prediction_id": "...",
    "image_name": "image2.jpeg",
    "predicted_class": 3,
    "predicted_label": "Severe NPDR",
    "confidence": 0.82,
    ...
  }
]
```

---

### 5. Generate Explainability
Generate visual explanations for a prediction.

**Endpoint:** `POST /api/v1/explain/{prediction_id}`

**Parameters:**
- `prediction_id` (path parameter): ID from prediction response
- `methods` (optional): List of methods ["gradcam", "lime", "integrated_gradients"]

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/explain/a1b2c3d4-e5f6-7890" \
  -H "Content-Type: application/json" \
  -d '{"methods": ["gradcam", "lime"]}'
```

**Python Example:**
```python
import requests

prediction_id = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
url = f"http://localhost:8000/api/v1/explain/{prediction_id}"

response = requests.post(url, json={
    "methods": ["gradcam", "lime", "integrated_gradients"]
})

result = response.json()
print(f"Grad-CAM: {result['gradcam_path']}")
print(f"Combined: {result['combined_visualization_path']}")
```

**Response:**
```json
{
  "prediction_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "gradcam_path": "/outputs/a1b2.../gradcam.png",
  "lime_path": "/outputs/a1b2.../lime.png",
  "integrated_gradients_path": "/outputs/a1b2.../integrated_gradients.png",
  "combined_visualization_path": "/outputs/a1b2.../combined_explanation.png"
}
```

---

### 6. Lesion Segmentation
Segment lesions in a fundus image.

**Endpoint:** `POST /api/v1/segment`

**Parameters:**
- `file` (required): Image file

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/segment" \
  -F "file=@fundus_image.jpeg"
```

**Python Example:**
```python
import requests

url = "http://localhost:8000/api/v1/segment"
files = {'file': open('fundus_image.jpeg', 'rb')}

response = requests.post(url, files=files)
result = response.json()

print(f"Lesion area: {result['lesion_area']} pixels")
print(f"Lesion percentage: {result['lesion_percentage']:.2f}%")
```

**Response:**
```json
{
  "prediction_id": "seg_12345678-abcd-ef12-3456-789012345678",
  "segmentation_mask_path": "/outputs/segmentation_seg_12345678.png",
  "lesion_area": 12543.0,
  "lesion_percentage": 4.87
}
```

---

### 7. Download File
Download a generated file (visualization, mask, etc.)

**Endpoint:** `GET /api/v1/download/{file_path}`

**Parameters:**
- `file_path` (path parameter): File path from previous responses

**cURL Example:**
```bash
curl -o gradcam.png "http://localhost:8000/api/v1/download/outputs/a1b2.../gradcam.png"
```

**Python Example:**
```python
import requests

file_path = "outputs/a1b2.../gradcam.png"
url = f"http://localhost:8000/api/v1/download/{file_path}"

response = requests.get(url)
with open('local_gradcam.png', 'wb') as f:
    f.write(response.content)
```

---

### 8. Model Information
Get information about loaded models.

**Endpoint:** `GET /api/v1/models/info`

**cURL Example:**
```bash
curl "http://localhost:8000/api/v1/models/info"
```

**Response:**
```json
{
  "classification_model": {
    "loaded": true,
    "type": "HybridFeatureExtractor",
    "num_classes": 5,
    "device": "cuda",
    "total_parameters": 150234567,
    "trainable_parameters": 2345678
  },
  "segmentation_model": {
    "loaded": true,
    "type": "UNet",
    "device": "cuda"
  },
  "preprocessing": {
    "use_clahe": true,
    "use_retinex": true,
    "image_size": 512
  }
}
```

---

### 9. Cleanup Prediction
Delete files associated with a prediction.

**Endpoint:** `DELETE /api/v1/cleanup/{prediction_id}`

**Parameters:**
- `prediction_id` (path parameter): Prediction ID to cleanup

**cURL Example:**
```bash
curl -X DELETE "http://localhost:8000/api/v1/cleanup/a1b2c3d4-e5f6-7890"
```

**Python Example:**
```python
import requests

prediction_id = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
url = f"http://localhost:8000/api/v1/cleanup/{prediction_id}"

response = requests.delete(url)
result = response.json()
print(f"Deleted {result['count']} files")
```

**Response:**
```json
{
  "prediction_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "deleted_files": [
    "/uploads/a1b2..._fundus_image.jpeg",
    "/outputs/a1b2.../gradcam.png",
    "/outputs/a1b2.../lime.png"
  ],
  "count": 3
}
```

---

## Error Responses

All endpoints may return error responses:

**400 Bad Request:**
```json
{
  "detail": "Invalid image format"
}
```

**404 Not Found:**
```json
{
  "detail": "Image not found for prediction ID"
}
```

**500 Internal Server Error:**
```json
{
  "detail": "Prediction failed: [error message]"
}
```

**503 Service Unavailable:**
```json
{
  "detail": "Model not loaded"
}
```

---

## Rate Limiting

Currently, there are no rate limits. For production deployment, consider implementing:
- Request rate limiting
- Concurrent request limits
- File size limits (current: 10MB)

---

## Best Practices

1. **Always check health endpoint** before making predictions
2. **Use batch endpoint** for multiple images to reduce overhead
3. **Cleanup predictions** periodically to manage disk space
4. **Handle errors gracefully** in your client code
5. **Set appropriate timeouts** for large files or batch requests

---

## Complete Workflow Example

```python
import requests
import time

# 1. Check health
health = requests.get("http://localhost:8000/health").json()
if not health['model_loaded']:
    raise Exception("Model not loaded")

# 2. Predict
files = {'file': open('fundus_image.jpeg', 'rb')}
pred_response = requests.post(
    "http://localhost:8000/api/v1/predict",
    files=files
)
prediction = pred_response.json()
prediction_id = prediction['prediction_id']

print(f"Prediction: {prediction['predicted_label']}")
print(f"Confidence: {prediction['confidence']:.2%}")

# 3. Generate explanations (if needed)
if prediction['confidence'] < 0.8:  # Low confidence
    explain_response = requests.post(
        f"http://localhost:8000/api/v1/explain/{prediction_id}"
    )
    explanations = explain_response.json()
    print(f"Explanations: {explanations['combined_visualization_path']}")

# 4. Segment lesions (if DR detected)
if prediction['predicted_class'] > 0:
    files = {'file': open('fundus_image.jpeg', 'rb')}
    seg_response = requests.post(
        "http://localhost:8000/api/v1/segment",
        files=files
    )
    segmentation = seg_response.json()
    print(f"Lesion coverage: {segmentation['lesion_percentage']:.2f}%")

# 5. Cleanup
time.sleep(1)  # Wait for any async operations
cleanup_response = requests.delete(
    f"http://localhost:8000/api/v1/cleanup/{prediction_id}"
)
print(f"Cleaned up {cleanup_response.json()['count']} files")
```
