"""
Example client for DR Screening System API
"""

import requests
import json
from pathlib import Path
from typing import Optional, List, Dict
import time

class DRScreeningClient:
    """
    Client for interacting with DR Screening API
    """
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize client
        
        Args:
            base_url: Base URL of the API
        """
        self.base_url = base_url
        self.api_prefix = "/api/v1"
    
    def health_check(self) -> Dict:
        """Check API health"""
        response = requests.get(f"{self.base_url}/health")
        return response.json()
    
    def predict_single(
        self,
        image_path: str,
        use_preprocessing: bool = True
    ) -> Dict:
        """
        Predict DR grade for single image
        
        Args:
            image_path: Path to fundus image
            use_preprocessing: Whether to apply preprocessing
            
        Returns:
            Prediction results
        """
        url = f"{self.base_url}{self.api_prefix}/predict"
        
        with open(image_path, 'rb') as f:
            files = {'file': f}
            data = {'use_preprocessing': use_preprocessing}
            response = requests.post(url, files=files, data=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Prediction failed: {response.text}")
    
    def predict_batch(
        self,
        image_paths: List[str],
        use_preprocessing: bool = True
    ) -> List[Dict]:
        """
        Predict DR grade for multiple images
        
        Args:
            image_paths: List of image paths
            use_preprocessing: Whether to apply preprocessing
            
        Returns:
            List of prediction results
        """
        url = f"{self.base_url}{self.api_prefix}/predict/batch"
        
        files = [('files', open(path, 'rb')) for path in image_paths]
        data = {'use_preprocessing': use_preprocessing}
        
        try:
            response = requests.post(url, files=files, data=data)
            return response.json()
        finally:
            # Close all file handles
            for _, f in files:
                f.close()
    
    def explain_prediction(
        self,
        prediction_id: str,
        methods: Optional[List[str]] = None
    ) -> Dict:
        """
        Generate explainability visualizations
        
        Args:
            prediction_id: Prediction ID
            methods: Explainability methods to use
            
        Returns:
            Paths to visualization files
        """
        if methods is None:
            methods = ["gradcam", "lime", "integrated_gradients"]
        
        url = f"{self.base_url}{self.api_prefix}/explain/{prediction_id}"
        data = {'methods': methods}
        
        response = requests.post(url, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Explanation generation failed: {response.text}")
    
    def segment_lesions(self, image_path: str) -> Dict:
        """
        Segment lesions in fundus image
        
        Args:
            image_path: Path to image
            
        Returns:
            Segmentation results
        """
        url = f"{self.base_url}{self.api_prefix}/segment"
        
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(url, files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Segmentation failed: {response.text}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        url = f"{self.base_url}{self.api_prefix}/models/info"
        response = requests.get(url)
        return response.json()
    
    def download_file(self, file_path: str, save_path: str):
        """
        Download a file from the server
        
        Args:
            file_path: Path on server
            save_path: Local path to save
        """
        url = f"{self.base_url}{self.api_prefix}/download/{file_path}"
        response = requests.get(url, stream=True)
        
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Downloaded to {save_path}")
        else:
            raise Exception(f"Download failed: {response.text}")
    
    def cleanup_prediction(self, prediction_id: str) -> Dict:
        """
        Clean up files for a prediction
        
        Args:
            prediction_id: Prediction ID
            
        Returns:
            Cleanup results
        """
        url = f"{self.base_url}{self.api_prefix}/cleanup/{prediction_id}"
        response = requests.delete(url)
        return response.json()


def example_single_prediction():
    """Example: Single image prediction"""
    print("=" * 50)
    print("Example 1: Single Image Prediction")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    # Check health
    health = client.health_check()
    print(f"API Status: {health['status']}")
    print(f"Model Loaded: {health['model_loaded']}")
    print()
    
    # Predict
    image_path = "path/to/fundus_image.jpeg"
    result = client.predict_single(image_path)
    
    print(f"Prediction ID: {result['prediction_id']}")
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Predicted Label: {result['predicted_label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Processing Time: {result['processing_time']:.2f}s")
    print()
    print("Class Probabilities:")
    for label, prob in result['probabilities'].items():
        print(f"  {label}: {prob:.2%}")
    
    return result['prediction_id']


def example_batch_prediction():
    """Example: Batch prediction"""
    print("=" * 50)
    print("Example 2: Batch Prediction")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    image_paths = [
        "path/to/image1.jpeg",
        "path/to/image2.jpeg",
        "path/to/image3.jpeg"
    ]
    
    results = client.predict_batch(image_paths)
    
    for i, result in enumerate(results, 1):
        if 'error' in result:
            print(f"Image {i}: Error - {result['error']}")
        else:
            print(f"Image {i}: {result['predicted_label']} "
                  f"(confidence: {result['confidence']:.2%})")


def example_with_explainability():
    """Example: Prediction with explainability"""
    print("=" * 50)
    print("Example 3: Prediction with Explainability")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    # Predict
    image_path = "path/to/fundus_image.jpeg"
    result = client.predict_single(image_path)
    
    print(f"Predicted: {result['predicted_label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print()
    
    # Generate explanations
    prediction_id = result['prediction_id']
    print("Generating explanations...")
    
    explain_result = client.explain_prediction(prediction_id)
    
    print("Explainability visualizations:")
    print(f"  Grad-CAM: {explain_result['gradcam_path']}")
    print(f"  LIME: {explain_result['lime_path']}")
    print(f"  Integrated Gradients: {explain_result['integrated_gradients_path']}")
    print(f"  Combined: {explain_result['combined_visualization_path']}")
    
    # Download combined visualization
    client.download_file(
        explain_result['combined_visualization_path'],
        'combined_explanation.png'
    )


def example_lesion_segmentation():
    """Example: Lesion segmentation"""
    print("=" * 50)
    print("Example 4: Lesion Segmentation")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    image_path = "path/to/fundus_image.jpeg"
    result = client.segment_lesions(image_path)
    
    print(f"Segmentation Mask: {result['segmentation_mask_path']}")
    print(f"Lesion Area: {result['lesion_area']:.0f} pixels")
    print(f"Lesion Percentage: {result['lesion_percentage']:.2f}%")
    
    # Download mask
    client.download_file(
        result['segmentation_mask_path'],
        'segmentation_mask.png'
    )


def example_complete_workflow():
    """Example: Complete diagnostic workflow"""
    print("=" * 50)
    print("Example 5: Complete Diagnostic Workflow")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    image_path = "path/to/fundus_image.jpeg"
    
    # Step 1: Classify
    print("Step 1: Classification...")
    pred_result = client.predict_single(image_path)
    
    print(f"  Result: {pred_result['predicted_label']}")
    print(f"  Confidence: {pred_result['confidence']:.2%}")
    
    # Step 2: Segment (if DR detected)
    if pred_result['predicted_class'] > 0:
        print("\nStep 2: Lesion Segmentation...")
        seg_result = client.segment_lesions(image_path)
        print(f"  Lesion Coverage: {seg_result['lesion_percentage']:.2f}%")
    
    # Step 3: Generate Explanations
    print("\nStep 3: Generating Explanations...")
    explain_result = client.explain_prediction(pred_result['prediction_id'])
    print(f"  Visualizations saved")
    
    # Step 4: Cleanup (optional)
    print("\nStep 4: Cleanup...")
    cleanup_result = client.cleanup_prediction(pred_result['prediction_id'])
    print(f"  Cleaned up {cleanup_result['count']} files")


def example_model_info():
    """Example: Get model information"""
    print("=" * 50)
    print("Example 6: Model Information")
    print("=" * 50)
    
    client = DRScreeningClient()
    
    info = client.get_model_info()
    
    print("Classification Model:")
    print(f"  Loaded: {info['classification_model']['loaded']}")
    print(f"  Type: {info['classification_model']['type']}")
    print(f"  Classes: {info['classification_model']['num_classes']}")
    
    if 'total_parameters' in info['classification_model']:
        total = info['classification_model']['total_parameters']
        trainable = info['classification_model']['trainable_parameters']
        print(f"  Total Parameters: {total:,}")
        print(f"  Trainable Parameters: {trainable:,}")
        print(f"  Trainable %: {100*trainable/total:.2f}%")
    
    print("\nSegmentation Model:")
    print(f"  Loaded: {info['segmentation_model']['loaded']}")
    print(f"  Type: {info['segmentation_model']['type']}")
    
    print("\nPreprocessing:")
    print(f"  CLAHE: {info['preprocessing']['use_clahe']}")
    print(f"  Retinex: {info['preprocessing']['use_retinex']}")
    print(f"  Image Size: {info['preprocessing']['image_size']}")


if __name__ == "__main__":
    # Run examples
    try:
        # Example 1: Single prediction
        prediction_id = example_single_prediction()
        print()
        
        # Example 2: Batch prediction
        # example_batch_prediction()
        # print()
        
        # Example 3: With explainability
        # example_with_explainability()
        # print()
        
        # Example 4: Segmentation
        # example_lesion_segmentation()
        # print()
        
        # Example 5: Complete workflow
        # example_complete_workflow()
        # print()
        
        # Example 6: Model info
        example_model_info()
        
    except Exception as e:
        print(f"Error: {e}")
