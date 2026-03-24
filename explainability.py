import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional, Dict, List, Tuple
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import shap
from lime import lime_image
from skimage.segmentation import mark_boundaries

class ExplainabilityModule:
    """
    Comprehensive explainability module for DR models
    Implements: Grad-CAM++, SHAP, LIME
    """
    
    def __init__(self, model: nn.Module, device: str = "cuda"):
        self.model = model
        self.device = device
        self.model.eval()
    
    def gradcam_plusplus(
        self,
        input_tensor: torch.Tensor,
        target_layers: List[nn.Module],
        target_class: Optional[int] = None,
        eigen_smooth: bool = True,
    ) -> np.ndarray:
        """
        Generate Grad-CAM++ visualization
        
        Args:
            input_tensor: Input image tensor [1, C, H, W]
            target_layers: List of layers to visualize
            target_class: Target class (None for predicted class)
            eigen_smooth: Whether to use eigen smoothing
            
        Returns:
            Heatmap as numpy array
        """
        # Initialize Grad-CAM++
        cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=target_layers,
            use_cuda=self.device == "cuda"
        )
        
        # Get targets
        if target_class is None:
            targets = None
        else:
            targets = [ClassifierOutputTarget(target_class)]
        
        # Generate CAM
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
            eigen_smooth=eigen_smooth
        )
        
        # Get first image if batch
        grayscale_cam = grayscale_cam[0, :]
        
        return grayscale_cam
    
    def multi_layer_gradcam(
        self,
        input_tensor: torch.Tensor,
        image_rgb: np.ndarray,
        target_class: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Generate Grad-CAM for multiple layers
        
        Args:
            input_tensor: Input tensor
            image_rgb: Original RGB image
            target_class: Target class
            
        Returns:
            Dictionary of visualizations
        """
        visualizations = {}
        
        # Find convolutional layers
        target_layers = self._get_target_layers()
        
        for i, layer in enumerate(target_layers[:3]):  # Top 3 layers
            cam = GradCAMPlusPlus(
                model=self.model,
                target_layers=[layer],
                use_cuda=self.device == "cuda"
            )
            
            targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]
            
            # Overlay on image
            visualization = show_cam_on_image(
                image_rgb,
                grayscale_cam,
                use_rgb=True,
                colormap=cv2.COLORMAP_JET
            )
            
            visualizations[f'layer_{i}'] = visualization
        
        return visualizations
    
    def _get_target_layers(self) -> List[nn.Module]:
        """Get target layers for Grad-CAM"""
        target_layers = []
        
        # For hybrid model
        if hasattr(self.model, 'base_model'):
            model = self.model.base_model
        else:
            model = self.model
        
        # Get last conv layers from each backbone
        if hasattr(model, 'efficientnet'):
            # EfficientNet last conv
            target_layers.append(model.efficientnet.conv_head)
        
        if hasattr(model, 'retfound'):
            # ViT last block
            if hasattr(model.retfound, 'blocks'):
                target_layers.append(model.retfound.blocks[-1].norm1)
        
        return target_layers if target_layers else [list(model.modules())[-2]]
    
    def shap_explanation(
        self,
        input_tensor: torch.Tensor,
        background_samples: Optional[torch.Tensor] = None,
        n_samples: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate SHAP values for image
        
        Args:
            input_tensor: Input tensor [1, C, H, W]
            background_samples: Background dataset for SHAP
            n_samples: Number of samples for SHAP
            
        Returns:
            SHAP values and base values
        """
        # Prepare model for SHAP
        def model_predict(x):
            x_tensor = torch.from_numpy(x).float().to(self.device)
            with torch.no_grad():
                output = self.model(x_tensor)
                if isinstance(output, dict):
                    output = output['logits']
                return output.cpu().numpy()
        
        # Create background samples if not provided
        if background_samples is None:
            # Use mean image as background
            background = torch.zeros_like(input_tensor)
        else:
            background = background_samples
        
        # Initialize SHAP explainer
        explainer = shap.GradientExplainer(
            self.model,
            background.to(self.device)
        )
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(input_tensor.to(self.device))
        
        return shap_values, explainer.expected_value
    
    def lime_explanation(
        self,
        image: np.ndarray,
        num_samples: int = 1000,
        top_labels: int = 2,
    ) -> Dict:
        """
        Generate LIME explanation
        
        Args:
            image: Input image as numpy array [H, W, C]
            num_samples: Number of samples for LIME
            top_labels: Number of top labels to explain
            
        Returns:
            Dictionary with LIME explanation and visualization
        """
        def predict_fn(images):
            """Prediction function for LIME"""
            batch = []
            for img in images:
                # Normalize
                img = img.astype(np.float32) / 255.0
                img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
                img = torch.from_numpy(img.transpose(2, 0, 1)).float()
                batch.append(img)
            
            batch = torch.stack(batch).to(self.device)
            
            with torch.no_grad():
                output = self.model(batch)
                if isinstance(output, dict):
                    output = output['logits']
                probs = F.softmax(output, dim=1)
            
            return probs.cpu().numpy()
        
        # Initialize LIME explainer
        explainer = lime_image.LimeImageExplainer()
        
        # Generate explanation
        explanation = explainer.explain_instance(
            image,
            predict_fn,
            top_labels=top_labels,
            hide_color=0,
            num_samples=num_samples,
            batch_size=32
        )
        
        # Get top label
        top_label = explanation.top_labels[0]
        
        # Get image and mask
        temp, mask = explanation.get_image_and_mask(
            top_label,
            positive_only=True,
            num_features=10,
            hide_rest=False
        )
        
        # Create visualization
        img_boundry = mark_boundaries(temp / 255.0, mask)
        
        return {
            'explanation': explanation,
            'visualization': img_boundry,
            'mask': mask,
            'top_label': top_label
        }
    
    def integrated_gradients(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        steps: int = 50,
    ) -> np.ndarray:
        """
        Calculate Integrated Gradients
        
        Args:
            input_tensor: Input tensor
            target_class: Target class
            steps: Number of integration steps
            
        Returns:
            Attribution map
        """
        # Baseline (black image)
        baseline = torch.zeros_like(input_tensor)
        
        # Generate interpolated images
        scaled_inputs = [
            baseline + (float(i) / steps) * (input_tensor - baseline)
            for i in range(steps + 1)
        ]
        scaled_inputs = torch.cat(scaled_inputs, dim=0).to(self.device)
        
        # Require gradients
        scaled_inputs.requires_grad = True
        
        # Forward pass
        output = self.model(scaled_inputs)
        if isinstance(output, dict):
            output = output['logits']
        
        # Get gradients
        target_output = output[:, target_class]
        grads = torch.autograd.grad(
            outputs=target_output.sum(),
            inputs=scaled_inputs
        )[0]
        
        # Average gradients
        avg_grads = torch.mean(grads, dim=0, keepdim=True)
        
        # Calculate attribution
        attribution = (input_tensor - baseline) * avg_grads
        attribution = attribution.squeeze().cpu().detach().numpy()
        attribution = np.transpose(attribution, (1, 2, 0))
        
        return np.abs(attribution).sum(axis=2)
    
    def visualize_all_explanations(
        self,
        image_path: str,
        input_tensor: torch.Tensor,
        save_path: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Generate all explanation visualizations
        
        Args:
            image_path: Path to original image
            input_tensor: Preprocessed input tensor
            save_path: Path to save visualization
            
        Returns:
            Dictionary of all visualizations
        """
        # Load original image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.resize(image_rgb, (224, 224))
        image_rgb = image_rgb.astype(np.float32) / 255.0
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
            if isinstance(output, dict):
                logits = output['logits']
            else:
                logits = output
            probs = F.softmax(logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        visualizations = {}
        
        # Grad-CAM++
        target_layers = self._get_target_layers()
        if target_layers:
            gradcam = self.gradcam_plusplus(
                input_tensor,
                target_layers[:1],
                target_class=pred_class
            )
            gradcam_viz = show_cam_on_image(image_rgb, gradcam, use_rgb=True)
            visualizations['gradcam'] = gradcam_viz
        
        # LIME
        image_uint8 = (image_rgb * 255).astype(np.uint8)
        lime_result = self.lime_explanation(image_uint8, num_samples=500)
        visualizations['lime'] = (lime_result['visualization'] * 255).astype(np.uint8)
        
        # Integrated Gradients
        ig_attr = self.integrated_gradients(input_tensor, pred_class)
        visualizations['integrated_gradients'] = ig_attr
        
        # Create combined visualization
        if save_path:
            self._save_combined_visualization(
                image_rgb,
                visualizations,
                pred_class,
                probs[0].cpu().numpy(),
                save_path
            )
        
        return visualizations
    
    def _save_combined_visualization(
        self,
        original_image: np.ndarray,
        visualizations: Dict[str, np.ndarray],
        pred_class: int,
        probs: np.ndarray,
        save_path: str,
    ):
        """Save combined visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        # Original image
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title(f'Original\nPredicted: Class {pred_class} ({probs[pred_class]:.2%})')
        axes[0, 0].axis('off')
        
        # Grad-CAM
        if 'gradcam' in visualizations:
            axes[0, 1].imshow(visualizations['gradcam'])
            axes[0, 1].set_title('Grad-CAM++')
            axes[0, 1].axis('off')
        
        # LIME
        if 'lime' in visualizations:
            axes[1, 0].imshow(visualizations['lime'])
            axes[1, 0].set_title('LIME')
            axes[1, 0].axis('off')
        
        # Integrated Gradients
        if 'integrated_gradients' in visualizations:
            im = axes[1, 1].imshow(visualizations['integrated_gradients'], cmap='hot')
            axes[1, 1].set_title('Integrated Gradients')
            axes[1, 1].axis('off')
            plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
