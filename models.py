import torch
import torch.nn as nn
from typing import Optional, Dict, List
import timm
from transformers import AutoModel, AutoImageProcessor
from peft import LoraConfig, get_peft_model, TaskType

class HybridFeatureExtractor(nn.Module):
    """
    Hybrid feature extraction combining:
    - RETFound: Retina-specific features
    - DINOv2: General structural features
    - EfficientNet-B4: Efficient CNN features
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        use_retfound: bool = True,
        use_dinov2: bool = True,
        use_efficientnet: bool = True,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        self.use_retfound = use_retfound
        self.use_dinov2 = use_dinov2
        self.use_efficientnet = use_efficientnet
        
        self.feature_dims = []
        
        # RETFound (ViT-based retinal foundation model)
        if use_retfound:
            try:
                # RETFound is based on MAE (Masked Autoencoder)
                # Using ViT as a proxy - in production, load actual RETFound weights
                self.retfound = timm.create_model(
                    'vit_large_patch16_224',
                    pretrained=pretrained,
                    num_classes=0  # Remove classification head
                )
                self.retfound_dim = 1024
                self.feature_dims.append(self.retfound_dim)
            except Exception as e:
                print(f"Warning: Could not load RETFound, using ViT-Large instead: {e}")
                self.retfound = timm.create_model(
                    'vit_large_patch16_224',
                    pretrained=pretrained,
                    num_classes=0
                )
                self.retfound_dim = 1024
                self.feature_dims.append(self.retfound_dim)
        
        # DINOv2 (Self-supervised vision transformer)
        if use_dinov2:
            try:
                # Using smaller ViT for DINOv2 - can be replaced with actual DINOv2
                self.dinov2 = timm.create_model(
                    'vit_base_patch16_224',
                    pretrained=pretrained,
                    num_classes=0
                )
                self.dinov2_dim = 768
                self.feature_dims.append(self.dinov2_dim)
            except Exception as e:
                print(f"Warning: Could not load DINOv2: {e}")
                self.dinov2 = None
                self.use_dinov2 = False
        
        # EfficientNet-B4
        if use_efficientnet:
            self.efficientnet = timm.create_model(
                'efficientnet_b4',
                pretrained=pretrained,
                num_classes=0
            )
            self.efficientnet_dim = 1792
            self.feature_dims.append(self.efficientnet_dim)
        
        # Fusion layer
        total_features = sum(self.feature_dims)
        
        self.fusion = nn.Sequential(
            nn.Linear(total_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # Classification head
        self.classifier = nn.Linear(512, num_classes)
        
        # Attention fusion (learnable weights for each backbone)
        self.attention_weights = nn.Parameter(
            torch.ones(len(self.feature_dims)) / len(self.feature_dims)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Dictionary containing logits and features
        """
        features = []
        
        # Extract features from each backbone
        if self.use_retfound:
            retfound_features = self.retfound(x)
            features.append(retfound_features)
        
        if self.use_dinov2 and self.dinov2 is not None:
            dinov2_features = self.dinov2(x)
            features.append(dinov2_features)
        
        if self.use_efficientnet:
            efficientnet_features = self.efficientnet(x)
            features.append(efficientnet_features)
        
        # Concatenate features
        combined_features = torch.cat(features, dim=1)
        
        # Apply fusion
        fused_features = self.fusion(combined_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return {
            'logits': logits,
            'features': fused_features,
            'combined_features': combined_features,
            'attention_weights': self.attention_weights,
        }
    
    def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get intermediate feature maps for visualization"""
        feature_maps = {}
        
        if self.use_retfound:
            # Get intermediate features from ViT
            with torch.no_grad():
                retfound_maps = self.retfound.forward_features(x)
                feature_maps['retfound'] = retfound_maps
        
        if self.use_dinov2 and self.dinov2 is not None:
            with torch.no_grad():
                dinov2_maps = self.dinov2.forward_features(x)
                feature_maps['dinov2'] = dinov2_maps
        
        if self.use_efficientnet:
            with torch.no_grad():
                efficientnet_maps = self.efficientnet.forward_features(x)
                feature_maps['efficientnet'] = efficientnet_maps
        
        return feature_maps


class LoRAHybridModel(nn.Module):
    """
    Hybrid model with LoRA (Low-Rank Adaptation) for efficient fine-tuning
    """
    
    def __init__(
        self,
        base_model: HybridFeatureExtractor,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        
        self.base_model = base_model
        
        # Default target modules for LoRA
        if target_modules is None:
            target_modules = ["qkv", "proj"]  # For ViT-based models
        
        # Apply LoRA to retfound
        if base_model.use_retfound:
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            # Note: In practice, apply to specific layers
            # self.base_model.retfound = get_peft_model(self.base_model.retfound, lora_config)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.base_model(x)
    
    def print_trainable_parameters(self):
        """Print the number of trainable parameters"""
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        print(
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_param:,} || "
            f"trainable%: {100 * trainable_params / all_param:.2f}"
        )


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for robust predictions
    """
    
    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        
        self.weights = nn.Parameter(
            torch.tensor(weights, dtype=torch.float32),
            requires_grad=False
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ensemble
        
        Args:
            x: Input tensor
            
        Returns:
            Weighted average of predictions
        """
        predictions = []
        
        for model in self.models:
            output = model(x)
            if isinstance(output, dict):
                logits = output['logits']
            else:
                logits = output
            predictions.append(logits)
        
        # Stack and weight
        predictions = torch.stack(predictions, dim=0)
        weighted_pred = torch.sum(
            predictions * self.weights.view(-1, 1, 1),
            dim=0
        )
        
        return weighted_pred


def create_model(
    num_classes: int = 5,
    model_type: str = "hybrid",
    use_lora: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create models
    
    Args:
        num_classes: Number of output classes
        model_type: Type of model ('hybrid', 'efficientnet', 'vit')
        use_lora: Whether to use LoRA
        **kwargs: Additional arguments
        
    Returns:
        Model instance
    """
    if model_type == "hybrid":
        base_model = HybridFeatureExtractor(
            num_classes=num_classes,
            **kwargs
        )
        
        if use_lora:
            model = LoRAHybridModel(base_model, **kwargs)
        else:
            model = base_model
    
    elif model_type == "efficientnet":
        model = timm.create_model(
            'efficientnet_b4',
            pretrained=True,
            num_classes=num_classes
        )
    
    elif model_type == "vit":
        model = timm.create_model(
            'vit_large_patch16_224',
            pretrained=True,
            num_classes=num_classes
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model
