import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, cohen_kappa_score, confusion_matrix
)

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean',
    ):
        """
        Args:
            alpha: Class weights
            gamma: Focusing parameter
            reduction: Reduction method
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            inputs: Model logits [B, C]
            targets: Ground truth labels [B]
            
        Returns:
            Loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedKappaLoss(nn.Module):
    """
    Differentiable approximation of Quadratic Weighted Kappa
    """
    
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        
        # Create weight matrix
        weights = torch.zeros(num_classes, num_classes)
        for i in range(num_classes):
            for j in range(num_classes):
                weights[i, j] = (i - j) ** 2
        
        self.register_buffer('weights', weights)
    
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            y_pred: Predicted probabilities [B, C]
            y_true: Ground truth labels [B]
            
        Returns:
            Kappa loss
        """
        # Convert to one-hot
        y_true_onehot = F.one_hot(y_true, self.num_classes).float()
        
        # Predicted distribution
        y_pred = F.softmax(y_pred, dim=1)
        
        # Observed and expected agreement
        batch_size = y_pred.size(0)
        
        # Confusion matrix (soft)
        conf_mat = torch.matmul(y_true_onehot.t(), y_pred) / batch_size
        
        # Expected confusion matrix
        pred_hist = y_pred.sum(dim=0) / batch_size
        true_hist = y_true_onehot.sum(dim=0) / batch_size
        expected = torch.outer(true_hist, pred_hist)
        
        # Weighted matrices
        weighted_conf = conf_mat * self.weights
        weighted_expected = expected * self.weights
        
        # Kappa calculation
        kappa = 1 - weighted_conf.sum() / (weighted_expected.sum() + 1e-8)
        
        # Return negative kappa as loss
        return -kappa


class CombinedLoss(nn.Module):
    """
    Combination of multiple loss functions
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        class_weights: Optional[torch.Tensor] = None,
        use_focal: bool = True,
        use_kappa: bool = True,
        focal_gamma: float = 2.0,
        kappa_weight: float = 0.3,
    ):
        super().__init__()
        
        self.use_focal = use_focal
        self.use_kappa = use_kappa
        self.kappa_weight = kappa_weight
        
        # Focal loss
        if use_focal:
            self.focal_loss = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        
        # Kappa loss
        if use_kappa:
            self.kappa_loss = WeightedKappaLoss(num_classes=num_classes)
    
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            y_pred: Predictions [B, C]
            y_true: Ground truth [B]
            
        Returns:
            Combined loss
        """
        # Primary loss
        if self.use_focal:
            primary_loss = self.focal_loss(y_pred, y_true)
        else:
            primary_loss = self.ce_loss(y_pred, y_true)
        
        # Add kappa loss
        if self.use_kappa:
            kappa_loss = self.kappa_loss(y_pred, y_true)
            total_loss = primary_loss + self.kappa_weight * kappa_loss
        else:
            total_loss = primary_loss
        
        return total_loss


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None,
    num_classes: int = 5,
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        num_classes: Number of classes
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1_score'] = f1
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = \
        precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    
    for i in range(min(num_classes, len(f1_per_class))):
        metrics[f'f1_class_{i}'] = f1_per_class[i]
    
    # Quadratic Weighted Kappa
    metrics['qwk'] = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    
    # Confusion Matrix
    conf_mat = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = conf_mat.tolist()
    
    # ROC-AUC (if probabilities provided)
    if y_pred_proba is not None:
        try:
            if num_classes == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:
                # One-vs-Rest
                y_true_bin = np.eye(num_classes)[y_true]
                metrics['roc_auc'] = roc_auc_score(
                    y_true_bin, y_pred_proba, average='weighted', multi_class='ovr'
                )
        except Exception as e:
            print(f"Warning: Could not calculate ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
    
    return metrics


class EarlyStopping:
    """
    Early stopping to prevent overfitting
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
    ):
        """
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max'
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        Check if should stop
        
        Args:
            score: Current score
            
        Returns:
            Whether to stop training
        """
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score: float) -> bool:
        """Check if score is improved"""
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta


class ModelCheckpoint:
    """
    Save model checkpoints
    """
    
    def __init__(
        self,
        save_dir: str,
        model_name: str = 'best_model',
        mode: str = 'min',
    ):
        """
        Args:
            save_dir: Directory to save checkpoints
            model_name: Base name for model file
            mode: 'min' or 'max'
        """
        self.save_dir = save_dir
        self.model_name = model_name
        self.mode = mode
        self.best_score = None
    
    def __call__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        score: float,
        metrics: Dict,
    ):
        """
        Save checkpoint if improved
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            score: Metric score
            metrics: Additional metrics
        """
        if self.best_score is None or self._is_improvement(score):
            self.best_score = score
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'score': score,
                'metrics': metrics,
            }
            
            save_path = f"{self.save_dir}/{self.model_name}_epoch{epoch}.pth"
            torch.save(checkpoint, save_path)
            print(f"Saved checkpoint to {save_path}")
    
    def _is_improvement(self, score: float) -> bool:
        """Check if score improved"""
        if self.mode == 'min':
            return score < self.best_score
        else:
            return score > self.best_score


def get_class_weights(labels: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    """
    Calculate class weights for imbalanced datasets
    
    Args:
        labels: Array of labels
        num_classes: Number of classes
        
    Returns:
        Class weights tensor
    """
    from collections import Counter
    
    # Count samples per class
    class_counts = Counter(labels)
    total_samples = len(labels)
    
    # Calculate weights (inverse frequency)
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)  # Avoid division by zero
        weight = total_samples / (num_classes * count)
        weights.append(weight)
    
    return torch.FloatTensor(weights)
