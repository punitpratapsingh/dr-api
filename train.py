import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import wandb
from typing import Optional
import argparse

from config import settings
from models import create_model
from dataset import load_eyepacs_data, create_dataloaders
from preprocessing import RetinalPreprocessor
from training_utils import (
    CombinedLoss, calculate_metrics, EarlyStopping,
    ModelCheckpoint, get_class_weights
)
from unet_model import UNet

class DRTrainer:
    """
    Comprehensive trainer for DR classification
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
        learning_rate: float = 1e-4,
        num_epochs: int = 50,
        use_wandb: bool = False,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.use_wandb = use_wandb
        
        # Get class weights
        train_labels = []
        for _, labels in train_loader:
            train_labels.extend(labels.numpy())
        
        class_weights = get_class_weights(np.array(train_labels), settings.NUM_CLASSES)
        class_weights = class_weights.to(device)
        
        # Loss function
        self.criterion = CombinedLoss(
            num_classes=settings.NUM_CLASSES,
            class_weights=class_weights,
            use_focal=True,
            use_kappa=True
        )
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=settings.EARLY_STOPPING_PATIENCE,
            mode='max'
        )
        
        # Model checkpoint
        self.checkpoint = ModelCheckpoint(
            save_dir=str(settings.MODELS_DIR),
            model_name=settings.MODEL_NAME,
            mode='max'
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_qwk': [],
        }
    
    def train_epoch(self) -> dict:
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc="Training")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        # Calculate metrics
        epoch_loss = running_loss / len(self.train_loader)
        metrics = calculate_metrics(
            np.array(all_labels),
            np.array(all_preds),
            num_classes=settings.NUM_CLASSES
        )
        
        return {
            'loss': epoch_loss,
            'accuracy': metrics['accuracy'],
            'f1': metrics['f1_score'],
            'qwk': metrics['qwk']
        }
    
    def validate(self) -> dict:
        """Validate model"""
        self.model.eval()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                loss = self.criterion(logits, labels)
                
                # Statistics
                running_loss += loss.item()
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
        
        # Calculate metrics
        epoch_loss = running_loss / len(self.val_loader)
        all_probs = np.vstack(all_probs)
        
        metrics = calculate_metrics(
            np.array(all_labels),
            np.array(all_preds),
            all_probs,
            num_classes=settings.NUM_CLASSES
        )
        
        return {
            'loss': epoch_loss,
            'accuracy': metrics['accuracy'],
            'f1': metrics['f1_score'],
            'qwk': metrics['qwk'],
            'metrics': metrics
        }
    
    def train(self):
        """Main training loop"""
        print("Starting training...")
        
        best_qwk = 0.0
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"F1: {train_metrics['f1']:.4f}, "
                  f"QWK: {train_metrics['qwk']:.4f}")
            
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"F1: {val_metrics['f1']:.4f}, "
                  f"QWK: {val_metrics['qwk']:.4f}")
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_qwk'].append(val_metrics['qwk'])
            
            # Wandb logging
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_metrics['loss'],
                    'train_acc': train_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy'],
                    'val_f1': val_metrics['f1'],
                    'val_qwk': val_metrics['qwk'],
                    'lr': self.optimizer.param_groups[0]['lr']
                })
            
            # Save checkpoint
            if val_metrics['qwk'] > best_qwk:
                best_qwk = val_metrics['qwk']
                self.checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    val_metrics['qwk'],
                    val_metrics['metrics']
                )
            
            # Early stopping
            if self.early_stopping(val_metrics['qwk']):
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                break
        
        print("\nTraining complete!")
        print(f"Best QWK: {best_qwk:.4f}")
        
        return self.history


def main(args):
    """Main training function"""
    
    # Initialize wandb
    if args.use_wandb:
        wandb.init(
            project="diabetic-retinopathy",
            config={
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "model": args.model_type,
            }
        )
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    train_df, val_df, test_df = load_eyepacs_data(
        data_dir=args.data_dir,
        train_csv=args.train_csv,
        test_size=args.test_size,
        val_size=args.val_size,
    )
    
    # Initialize preprocessor
    preprocessor = RetinalPreprocessor(
        image_size=settings.IMAGE_SIZE,
        use_clahe=settings.USE_CLAHE,
        use_retinex=settings.USE_MULTISCALE_RETINEX
    )
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        image_dir=args.image_dir,
        preprocessor=preprocessor,
        train_transform=preprocessor.get_train_transforms(),
        val_transform=preprocessor.get_val_transforms(),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=args.use_weighted_sampler
    )
    
    # Create model
    print(f"Creating {args.model_type} model...")
    model = create_model(
        num_classes=settings.NUM_CLASSES,
        model_type=args.model_type,
        use_lora=args.use_lora
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = DRTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        use_wandb=args.use_wandb
    )
    
    # Train
    history = trainer.train()
    
    # Test
    print("\nEvaluating on test set...")
    test_metrics = trainer.validate()
    print(f"Test - Acc: {test_metrics['accuracy']:.4f}, "
          f"F1: {test_metrics['f1']:.4f}, "
          f"QWK: {test_metrics['qwk']:.4f}")
    
    # Save final model
    final_model_path = settings.MODELS_DIR / f"{settings.MODEL_NAME}_final.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'test_metrics': test_metrics['metrics']
    }, final_model_path)
    print(f"Saved final model to {final_model_path}")
    
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DR classification model")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Path to dataset directory")
    parser.add_argument("--image_dir", type=str, required=True,
                       help="Path to image directory")
    parser.add_argument("--train_csv", type=str, default="trainLabels.csv",
                       help="Training labels CSV")
    parser.add_argument("--test_size", type=float, default=0.2,
                       help="Test set size")
    parser.add_argument("--val_size", type=float, default=0.1,
                       help="Validation set size")
    
    # Model arguments
    parser.add_argument("--model_type", type=str, default="hybrid",
                       choices=["hybrid", "efficientnet", "vit"],
                       help="Model architecture")
    parser.add_argument("--use_lora", action="store_true",
                       help="Use LoRA for fine-tuning")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    parser.add_argument("--use_weighted_sampler", action="store_true",
                       help="Use weighted sampling for class imbalance")
    
    # Logging
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases logging")
    
    args = parser.parse_args()
    main(args)
