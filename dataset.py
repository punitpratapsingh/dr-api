import os
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Tuple, Optional, Callable
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, ADASYN
from collections import Counter

class DRDataset(Dataset):
    """
    Diabetic Retinopathy Dataset
    """
    
    def __init__(
        self,
        image_dir: str,
        labels_df: pd.DataFrame,
        transform: Optional[Callable] = None,
        preprocessor: Optional[Callable] = None,
        is_test: bool = False,
    ):
        """
        Args:
            image_dir: Directory containing images
            labels_df: DataFrame with columns ['image', 'level']
            transform: Albumentations transform
            preprocessor: Preprocessing function
            is_test: Whether this is test set
        """
        self.image_dir = Path(image_dir)
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform
        self.preprocessor = preprocessor
        self.is_test = is_test
        
        # Verify images exist
        self._verify_images()
    
    def _verify_images(self):
        """Verify that images exist"""
        valid_indices = []
        for idx, row in self.labels_df.iterrows():
            image_name = row['image']
            if not image_name.endswith('.jpeg'):
                image_name += '.jpeg'
            image_path = self.image_dir / image_name
            
            if image_path.exists():
                valid_indices.append(idx)
        
        if len(valid_indices) < len(self.labels_df):
            print(f"Warning: Only {len(valid_indices)}/{len(self.labels_df)} images found")
            self.labels_df = self.labels_df.iloc[valid_indices].reset_index(drop=True)
    
    def __len__(self) -> int:
        return len(self.labels_df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item
        
        Returns:
            Tuple of (image_tensor, label)
        """
        row = self.labels_df.iloc[idx]
        image_name = row['image']
        
        if not image_name.endswith('.jpeg'):
            image_name += '.jpeg'
        
        image_path = self.image_dir / image_name
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply preprocessing
        if self.preprocessor is not None:
            image = self.preprocessor.preprocess_image(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Get label
        label = int(row['level']) if not self.is_test else -1
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """Get class distribution"""
        if self.is_test:
            return {}
        return dict(Counter(self.labels_df['level']))


class ImbalancedDatasetSampler(WeightedRandomSampler):
    """
    Sampler for imbalanced datasets
    """
    
    def __init__(
        self,
        dataset: Dataset,
        labels: Optional[list] = None,
        callback_get_label: Optional[Callable] = None,
    ):
        """
        Args:
            dataset: Dataset instance
            labels: List of labels (optional)
            callback_get_label: Function to get label from dataset
        """
        if labels is None:
            if callback_get_label is None:
                labels = [dataset[i][1] for i in range(len(dataset))]
            else:
                labels = [callback_get_label(dataset, i) for i in range(len(dataset))]
        
        # Calculate class weights
        class_counts = Counter(labels)
        total_samples = len(labels)
        
        weights = {
            cls: total_samples / (len(class_counts) * count)
            for cls, count in class_counts.items()
        }
        
        # Assign weight to each sample
        sample_weights = [weights[label] for label in labels]
        
        super().__init__(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )


def create_weighted_sampler(dataset: DRDataset) -> WeightedRandomSampler:
    """
    Create weighted sampler for class imbalance
    
    Args:
        dataset: DR dataset
        
    Returns:
        WeightedRandomSampler
    """
    labels = [dataset[i][1] for i in range(len(dataset))]
    class_counts = Counter(labels)
    
    # Calculate weights (inverse frequency)
    weights = {
        cls: 1.0 / count for cls, count in class_counts.items()
    }
    
    # Normalize weights
    total_weight = sum(weights.values())
    weights = {cls: w / total_weight for cls, w in weights.items()}
    
    # Assign weights to samples
    sample_weights = [weights[label] for label in labels]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )


def load_eyepacs_data(
    data_dir: str,
    train_csv: str = "trainLabels.csv",
    test_csv: Optional[str] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and split EyePACS dataset
    
    Args:
        data_dir: Root data directory
        train_csv: Training labels CSV filename
        test_csv: Test labels CSV filename (optional)
        test_size: Test set size (if test_csv not provided)
        val_size: Validation set size
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    data_path = Path(data_dir)
    
    # Load training labels
    train_labels_path = data_path / train_csv
    if not train_labels_path.exists():
        raise FileNotFoundError(f"Training labels not found: {train_labels_path}")
    
    df = pd.read_csv(train_labels_path)
    
    # Rename columns if needed
    if 'image' not in df.columns and 'id_code' in df.columns:
        df = df.rename(columns={'id_code': 'image', 'diagnosis': 'level'})
    
    # Split data
    if test_csv and (data_path / test_csv).exists():
        # Use provided test set
        test_df = pd.read_csv(data_path / test_csv)
        if 'image' not in test_df.columns and 'id_code' in test_df.columns:
            test_df = test_df.rename(columns={'id_code': 'image', 'diagnosis': 'level'})
        
        # Split remaining into train and val
        train_df, val_df = train_test_split(
            df,
            test_size=val_size,
            stratify=df['level'],
            random_state=random_state
        )
    else:
        # Split into train, val, test
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df['level'],
            random_state=random_state
        )
        
        train_df, val_df = train_test_split(
            train_df,
            test_size=val_size / (1 - test_size),
            stratify=train_df['level'],
            random_state=random_state
        )
    
    print(f"Train set: {len(train_df)} samples")
    print(f"Val set: {len(val_df)} samples")
    print(f"Test set: {len(test_df)} samples")
    
    # Print class distribution
    print("\nClass distribution:")
    for split_name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        dist = split_df['level'].value_counts().sort_index()
        print(f"{split_name}: {dist.to_dict()}")
    
    return train_df, val_df, test_df


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_dir: str,
    preprocessor,
    train_transform,
    val_transform,
    batch_size: int = 8,
    num_workers: int = 4,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders
    
    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        test_df: Test dataframe
        image_dir: Image directory
        preprocessor: Preprocessing function
        train_transform: Training transforms
        val_transform: Validation transforms
        batch_size: Batch size
        num_workers: Number of workers
        use_weighted_sampler: Whether to use weighted sampling
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = DRDataset(
        image_dir=image_dir,
        labels_df=train_df,
        transform=train_transform,
        preprocessor=preprocessor,
        is_test=False
    )
    
    val_dataset = DRDataset(
        image_dir=image_dir,
        labels_df=val_df,
        transform=val_transform,
        preprocessor=preprocessor,
        is_test=False
    )
    
    test_dataset = DRDataset(
        image_dir=image_dir,
        labels_df=test_df,
        transform=val_transform,
        preprocessor=preprocessor,
        is_test=False
    )
    
    # Create samplers
    if use_weighted_sampler:
        train_sampler = create_weighted_sampler(train_dataset)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=shuffle if train_sampler is None else False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
