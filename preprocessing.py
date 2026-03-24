import cv2
import numpy as np
from typing import Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

class RetinalPreprocessor:
    """
    Advanced preprocessing pipeline for fundus images
    Includes: Multiscale Retinex, CLAHE, and augmentation
    """
    
    def __init__(self, image_size: int = 512, use_clahe: bool = True, 
                 use_retinex: bool = True):
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.use_retinex = use_retinex
        
    def multiscale_retinex(self, img: np.ndarray, 
                          scales: list = [15, 80, 250]) -> np.ndarray:
        """
        Multiscale Retinex for illumination normalization
        
        Args:
            img: Input BGR image
            scales: List of Gaussian kernel sizes
            
        Returns:
            Enhanced image
        """
        img_float = img.astype(np.float32) + 1.0
        img_log = np.log(img_float)
        
        retinex = np.zeros_like(img_float)
        
        for scale in scales:
            gaussian = cv2.GaussianBlur(img_float, (0, 0), scale)
            gaussian_log = np.log(gaussian)
            retinex += (img_log - gaussian_log)
        
        retinex = retinex / len(scales)
        
        # Simplest color balance
        retinex = self._simplest_color_balance(retinex)
        
        return retinex
    
    def _simplest_color_balance(self, img: np.ndarray, 
                                percent: float = 1) -> np.ndarray:
        """Apply simplest color balance"""
        out_channels = []
        for channel in cv2.split(img):
            # Flatten and sort
            flat = channel.flatten()
            flat = np.sort(flat)
            
            # Calculate percentiles
            n_vals = len(flat)
            low_val = flat[int(n_vals * percent / 100)]
            high_val = flat[int(n_vals * (100 - percent) / 100)]
            
            # Clip and normalize
            channel = np.clip(channel, low_val, high_val)
            channel = ((channel - low_val) / (high_val - low_val) * 255)
            out_channels.append(channel.astype(np.uint8))
        
        return cv2.merge(out_channels)
    
    def apply_clahe(self, img: np.ndarray, 
                    clip_limit: float = 2.0, 
                    tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            img: Input BGR image
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, 
                               tileGridSize=tile_grid_size)
        l = clahe.apply(l)
        
        # Merge and convert back
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def crop_and_resize(self, img: np.ndarray, 
                       target_size: Optional[int] = None) -> np.ndarray:
        """
        Crop to circular ROI and resize
        
        Args:
            img: Input image
            target_size: Target size (default: self.image_size)
            
        Returns:
            Cropped and resized image
        """
        if target_size is None:
            target_size = self.image_size
            
        # Convert to grayscale for finding ROI
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Threshold to find retina region
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                                      cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (retina)
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Add small margin
            margin = 10
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(img.shape[1] - x, w + 2 * margin)
            h = min(img.shape[0] - y, h + 2 * margin)
            
            # Crop
            img = img[y:y+h, x:x+w]
        
        # Resize
        img = cv2.resize(img, (target_size, target_size), 
                        interpolation=cv2.INTER_AREA)
        
        return img
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Args:
            image_path: Path to input image
            
        Returns:
            Preprocessed image
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Apply Multiscale Retinex
        if self.use_retinex:
            img = self.multiscale_retinex(img)
        
        # Apply CLAHE
        if self.use_clahe:
            img = self.apply_clahe(img)
        
        # Crop and resize
        img = self.crop_and_resize(img)
        
        return img
    
    def get_train_transforms(self) -> A.Compose:
        """Get training augmentation pipeline"""
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.Flip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, 
                              rotate_limit=45, p=0.5),
            A.OneOf([
                A.OpticalDistortion(p=0.3),
                A.GridDistortion(p=0.3),
            ], p=0.3),
            A.OneOf([
                A.GaussNoise(p=0.3),
                A.GaussianBlur(p=0.3),
            ], p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, 
                                      contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, 
                               sat_shift_limit=30, 
                               val_shift_limit=20, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    
    def get_val_transforms(self) -> A.Compose:
        """Get validation/test transforms (no augmentation)"""
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


class BenGrahamPreprocessor:
    """
    Ben Graham's preprocessing method for retinal images
    (winner of Kaggle DR competition)
    """
    
    def __init__(self, image_size: int = 512, scale: int = 300):
        self.image_size = image_size
        self.scale = scale
    
    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Apply Ben Graham preprocessing
        
        Args:
            image_path: Path to input image
            
        Returns:
            Preprocessed image
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Subtract local average color
        img = cv2.addWeighted(img, 4, 
                             cv2.GaussianBlur(img, (0, 0), self.scale/30), -4, 
                             128)
        
        # Remove outer 10% of image boundary
        b = np.zeros(img.shape)
        cv2.circle(b, (img.shape[1]//2, img.shape[0]//2), 
                  int(self.scale*0.9), (1, 1, 1), -1, 8, 0)
        img = img * b + 128 * (1 - b)
        
        # Resize
        img = cv2.resize(img, (self.image_size, self.image_size))
        
        return img.astype(np.uint8)
