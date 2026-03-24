import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic, quantize_fx
import torch.quantization as quantization
from typing import Optional
import time
import numpy as np

class ModelQuantizer:
    """
    Model quantization for deployment optimization
    """
    
    def __init__(self, model: nn.Module, device: str = "cpu"):
        """
        Args:
            model: Model to quantize
            device: Device (quantization typically done on CPU)
        """
        self.model = model.cpu()  # Quantization is CPU-only
        self.device = device
    
    def dynamic_quantization(
        self,
        dtype: torch.dtype = torch.qint8,
    ) -> nn.Module:
        """
        Apply dynamic quantization
        
        Dynamic quantization quantizes weights ahead of time but activations
        are quantized dynamically during inference.
        
        Args:
            dtype: Quantization data type
            
        Returns:
            Quantized model
        """
        print("Applying dynamic quantization...")
        
        # Quantize linear and LSTM layers
        quantized_model = quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},
            dtype=dtype
        )
        
        return quantized_model
    
    def static_quantization(
        self,
        calibration_loader: torch.utils.data.DataLoader,
        backend: str = "fbgemm",
    ) -> nn.Module:
        """
        Apply static quantization
        
        Static quantization quantizes both weights and activations based on
        observed distributions from calibration data.
        
        Args:
            calibration_loader: DataLoader for calibration
            backend: Quantization backend ('fbgemm' or 'qnnpack')
            
        Returns:
            Quantized model
        """
        print("Applying static quantization...")
        
        # Set backend
        torch.backends.quantized.engine = backend
        
        # Prepare model for quantization
        self.model.eval()
        self.model.qconfig = quantization.get_default_qconfig(backend)
        
        # Fuse modules if possible
        self.model = self._fuse_modules(self.model)
        
        # Prepare for static quantization
        quantization.prepare(self.model, inplace=True)
        
        # Calibrate with representative data
        print("Calibrating...")
        with torch.no_grad():
            for images, _ in calibration_loader:
                self.model(images)
        
        # Convert to quantized model
        quantized_model = quantization.convert(self.model, inplace=True)
        
        return quantized_model
    
    def _fuse_modules(self, model: nn.Module) -> nn.Module:
        """
        Fuse Conv-BN-ReLU modules
        
        Args:
            model: Model to fuse
            
        Returns:
            Fused model
        """
        # This is a simplified version
        # In practice, you need to specify exact module paths
        try:
            from torch.quantization import fuse_modules
            
            # Example for common patterns
            # You need to adjust this based on your model architecture
            modules_to_fuse = []
            
            # Find fuseable patterns
            for name, module in model.named_modules():
                if isinstance(module, nn.Sequential):
                    # Check if it's a Conv-BN-ReLU pattern
                    children = list(module.children())
                    if len(children) >= 2:
                        if isinstance(children[0], nn.Conv2d) and \
                           isinstance(children[1], nn.BatchNorm2d):
                            if len(children) == 3 and isinstance(children[2], nn.ReLU):
                                modules_to_fuse.append([f"{name}.0", f"{name}.1", f"{name}.2"])
                            else:
                                modules_to_fuse.append([f"{name}.0", f"{name}.1"])
            
            if modules_to_fuse:
                model = fuse_modules(model, modules_to_fuse)
                print(f"Fused {len(modules_to_fuse)} module groups")
        
        except Exception as e:
            print(f"Warning: Module fusion failed: {e}")
        
        return model
    
    def quantization_aware_training(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int = 5,
        backend: str = "fbgemm",
    ) -> nn.Module:
        """
        Quantization-aware training
        
        Args:
            model: Model to train
            train_loader: Training data loader
            num_epochs: Number of fine-tuning epochs
            backend: Quantization backend
            
        Returns:
            Quantized model
        """
        print("Starting quantization-aware training...")
        
        # Set backend
        torch.backends.quantized.engine = backend
        
        # Configure QAT
        model.qconfig = quantization.get_default_qat_qconfig(backend)
        
        # Prepare for QAT
        model = self._fuse_modules(model)
        model_qat = quantization.prepare_qat(model.train())
        
        # Fine-tune with quantization
        optimizer = torch.optim.Adam(model_qat.parameters(), lr=1e-5)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            model_qat.train()
            total_loss = 0
            
            for images, labels in train_loader:
                optimizer.zero_grad()
                
                outputs = model_qat(images)
                if isinstance(outputs, dict):
                    outputs = outputs['logits']
                
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"QAT Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}")
        
        # Convert to quantized model
        model_qat.eval()
        quantized_model = quantization.convert(model_qat)
        
        return quantized_model
    
    def benchmark_model(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
        num_iterations: int = 100,
    ) -> dict:
        """
        Benchmark model performance
        
        Args:
            model: Model to benchmark
            test_loader: Test data loader
            num_iterations: Number of iterations
            
        Returns:
            Dictionary with benchmark results
        """
        print("Benchmarking model...")
        
        model.eval()
        
        # Measure inference time
        times = []
        with torch.no_grad():
            for i, (images, _) in enumerate(test_loader):
                if i >= num_iterations:
                    break
                
                start_time = time.time()
                _ = model(images)
                end_time = time.time()
                
                times.append(end_time - start_time)
        
        # Calculate statistics
        times = np.array(times)
        
        # Measure model size
        model_size = self._get_model_size(model)
        
        results = {
            'avg_inference_time': float(np.mean(times)),
            'std_inference_time': float(np.std(times)),
            'min_inference_time': float(np.min(times)),
            'max_inference_time': float(np.max(times)),
            'throughput': float(1.0 / np.mean(times)),  # samples per second
            'model_size_mb': model_size,
        }
        
        return results
    
    def _get_model_size(self, model: nn.Module) -> float:
        """
        Calculate model size in MB
        
        Args:
            model: Model
            
        Returns:
            Size in MB
        """
        import tempfile
        import os
        
        # Save model to temporary file
        with tempfile.NamedTemporaryFile(delete=False) as f:
            torch.save(model.state_dict(), f)
            temp_path = f.name
        
        # Get file size
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)
        
        # Clean up
        os.unlink(temp_path)
        
        return size_mb
    
    def compare_models(
        self,
        original_model: nn.Module,
        quantized_model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
    ) -> dict:
        """
        Compare original and quantized models
        
        Args:
            original_model: Original model
            quantized_model: Quantized model
            test_loader: Test data loader
            
        Returns:
            Comparison results
        """
        print("Comparing models...")
        
        # Benchmark both models
        original_results = self.benchmark_model(original_model, test_loader)
        quantized_results = self.benchmark_model(quantized_model, test_loader)
        
        # Calculate improvements
        speedup = original_results['avg_inference_time'] / quantized_results['avg_inference_time']
        size_reduction = (1 - quantized_results['model_size_mb'] / original_results['model_size_mb']) * 100
        
        comparison = {
            'original': original_results,
            'quantized': quantized_results,
            'speedup': speedup,
            'size_reduction_percent': size_reduction,
        }
        
        print(f"\nComparison Results:")
        print(f"Speedup: {speedup:.2f}x")
        print(f"Size reduction: {size_reduction:.1f}%")
        print(f"Original size: {original_results['model_size_mb']:.2f} MB")
        print(f"Quantized size: {quantized_results['model_size_mb']:.2f} MB")
        
        return comparison


def quantize_model_for_deployment(
    model: nn.Module,
    calibration_loader: Optional[torch.utils.data.DataLoader] = None,
    quantization_type: str = "dynamic",
    backend: str = "fbgemm",
) -> nn.Module:
    """
    Quantize model for deployment
    
    Args:
        model: Model to quantize
        calibration_loader: Calibration data (for static quantization)
        quantization_type: Type of quantization ('dynamic', 'static', 'qat')
        backend: Quantization backend
        
    Returns:
        Quantized model
    """
    quantizer = ModelQuantizer(model)
    
    if quantization_type == "dynamic":
        quantized_model = quantizer.dynamic_quantization()
    
    elif quantization_type == "static":
        if calibration_loader is None:
            raise ValueError("Calibration loader required for static quantization")
        quantized_model = quantizer.static_quantization(calibration_loader, backend)
    
    elif quantization_type == "qat":
        if calibration_loader is None:
            raise ValueError("Training loader required for QAT")
        quantized_model = quantizer.quantization_aware_training(
            model, calibration_loader, backend=backend
        )
    
    else:
        raise ValueError(f"Unknown quantization type: {quantization_type}")
    
    return quantized_model
