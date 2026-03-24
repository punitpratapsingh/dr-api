import os
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Application settings and configuration"""
    
    # Application
    APP_NAME: str = "DR Screening System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # API
    API_V1_PREFIX: str = "/api/v1"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"
    UPLOADS_DIR: Path = BASE_DIR / "uploads"
    OUTPUTS_DIR: Path = BASE_DIR / "outputs"
    LOGS_DIR: Path = BASE_DIR / "logs"
    
    # Dataset
    DATASET_PATH: Optional[str] = None
    TRAIN_CSV: str = "trainLabels.csv"
    TEST_CSV: str = "testLabels.csv"
    
    # Model Configuration
    MODEL_NAME: str = "dr_hybrid_model"
    BATCH_SIZE: int = 8
    NUM_WORKERS: int = 4
    NUM_CLASSES: int = 5
    IMAGE_SIZE: int = 512
    
    # Training
    LEARNING_RATE: float = 1e-4
    EPOCHS: int = 50
    EARLY_STOPPING_PATIENCE: int = 10
    
    # LoRA Configuration
    LORA_R: int = 8
    LORA_ALPHA: int = 16
    LORA_DROPOUT: float = 0.1
    
    # Preprocessing
    USE_CLAHE: bool = True
    USE_MULTISCALE_RETINEX: bool = True
    AUGMENTATION_PROBABILITY: float = 0.5
    
    # Quantization
    USE_QUANTIZATION: bool = False
    QUANTIZATION_BACKEND: str = "fbgemm"
    
    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # CORS
    CORS_ORIGINS: list = ["*"]
    
    # Database (Optional)
    DATABASE_URL: Optional[str] = None
    
    # Device
    DEVICE: str = "cuda"  # cuda, cpu, mps
    
    class Config:
        env_file = ".env"
        case_sensitive = True

    def create_directories(self):
        """Create necessary directories"""
        for dir_path in [
            self.DATA_DIR,
            self.MODELS_DIR,
            self.UPLOADS_DIR,
            self.OUTPUTS_DIR,
            self.LOGS_DIR,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

settings = Settings()
settings.create_directories()
