"""
Model loading and device management for Daylily AI Avatar.

Handles dynamic device selection, model versioning, and deterministic execution.
"""

import os
import logging
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum

import torch
import torch.backends.cudnn
from diffusers import StableDiffusionPipeline, DiffusionPipeline
from transformers import pipeline as hf_pipeline

logger = logging.getLogger(__name__)


class DeviceType(Enum):
    """Supported device types for inference."""
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


@dataclass
class ModelConfig:
    """Configuration for model loading and inference."""
    model_id: str
    variant: Optional[str] = None
    torch_dtype: torch.dtype = torch.float16
    device_type: Optional[DeviceType] = None
    enable_attention_slicing: bool = True
    enable_xformers: bool = True
    enable_cpu_offload: bool = False
    use_safetensors: bool = True
    cache_dir: Optional[Path] = None


@dataclass
class ModelMetadata:
    """Metadata for loaded models."""
    model_id: str
    version: str
    device: str
    memory_usage: float
    load_time: float
    checksum: str


class ModelLoader:
    """
    Handles loading and management of diffusion models with device optimization.
    
    Features:
    - Dynamic device selection (CUDA -> MPS -> CPU)
    - Deterministic execution control
    - Memory optimization
    - Model versioning and caching
    """
    
    def __init__(self, cache_dir: Optional[Union[str, Path]] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "daylily"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = self._detect_device()
        self.loaded_models: Dict[str, Any] = {}
        self.model_metadata: Dict[str, ModelMetadata] = {}
        
        self._setup_deterministic_execution()
        logger.info(f"ModelLoader initialized with device: {self.device}")
    
    def _detect_device(self) -> torch.device:
        """Detect the best available device for inference."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"Using CUDA device: {gpu_name} ({gpu_memory:.1f} GB)")
            return device
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using MPS (Metal Performance Shaders) device")
            return device
        else:
            device = torch.device("cpu")
            logger.warning("Using CPU device - performance will be limited")
            return device
    
    def _setup_deterministic_execution(self):
        """Configure PyTorch for deterministic execution."""
        # Set random seeds
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        
        # Configure deterministic algorithms
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:
            logger.warning(f"Could not enable deterministic algorithms: {e}")
        
        # Configure cuDNN for reproducibility
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logger.info("Configured CUDA for deterministic execution")
    
    def _compute_model_checksum(self, model_path: Path) -> str:
        """Compute checksum for model files."""
        if not model_path.exists():
            return ""
        
        hasher = hashlib.sha256()
        if model_path.is_file():
            with open(model_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)
        else:
            # For directories, hash all files
            for file_path in sorted(model_path.rglob("*")):
                if file_path.is_file():
                    with open(file_path, 'rb') as f:
                        for chunk in iter(lambda: f.read(4096), b""):
                            hasher.update(chunk)
        
        return hasher.hexdigest()[:16]
    
    def load_diffusion_model(self, config: ModelConfig) -> DiffusionPipeline:
        """
        Load a diffusion model with optimization for the target device.
        
        Args:
            config: Model configuration
            
        Returns:
            Loaded diffusion pipeline
        """
        import time
        start_time = time.time()
        
        model_key = f"{config.model_id}_{config.variant or 'default'}"
        
        if model_key in self.loaded_models:
            logger.info(f"Using cached model: {model_key}")
            return self.loaded_models[model_key]
        
        logger.info(f"Loading diffusion model: {config.model_id}")
        
        # Prepare loading arguments
        load_kwargs = {
            "torch_dtype": config.torch_dtype,
            "use_safetensors": config.use_safetensors,
            "cache_dir": str(self.cache_dir),
        }
        
        if config.variant:
            load_kwargs["variant"] = config.variant
        
        # Load model
        try:
            if "stable-diffusion" in config.model_id.lower():
                pipeline = StableDiffusionPipeline.from_pretrained(
                    config.model_id, **load_kwargs
                )
            else:
                pipeline = DiffusionPipeline.from_pretrained(
                    config.model_id, **load_kwargs
                )
        except Exception as e:
            logger.error(f"Failed to load model {config.model_id}: {e}")
            raise
        
        # Move to device
        device_type = config.device_type or DeviceType(self.device.type)
        if device_type == DeviceType.CUDA and torch.cuda.is_available():
            pipeline = pipeline.to(self.device)
        elif device_type == DeviceType.MPS and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            pipeline = pipeline.to("mps")
        else:
            pipeline = pipeline.to("cpu")
        
        # Apply optimizations
        if config.enable_attention_slicing:
            pipeline.enable_attention_slicing()
            
        if config.enable_xformers and self.device.type == "cuda":
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                logger.info("Enabled xFormers memory efficient attention")
            except Exception as e:
                logger.warning(f"Could not enable xFormers: {e}")
        
        if config.enable_cpu_offload and self.device.type == "cuda":
            pipeline.enable_sequential_cpu_offload()
            logger.info("Enabled sequential CPU offload")
        
        # Cache the model
        self.loaded_models[model_key] = pipeline
        
        # Record metadata
        load_time = time.time() - start_time
        memory_usage = 0.0
        if torch.cuda.is_available():
            memory_usage = torch.cuda.memory_allocated() / 1024**3
        
        checksum = self._compute_model_checksum(self.cache_dir / config.model_id)
        
        self.model_metadata[model_key] = ModelMetadata(
            model_id=config.model_id,
            version=config.variant or "default",
            device=str(pipeline.device),
            memory_usage=memory_usage,
            load_time=load_time,
            checksum=checksum
        )
        
        logger.info(f"Model loaded successfully in {load_time:.2f}s, memory: {memory_usage:.2f}GB")
        return pipeline
    
    def get_model_info(self, model_key: str) -> Optional[ModelMetadata]:
        """Get metadata for a loaded model."""
        return self.model_metadata.get(model_key)
    
    def unload_model(self, model_key: str) -> bool:
        """Unload a model from memory."""
        if model_key in self.loaded_models:
            del self.loaded_models[model_key]
            if model_key in self.model_metadata:
                del self.model_metadata[model_key]
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info(f"Unloaded model: {model_key}")
            return True
        return False
    
    def list_loaded_models(self) -> Dict[str, ModelMetadata]:
        """List all currently loaded models."""
        return self.model_metadata.copy()
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get information about the current device."""
        info = {
            "device": str(self.device),
            "device_type": self.device.type,
        }
        
        if torch.cuda.is_available():
            info.update({
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_total": torch.cuda.get_device_properties(0).total_memory / 1024**3,
                "gpu_memory_allocated": torch.cuda.memory_allocated() / 1024**3,
                "gpu_memory_cached": torch.cuda.memory_reserved() / 1024**3,
            })
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            info.update({
                "mps_available": True,
            })
        
        return info


# Default configurations for common models
DEFAULT_CONFIGS = {
    "stable-diffusion-xl-base-1.0": ModelConfig(
        model_id="stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        enable_attention_slicing=True,
        enable_xformers=True,
    ),
    "stable-diffusion-2-1": ModelConfig(
        model_id="stabilityai/stable-diffusion-2-1",
        torch_dtype=torch.float16,
        enable_attention_slicing=True,
        enable_xformers=True,
    ),
    "tiny-stable-diffusion": ModelConfig(
        model_id="segmind/tiny-sd",
        torch_dtype=torch.float16,
        enable_attention_slicing=True,
    ),
}


def get_default_config(model_name: str) -> ModelConfig:
    """Get default configuration for a known model."""
    return DEFAULT_CONFIGS.get(model_name, ModelConfig(model_id=model_name))
