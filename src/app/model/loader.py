"""
Model loading and device management for Daylily AI Avatar.

Handles dynamic device selection, model versioning, and
deterministic execution with Hugging Face integration.
"""

import hashlib
import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
import torch.backends.cudnn
from diffusers import DiffusionPipeline, StableDiffusionPipeline

from .hf_manager import HuggingFaceManager, hf_manager
from typing import Any, Dict, Optional, Union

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
class ModelInfo:
    """Enhanced model information with HF integration."""

    model_id: str
    local_path: str
    safetensors_used: bool
    variant: Optional[str]
    config: ModelConfig
    device: str
    memory_usage: float
    load_time: float
    checksum: str
    is_hf_model: bool = True
    pipeline: Optional[Any] = None  # Store the actual pipeline


@dataclass
class ModelMetadata:
    """Metadata for loaded models (legacy compatibility)."""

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
        self.cache_dir = (
            Path(cache_dir) if cache_dir else Path.home() / ".cache" / "daylily"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.device = self._detect_device()
        self.loaded_models: Dict[str, Any] = {}
        self.model_metadata: Dict[str, ModelMetadata] = {}

        self._setup_deterministic_execution()
        logger.info(f"ModelLoader initialized with device: {self.device}")

    def _detect_device(self) -> torch.device:
        """Detect the best available device for inference."""
        if torch.cuda.is_available():
            try:
                device = torch.device("cuda")
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logger.info(f"Using CUDA device: {gpu_name} ({gpu_memory:.1f} GB)")
                return device
            except (AssertionError, RuntimeError) as e:
                logger.warning(f"CUDA available but device properties inaccessible: {e}")
                device = torch.device("cpu")
                logger.warning("Falling back to CPU device - performance will be limited")
                return device
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using MPS (Metal Performance Shaders) device")
            return device
        else:
            device = torch.device("cpu")
            logger.warning("Using CPU device - performance will be limited")
            return device

    def _setup_deterministic_execution(self):
        """Configure PyTorch for deterministic execution with performance optimizations."""
        import os
        
        # Set random seeds
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        # Configure deterministic algorithms with CuBLAS workspace for CUDA >= 10.2
        try:
            if torch.cuda.is_available():
                # Set CuBLAS workspace config to avoid deterministic warnings
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:
            logger.warning(f"Could not enable deterministic algorithms: {e}")

        # Configure cuDNN for performance and reproducibility balance
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = (
                False  # Set to True for consistent input sizes
            )
            torch.backends.cuda.matmul.allow_tf32 = (
                True  # Enable TF32 for faster computation
            )
            torch.backends.cudnn.allow_tf32 = True

            # Enable memory efficient attention if available
            try:
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(False)  # Disable slower math SDP
                logger.info("Enabled memory efficient attention backends")
            except Exception:
                pass

            logger.info("Configured CUDA for optimized deterministic execution")

    def _compute_model_checksum(self, model_path: Path) -> Optional[str]:
        """Compute checksum for model files."""
        if not model_path.exists():
            return None

        hasher = hashlib.sha256()
        if model_path.is_file():
            with open(model_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)
        else:
            # For directories, hash all files
            for file_path in sorted(model_path.rglob("*")):
                if file_path.is_file():
                    with open(file_path, "rb") as f:
                        for chunk in iter(lambda: f.read(4096), b""):
                            hasher.update(chunk)

        return hasher.hexdigest()

    def load_model(
        self,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        config: Optional[ModelConfig] = None,
    ) -> ModelInfo:
        """
        Load a model from Hugging Face or local path with safetensors preference.

        Args:
            model_id: Hugging Face model identifier
            model_path: Local path to model (overrides model_id)
            device: Target device (overrides auto-detection)
            config: Model configuration

        Returns:
            ModelInfo object with loaded model details
        """
        start_time = time.time()

        # Use provided config or create default
        if config is None:
            config = ModelConfig(
                model_id=model_id or "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                use_safetensors=True,
            )

        # Determine target device
        target_device = device or str(self.device)

        # Build model key for caching
        model_key = f"{config.model_id}_{config.variant or 'default'}_{target_device}"

        if model_key in self.loaded_models:
            logger.info(f"Using cached model: {model_key}")
            return self.loaded_models[model_key]

        logger.info(
            "Loading model",
            extra={
                "model_id": config.model_id,
                "model_path": model_path,
                "device": target_device,
                "use_safetensors": config.use_safetensors,
            },
        )

        # Download model if needed
        local_path = model_path
        safetensors_used = config.use_safetensors

        if not local_path and model_id:
            try:
                # Validate model compatibility first
                compatibility = hf_manager.validate_model_compatibility(model_id)
                if not compatibility["compatible"]:
                    logger.warning(
                        "Model may not be compatible",
                        extra={
                            "model_id": model_id,
                            "warnings": compatibility["warnings"],
                        },
                    )

                # Download the model
                local_path = hf_manager.download_model(
                    model_id=model_id,
                    cache_dir=str(self.cache_dir),
                    use_safetensors=config.use_safetensors,
                )

            except Exception as e:
                logger.error(f"Failed to download model {model_id}: {e}")
                raise

        # Load the pipeline with fallback logic
        pipeline = self._load_pipeline_with_fallback(config, local_path, target_device)
        
        # Update safetensors_used based on the final config state
        safetensors_used = config.use_safetensors

        # Apply optimizations
        pipeline = self._apply_optimizations(pipeline, config, target_device)

        # Calculate memory usage
        memory_usage = self._calculate_memory_usage(target_device)

        # Calculate checksum
        checksum = self._compute_model_checksum(Path(local_path)) if local_path else ""

        # Create model info
        model_info = ModelInfo(
            model_id=config.model_id,
            local_path=local_path or "",
            safetensors_used=safetensors_used,
            variant=config.variant,
            config=config,
            device=target_device,
            memory_usage=memory_usage,
            load_time=time.time() - start_time,
            checksum=checksum,
            is_hf_model=bool(model_id),
            pipeline=pipeline,  # Store the optimized pipeline
        )

        # Cache the loaded model
        self.loaded_models[model_key] = model_info

        logger.info(
            "Model loaded successfully",
            extra={
                "model_id": config.model_id,
                "load_time": f"{model_info.load_time:.2f}s",
                "memory": f"{memory_usage:.2f}GB",
                "safetensors_used": safetensors_used,
                "device": target_device,
            },
        )

        return model_info

    def _load_pipeline_with_fallback(
        self, config: ModelConfig, local_path: str, target_device: str
    ) -> DiffusionPipeline:
        """Load pipeline with safetensors fallback logic."""
        load_kwargs = {
            "torch_dtype": config.torch_dtype,
            "cache_dir": str(self.cache_dir),
        }

        if config.variant:
            load_kwargs["variant"] = config.variant

        # Try with safetensors first
        if config.use_safetensors:
            try:
                load_kwargs["use_safetensors"] = True
                logger.info("Attempting to load with safetensors=True")

                if "stable-diffusion" in config.model_id.lower():
                    pipeline = StableDiffusionPipeline.from_pretrained(
                        local_path or config.model_id, **load_kwargs
                    )
                else:
                    pipeline = DiffusionPipeline.from_pretrained(
                        local_path or config.model_id, **load_kwargs
                    )

                logger.info("Successfully loaded with safetensors")
                return pipeline

            except Exception as e:
                logger.warning(
                    f"Safetensors loading failed, falling back to regular weights: {e}"
                )
                config.use_safetensors = False

        # Fallback to regular weights
        try:
            load_kwargs["use_safetensors"] = False
            logger.info("Loading with safetensors=False (fallback)")

            if "stable-diffusion" in config.model_id.lower():
                pipeline = StableDiffusionPipeline.from_pretrained(
                    local_path or config.model_id, **load_kwargs
                )
            else:
                pipeline = DiffusionPipeline.from_pretrained(
                    local_path or config.model_id, **load_kwargs
                )

            logger.info("Successfully loaded with regular weights")
            return pipeline

        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            raise

    def load_diffusion_model(self, config: ModelConfig) -> DiffusionPipeline:
        """
        Legacy method for backward compatibility.

        Args:
            config: Model configuration

        Returns:
            Loaded diffusion pipeline
        """
        logger.warning("load_diffusion_model is deprecated, use load_model instead")
        model_info = self.load_model(config=config)

        # Return the pipeline from the cached model
        # This is a simplified approach for backward compatibility
        return self._get_pipeline_from_model_info(model_info)

    def _get_pipeline_from_model_info(self, model_info: ModelInfo) -> DiffusionPipeline:
        """Extract pipeline from model info."""
        if model_info.pipeline is not None:
            return model_info.pipeline
        else:
            # Fallback: reload with optimizations applied
            pipeline = self._load_pipeline_with_fallback(
                model_info.config, model_info.local_path, model_info.device
            )
            pipeline = self._apply_optimizations(pipeline, model_info.config, model_info.device)
            return pipeline

    def _apply_optimizations(
        self, pipeline: DiffusionPipeline, config: ModelConfig, target_device: str
    ) -> DiffusionPipeline:
        """Apply device-specific optimizations to the pipeline."""
        # Move to device with optimized settings
        device_type = (
            DeviceType(target_device)
            if target_device in ["cuda", "mps", "cpu"]
            else DeviceType.CUDA
        )

        if device_type == DeviceType.CUDA and torch.cuda.is_available():
            pipeline = pipeline.to(target_device)

            # Enable CUDA-specific optimizations (skip torch.compile for now)
            if hasattr(pipeline, "unet"):
                logger.info(
                    "Skipping torch.compile optimization (Triton not available)"
                )

        elif (
            device_type == DeviceType.MPS
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            pipeline = pipeline.to("mps")
        else:
            pipeline = pipeline.to("cpu")

        # Apply optimizations with performance focus
        if config.enable_attention_slicing:
            # Use auto slicing for optimal memory/speed balance
            pipeline.enable_attention_slicing("auto")
            logger.info("Enabled automatic attention slicing")

        if config.enable_xformers and target_device == "cuda":
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                logger.info("Enabled xFormers memory efficient attention")
            except Exception as e:
                logger.warning(f"Could not enable xFormers: {e}")

        # Smart memory management based on available VRAM
        if target_device == "cuda" and torch.cuda.is_available():
            try:
                total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
                if total_vram <= 8.0:  # For GPUs with 8GB or less VRAM
                    if config.enable_cpu_offload:
                        # Use model CPU offload for better memory efficiency
                        pipeline.enable_model_cpu_offload()
                        logger.info("Enabled model CPU offload for memory optimization")
                    else:
                        # Use VAE slicing to reduce memory usage
                        if hasattr(pipeline, "enable_vae_slicing"):
                            pipeline.enable_vae_slicing()
                            logger.info("Enabled VAE slicing for memory optimization")
                else:
                    # For higher VRAM GPUs, prioritize speed
                    logger.info("High VRAM detected, optimizing for speed over memory")
            except (AssertionError, RuntimeError) as e:
                logger.warning(f"Could not access CUDA device properties: {e}")
                logger.info("Using default memory optimizations")

        # Enable memory efficient attention backends if not using xformers
        if not config.enable_xformers and hasattr(pipeline, "unet"):
            try:
                # Enable memory efficient attention for UNet
                if hasattr(pipeline.unet, "set_attn_processor"):
                    from diffusers.models.attention_processor import AttnProcessor2_0

                    pipeline.unet.set_attn_processor(AttnProcessor2_0())
                    logger.info("Enabled memory efficient attention processor")
            except Exception as e:
                logger.warning(f"Could not set attention processor: {e}")

        return pipeline

    def _calculate_memory_usage(self, device: str) -> float:
        """Calculate current memory usage in GB."""
        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**3
        return 0.0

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
            try:
                info.update(
                    {
                        "cuda_version": torch.version.cuda,
                        "gpu_name": torch.cuda.get_device_name(0),
                        "gpu_memory_total": torch.cuda.get_device_properties(0).total_memory
                        / 1024**3,
                        "gpu_memory_allocated": torch.cuda.memory_allocated() / 1024**3,
                        "gpu_memory_cached": torch.cuda.memory_reserved() / 1024**3,
                    }
                )
            except (AssertionError, RuntimeError) as e:
                info.update(
                    {
                        "cuda_version": torch.version.cuda,
                        "gpu_error": str(e),
                        "gpu_accessible": False,
                    }
                )
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info.update(
                {
                    "mps_available": True,
                }
            )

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
        torch_dtype=torch.float32,  # Use float32 for better stability
        enable_attention_slicing=True,
        enable_xformers=False,  # Disable xformers to avoid issues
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
