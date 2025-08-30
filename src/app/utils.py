"""
Utility functions for Daylily AI Avatar.

Common utilities for image processing, logging, and system monitoring.
"""

import json
import logging
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import structlog
import torch
from PIL import Image, ImageOps

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)


def setup_logging(
    level: str = "INFO", log_file: Optional[Path] = None
) -> logging.Logger:
    """
    Set up structured logging for the application.

    Args:
        level: Logging level
        log_file: Optional log file path

    Returns:
        Configured logger
    """
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, level.upper()),
        handlers=[
            logging.StreamHandler(),
            *([logging.FileHandler(log_file)] if log_file else []),
        ],
    )

    logger = structlog.get_logger()
    logger.info(
        "Logging configured", level=level, log_file=str(log_file) if log_file else None
    )
    return logger


@contextmanager
def timing_context(operation_name: str, logger: Optional[logging.Logger] = None):
    """
    Context manager for timing operations.

    Args:
        operation_name: Name of the operation being timed
        logger: Optional logger for output
    """
    start_time = time.time()
    if logger:
        logger.info(f"Starting {operation_name}")

    try:
        yield
    finally:
        duration = time.time() - start_time
        if logger:
            logger.info(f"Completed {operation_name}", duration=duration)


def get_system_info() -> Dict[str, Any]:
    """
    Get comprehensive system information.

    Returns:
        Dictionary with system details
    """
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "architecture": platform.architecture(),
    }

    # Memory information
    try:
        if platform.system() == "Windows":
            # Use wmic on Windows
            result = subprocess.run(
                ["wmic", "computersystem", "get", "TotalPhysicalMemory", "/value"],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in result.stdout.split("\n"):
                if "TotalPhysicalMemory" in line and "=" in line:
                    memory_bytes = int(line.split("=")[1])
                    info["total_memory_gb"] = memory_bytes / (1024**3)
                    break
        else:
            # Use /proc/meminfo on Linux
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        memory_kb = int(line.split()[1])
                        info["total_memory_gb"] = memory_kb / (1024**2)
                        break
    except Exception:
        info["total_memory_gb"] = "unknown"

    # GPU information
    if torch.cuda.is_available():
        info["cuda_available"] = True
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_devices"] = []

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpu_devices"].append(
                {
                    "name": props.name,
                    "memory_gb": props.total_memory / (1024**3),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    else:
        info["cuda_available"] = False

    # MPS availability (macOS)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info["mps_available"] = True
    else:
        info["mps_available"] = False

    return info


def validate_image_dimensions(
    width: int, height: int, max_pixels: int = 1024 * 1024
) -> tuple[int, int]:
    """
    Validate and potentially adjust image dimensions.

    Args:
        width: Desired width
        height: Desired height
        max_pixels: Maximum total pixels allowed

    Returns:
        Validated (width, height) tuple
    """
    # Ensure dimensions are multiples of 8 (required for many models)
    width = (width // 8) * 8
    height = (height // 8) * 8

    # Ensure minimum dimensions
    width = max(width, 64)
    height = max(height, 64)

    # Check total pixels
    if width * height > max_pixels:
        # Scale down proportionally
        scale = (max_pixels / (width * height)) ** 0.5
        width = int(width * scale // 8) * 8
        height = int(height * scale // 8) * 8

    return width, height


def preprocess_image(
    image: Union[Image.Image, np.ndarray, str, Path],
    target_size: Optional[tuple[int, int]] = None,
    normalize: bool = True,
) -> Image.Image:
    """
    Preprocess an image for model input.

    Args:
        image: Input image (PIL, numpy array, or path)
        target_size: Optional target size (width, height)
        normalize: Whether to normalize pixel values

    Returns:
        Preprocessed PIL Image
    """
    # Load image if path provided
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Convert to RGB if necessary
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize if target size specified
    if target_size:
        width, height = validate_image_dimensions(*target_size)
        image = image.resize((width, height), Image.Resampling.LANCZOS)

    # Normalize if requested
    if normalize:
        # Convert to array, normalize to [-1, 1], convert back
        img_array = np.array(image).astype(np.float32) / 255.0
        img_array = img_array * 2.0 - 1.0
        img_array = ((img_array + 1.0) * 127.5).astype(np.uint8)
        image = Image.fromarray(img_array)

    return image


def postprocess_image(
    image: Union[torch.Tensor, np.ndarray, Image.Image], output_format: str = "PIL"
) -> Union[Image.Image, np.ndarray]:
    """
    Postprocess model output to desired format.

    Args:
        image: Model output image
        output_format: Desired output format ("PIL", "numpy")

    Returns:
        Processed image in requested format
    """
    # Convert tensor to numpy if needed
    if isinstance(image, torch.Tensor):
        if image.dim() == 4:  # Batch dimension
            image = image.squeeze(0)
        if image.dim() == 3 and image.shape[0] in [1, 3]:  # CHW format
            image = image.permute(1, 2, 0)
        image = image.cpu().numpy()

    # Ensure numpy array is in correct range
    if isinstance(image, np.ndarray):
        if image.dtype == np.float32 or image.dtype == np.float64:
            if image.min() >= -1 and image.max() <= 1:
                # Convert from [-1, 1] to [0, 255]
                image = ((image + 1) * 127.5).astype(np.uint8)
            elif image.min() >= 0 and image.max() <= 1:
                # Convert from [0, 1] to [0, 255]
                image = (image * 255).astype(np.uint8)

        # Ensure 3 channels
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)

    # Return in requested format
    if output_format == "PIL":
        if isinstance(image, np.ndarray):
            return Image.fromarray(image)
        return image
    elif output_format == "numpy":
        if isinstance(image, Image.Image):
            return np.array(image)
        return image
    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def create_image_grid(images: List[Image.Image], cols: int = 2) -> Image.Image:
    """
    Create a grid of images.

    Args:
        images: List of PIL Images
        cols: Number of columns in the grid

    Returns:
        Grid image
    """
    if not images:
        raise ValueError("No images provided")

    rows = (len(images) + cols - 1) // cols

    # Get dimensions from first image
    img_width, img_height = images[0].size

    # Create grid
    grid_width = cols * img_width
    grid_height = rows * img_height
    grid = Image.new("RGB", (grid_width, grid_height), (255, 255, 255))

    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        x = col * img_width
        y = row * img_height
        grid.paste(img.resize((img_width, img_height)), (x, y))

    return grid


def monitor_gpu_memory() -> Dict[str, float]:
    """
    Monitor GPU memory usage.

    Returns:
        Dictionary with memory statistics (in GB)
    """
    if not torch.cuda.is_available():
        return {"available": False}

    try:
        device = torch.cuda.current_device()
        
        return {
            "available": True,
            "device": device,
            "allocated": torch.cuda.memory_allocated(device) / 1024**3,
            "cached": torch.cuda.memory_reserved(device) / 1024**3,
            "max_allocated": torch.cuda.max_memory_allocated(device) / 1024**3,
            "total": torch.cuda.get_device_properties(device).total_memory / 1024**3,
        }
    except (AssertionError, RuntimeError) as e:
        # Handle cases where CUDA is available but device properties can't be accessed
        return {"available": False, "error": str(e)}


def clear_gpu_cache():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def save_config(config: Dict[str, Any], path: Path) -> None:
    """
    Save configuration to JSON file.

    Args:
        config: Configuration dictionary
        path: Output file path
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2, default=str)


def load_config(path: Path) -> Dict[str, Any]:
    """
    Load configuration from JSON file.

    Args:
        path: Configuration file path

    Returns:
        Configuration dictionary
    """
    with open(path, "r") as f:
        return json.load(f)


def ensure_directory(path: Path) -> Path:
    """
    Ensure directory exists, create if necessary.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_available_models() -> List[str]:
    """
    Get list of available model IDs.

    Returns:
        List of model identifiers
    """
    return [
        "stabilityai/stable-diffusion-xl-base-1.0",
        "stabilityai/stable-diffusion-2-1",
        "runwayml/stable-diffusion-v1-5",
        "segmind/tiny-sd",
        "prompthero/openjourney",
    ]


class PerformanceProfiler:
    """Simple performance profiler for timing operations."""

    def __init__(self):
        self.timings: Dict[str, List[float]] = {}

    @contextmanager
    def profile(self, operation: str):
        """Profile an operation."""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            if operation not in self.timings:
                self.timings[operation] = []
            self.timings[operation].append(duration)

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get performance statistics."""
        stats = {}
        for operation, times in self.timings.items():
            stats[operation] = {
                "count": len(times),
                "total": sum(times),
                "mean": np.mean(times),
                "std": np.std(times),
                "min": min(times),
                "max": max(times),
                "p50": np.percentile(times, 50),
                "p95": np.percentile(times, 95),
            }
        return stats

    def reset(self):
        """Reset all timings."""
        self.timings.clear()
