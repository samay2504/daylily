"""
Inference pipeline for Daylily AI Avatar.

Provides end-to-end inference with streaming support and performance optimization.
"""

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import torch
from diffusers import DiffusionPipeline
from PIL import Image

from .loader import ModelConfig, ModelLoader
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference pipeline."""

    prompt: str
    negative_prompt: Optional[str] = None
    num_inference_steps: int = 20
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    seed: Optional[int] = None
    batch_size: int = 1
    enable_streaming: bool = False
    streaming_interval: int = 5  # Steps between streaming updates
    output_format: str = "PIL"  # "PIL", "numpy", "base64"


@dataclass
class InferenceResult:
    """Result from inference pipeline."""

    images: List[Union[Image.Image, np.ndarray, str]]
    prompt: str
    seed: int
    inference_time: float
    steps_completed: int
    metadata: Dict[str, Any]


@dataclass
class StreamingUpdate:
    """Streaming update during inference."""

    step: int
    total_steps: int
    progress: float
    intermediate_image: Optional[Union[Image.Image, str]] = None
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0


class InferencePipeline:
    """
    End-to-end inference pipeline for diffusion models.

    Features:
    - Streaming progressive generation
    - Mixed precision support
    - Memory optimization
    - Batched inference
    - Multiple output formats
    """

    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
        self.current_pipeline: Optional[DiffusionPipeline] = None
        self.device = model_loader.device

    def load_model(self, config: ModelConfig) -> None:
        """Load a diffusion model for inference."""
        self.current_pipeline = self.model_loader.load_diffusion_model(config)
        logger.info(f"Pipeline ready with model: {config.model_id}")

    def _prepare_inputs(self, config: InferenceConfig) -> Dict[str, Any]:
        """Prepare inputs for the diffusion pipeline."""
        inputs = {
            "prompt": config.prompt,
            "num_inference_steps": config.num_inference_steps,
            "guidance_scale": config.guidance_scale,
            "width": config.width,
            "height": config.height,
        }

        if config.negative_prompt:
            inputs["negative_prompt"] = config.negative_prompt

        if config.seed is not None:
            # Ensure generator is on the same device as the pipeline
            pipeline_device = self.current_pipeline.device
            generator = torch.Generator(device=pipeline_device)
            generator.manual_seed(config.seed)
            inputs["generator"] = generator

        return inputs

    def _format_output(
        self, images: List[Image.Image], format_type: str
    ) -> List[Union[Image.Image, np.ndarray, str]]:
        """Convert images to the requested output format."""
        if format_type == "PIL":
            return images
        elif format_type == "numpy":
            return [np.array(img) for img in images]
        elif format_type == "base64":
            base64_images = []
            for img in images:
                buffer = BytesIO()
                img.save(buffer, format="PNG")
                img_str = base64.b64encode(buffer.getvalue()).decode()
                base64_images.append(img_str)
            return base64_images
        else:
            raise ValueError(f"Unsupported output format: {format_type}")

    @torch.inference_mode()
    def generate(self, config: InferenceConfig) -> InferenceResult:
        """
        Generate images using the diffusion pipeline.

        Args:
            config: Inference configuration

        Returns:
            InferenceResult with generated images and metadata
        """
        if self.current_pipeline is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        start_time = time.time()  # Track inference timing

        # Prepare inputs
        inputs = self._prepare_inputs(config)

        # Generate images with proper error handling
        try:
            # Disable autocast to avoid potential NaN issues
            with torch.no_grad():
                result = self.current_pipeline(**inputs)
                images = result.images

            # Validate images are not empty or corrupted
            if not images or len(images) == 0:
                raise RuntimeError("No images generated")

            # Check for invalid values in images
            for i, img in enumerate(images):
                if img is None:
                    raise RuntimeError(f"Generated image {i} is None")
                # Convert to numpy to check for invalid values
                img_array = np.array(img)
                if np.any(np.isnan(img_array)) or np.any(np.isinf(img_array)):
                    logger.warning(
                        f"Image {i} contains NaN or inf values, attempting to fix..."
                    )
                    # Replace invalid values with zeros
                    img_array = np.nan_to_num(
                        img_array, nan=0.0, posinf=255.0, neginf=0.0
                    )
                    images[i] = Image.fromarray(img_array.astype(np.uint8))

        except Exception as e:
            logger.error(f"Error during image generation: {e}")
            raise RuntimeError(f"Image generation failed: {str(e)}")

        # Format output
        formatted_images = self._format_output(images, config.output_format)

        # Prepare metadata
        metadata = {
            "model_id": getattr(self.current_pipeline, "model_id", "unknown"),
            "device": str(self.device),
            "torch_dtype": str(inputs.get("generator", torch.float16)),
            "memory_usage": (
                torch.cuda.memory_allocated() / 1024**3
                if torch.cuda.is_available()
                else 0.0
            ),
        }

        return InferenceResult(
            images=formatted_images,
            prompt=config.prompt,
            seed=config.seed or 0,
            inference_time=time.time() - start_time,
            steps_completed=config.num_inference_steps,
            metadata=metadata,
        )

    def generate_streaming(
        self, config: InferenceConfig
    ) -> Generator[StreamingUpdate, None, InferenceResult]:
        """
        Generate images with streaming updates.

        Args:
            config: Inference configuration with streaming enabled

        Yields:
            StreamingUpdate: Progress updates during generation

        Returns:
            InferenceResult: Final result
        """
        if self.current_pipeline is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        start_time = time.time()  # Track timing for streaming generation

        # start_time = time.time()  # TODO: Use for timing metrics

        # Prepare inputs
        inputs = self._prepare_inputs(config)

        # Create optimized callback for streaming updates
        def callback_fn(step: int, timestep: torch.Tensor, latents: torch.Tensor):
            # Only process at specified intervals to reduce overhead
            if step % config.streaming_interval == 0:
                elapsed = 0.0  # time.time() - start_time  # TODO: Implement timing
                progress = step / config.num_inference_steps
                estimated_remaining = (
                    (elapsed / progress) - elapsed if progress > 0 else 0
                )

                # Optionally decode intermediate latents for preview (optimized)
                intermediate_image = None
                # Only decode preview every 5 steps or at key milestones to reduce computation
                should_decode = (step % 5 == 0 and step > 0) or step in [
                    1,
                    config.num_inference_steps // 4,
                    config.num_inference_steps // 2,
                    config.num_inference_steps * 3 // 4,
                ]

                if hasattr(self.current_pipeline, "vae") and should_decode:
                    try:
                        with torch.no_grad():
                            # Use in-place operations where possible to save memory
                            scaling_factor = (
                                self.current_pipeline.vae.config.scaling_factor
                            )
                            latents_scaled = latents / scaling_factor

                            # Decode with optimized settings
                            image = self.current_pipeline.vae.decode(
                                latents_scaled, return_dict=False
                            )[0]

                            # Optimized image processing pipeline
                            image = torch.clamp((image * 0.5 + 0.5), 0, 1)

                            # Move to CPU and convert in one step
                            image_np = (
                                image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
                            )

                            # Fast NaN/inf handling with numpy
                            image_np = np.clip(
                                np.nan_to_num(
                                    image_np, nan=0.5, posinf=1.0, neginf=0.0
                                ),
                                0,
                                1,
                            )

                            # Convert to uint8 with optimized casting
                            image_uint8 = (image_np * 255).astype(np.uint8, copy=False)
                            image = Image.fromarray(image_uint8)

                            if config.output_format == "base64":
                                # Use faster PNG compression
                                buffer = BytesIO()
                                image.save(
                                    buffer,
                                    format="PNG",
                                    optimize=True,
                                    compress_level=1,
                                )
                                intermediate_image = base64.b64encode(
                                    buffer.getvalue()
                                ).decode()
                            else:
                                intermediate_image = image

                    except Exception as e:
                        logger.warning(f"Could not decode intermediate latents: {e}")
                        intermediate_image = None

                update = StreamingUpdate(
                    step=step,
                    total_steps=config.num_inference_steps,
                    progress=progress,
                    intermediate_image=intermediate_image,
                    elapsed_time=elapsed,
                    estimated_remaining=estimated_remaining,
                )

                # This is a generator, so we yield the update
                return update

        # Generate with callback
        inputs["callback"] = callback_fn
        inputs["callback_steps"] = 1

        # Store updates to yield
        updates = []

        # Patch the callback to store updates
        original_callback = inputs["callback"]

        def storing_callback(step, timestep, latents):
            update = original_callback(step, timestep, latents)
            if update:
                updates.append(update)

        inputs["callback"] = storing_callback

        # Use torch.no_grad() for better performance and stability in streaming
        # Avoid autocast to prevent tensor corruption issues
        with torch.no_grad():
            result = self.current_pipeline(**inputs)
            images = result.images

        # Yield all collected updates
        for update in updates:
            yield update

        # Format final output
        formatted_images = self._format_output(images, config.output_format)

        # Prepare metadata
        metadata = {
            "model_id": getattr(self.current_pipeline, "model_id", "unknown"),
            "device": str(self.device),
            "streaming_enabled": True,
            "streaming_updates": len(updates),
            "memory_usage": (
                torch.cuda.memory_allocated() / 1024**3
                if torch.cuda.is_available()
                else 0.0
            ),
        }

        return InferenceResult(
            images=formatted_images,
            prompt=config.prompt,
            seed=config.seed or 0,
            inference_time=time.time() - start_time,  # Calculate total inference time
            steps_completed=config.num_inference_steps,
            metadata=metadata,
        )

    async def generate_async(self, config: InferenceConfig) -> InferenceResult:
        """
        Asynchronous version of generate for use in async contexts.

        Args:
            config: Inference configuration

        Returns:
            InferenceResult with generated images and metadata
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.generate, config)

    async def generate_streaming_async(
        self, config: InferenceConfig
    ) -> AsyncGenerator[StreamingUpdate, None]:
        """
        Asynchronous streaming generation.

        Args:
            config: Inference configuration with streaming enabled

        Yields:
            StreamingUpdate: Progress updates during generation
        """
        loop = asyncio.get_event_loop()

        def sync_generator():
            return self.generate_streaming(config)

        generator = await loop.run_in_executor(None, sync_generator)

        # Convert sync generator to async generator
        for update_or_result in generator:
            if isinstance(update_or_result, StreamingUpdate):
                yield update_or_result
            else:
                # Final result - yield it as completion update
                yield StreamingUpdate(
                    step=update_or_result.metadata.get("step", 0),
                    total_steps=update_or_result.metadata.get("total_steps", 0),
                    progress=1.0,
                    stage="complete",
                )

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the current pipeline."""
        if self.current_pipeline is None:
            return {"loaded": False}

        info = {
            "loaded": True,
            "device": str(self.device),
            "model_type": type(self.current_pipeline).__name__,
        }

        if hasattr(self.current_pipeline, "config"):
            info["config"] = self.current_pipeline.config

        return info

    def clear_cache(self):
        """Clear GPU memory cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("GPU cache cleared")


# Utility functions for common operations
def create_inference_config(
    prompt: str,
    width: int = 512,
    height: int = 512,
    steps: int = 20,
    guidance: float = 7.5,
    seed: Optional[int] = None,
    streaming: bool = False,
) -> InferenceConfig:
    """Create a basic inference configuration."""
    return InferenceConfig(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        seed=seed,
        enable_streaming=streaming,
    )


def optimize_for_speed(config: InferenceConfig) -> InferenceConfig:
    """Optimize inference config for speed over quality."""
    config.num_inference_steps = min(config.num_inference_steps, 15)
    config.guidance_scale = min(config.guidance_scale, 5.0)
    return config


def optimize_for_quality(config: InferenceConfig) -> InferenceConfig:
    """Optimize inference config for quality over speed."""
    config.num_inference_steps = max(config.num_inference_steps, 30)
    config.guidance_scale = max(config.guidance_scale, 8.0)
    return config


def optimize_for_streaming(config: InferenceConfig) -> InferenceConfig:
    """Optimize inference config for optimal streaming performance."""
    # Balance between quality and performance for real-time updates
    config.num_inference_steps = 16  # Optimized step count for streaming
    config.guidance_scale = 6.0  # Balanced guidance scale
    config.streaming_interval = 2  # More frequent updates for better UX
    config.enable_streaming = True

    # Use smaller resolution if very large for better streaming performance
    if config.width > 768 or config.height > 768:
        config.width = min(config.width, 768)
        config.height = min(config.height, 768)

    return config
