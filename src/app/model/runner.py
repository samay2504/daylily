"""
Inference pipeline for Daylily AI Avatar.

Provides end-to-end inference with streaming support and performance optimization.
"""

import logging
import time
import asyncio
from typing import Dict, Any, List, Generator, Optional, AsyncGenerator, Union
from dataclasses import dataclass
from io import BytesIO
import base64

import torch
import numpy as np
from PIL import Image
from diffusers import DiffusionPipeline

from .loader import ModelLoader, ModelConfig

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
            generator = torch.Generator(device=self.device)
            generator.manual_seed(config.seed)
            inputs["generator"] = generator
        
        return inputs
    
    def _format_output(self, images: List[Image.Image], format_type: str) -> List[Union[Image.Image, np.ndarray, str]]:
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
        
        start_time = time.time()
        
        # Prepare inputs
        inputs = self._prepare_inputs(config)
        
        # Use autocast for mixed precision if on CUDA
        autocast_context = torch.autocast(device_type=self.device.type, dtype=torch.float16) \
            if self.device.type == "cuda" else torch.no_grad()
        
        with autocast_context:
            # Generate images
            result = self.current_pipeline(**inputs)
            images = result.images
        
        inference_time = time.time() - start_time
        
        # Format output
        formatted_images = self._format_output(images, config.output_format)
        
        # Prepare metadata
        metadata = {
            "model_id": getattr(self.current_pipeline, "model_id", "unknown"),
            "device": str(self.device),
            "torch_dtype": str(inputs.get("generator", torch.float16)),
            "memory_usage": torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
        }
        
        return InferenceResult(
            images=formatted_images,
            prompt=config.prompt,
            seed=config.seed or 0,
            inference_time=inference_time,
            steps_completed=config.num_inference_steps,
            metadata=metadata
        )
    
    def generate_streaming(self, config: InferenceConfig) -> Generator[StreamingUpdate, None, InferenceResult]:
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
        
        start_time = time.time()
        
        # Prepare inputs
        inputs = self._prepare_inputs(config)
        
        # Create callback for streaming updates
        def callback_fn(step: int, timestep: torch.Tensor, latents: torch.Tensor):
            if step % config.streaming_interval == 0:
                elapsed = time.time() - start_time
                progress = step / config.num_inference_steps
                estimated_remaining = (elapsed / progress) - elapsed if progress > 0 else 0
                
                # Optionally decode intermediate latents for preview
                intermediate_image = None
                if hasattr(self.current_pipeline, 'vae') and step > 0:
                    try:
                        with torch.no_grad():
                            # Decode latents to image for preview
                            latents_preview = latents.clone()
                            image = self.current_pipeline.vae.decode(
                                latents_preview / self.current_pipeline.vae.config.scaling_factor,
                                return_dict=False
                            )[0]
                            image = (image / 2 + 0.5).clamp(0, 1)
                            image = image.cpu().permute(0, 2, 3, 1).float().numpy()
                            image = Image.fromarray((image[0] * 255).astype(np.uint8))
                            
                            if config.output_format == "base64":
                                buffer = BytesIO()
                                image.save(buffer, format="PNG")
                                intermediate_image = base64.b64encode(buffer.getvalue()).decode()
                            else:
                                intermediate_image = image
                                
                    except Exception as e:
                        logger.warning(f"Could not decode intermediate latents: {e}")
                
                update = StreamingUpdate(
                    step=step,
                    total_steps=config.num_inference_steps,
                    progress=progress,
                    intermediate_image=intermediate_image,
                    elapsed_time=elapsed,
                    estimated_remaining=estimated_remaining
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
        
        # Use autocast for mixed precision if on CUDA
        autocast_context = torch.autocast(device_type=self.device.type, dtype=torch.float16) \
            if self.device.type == "cuda" else torch.no_grad()
        
        with autocast_context:
            result = self.current_pipeline(**inputs)
            images = result.images
        
        # Yield all collected updates
        for update in updates:
            yield update
        
        inference_time = time.time() - start_time
        
        # Format final output
        formatted_images = self._format_output(images, config.output_format)
        
        # Prepare metadata
        metadata = {
            "model_id": getattr(self.current_pipeline, "model_id", "unknown"),
            "device": str(self.device),
            "streaming_enabled": True,
            "streaming_updates": len(updates),
            "memory_usage": torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
        }
        
        return InferenceResult(
            images=formatted_images,
            prompt=config.prompt,
            seed=config.seed or 0,
            inference_time=inference_time,
            steps_completed=config.num_inference_steps,
            metadata=metadata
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
    
    async def generate_streaming_async(self, config: InferenceConfig) -> AsyncGenerator[StreamingUpdate, None]:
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
                    step=update_or_result.metadata.get('step', 0),
                    total_steps=update_or_result.metadata.get('total_steps', 0),
                    progress=1.0,
                    stage="complete",
                    result=update_or_result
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
    streaming: bool = False
) -> InferenceConfig:
    """Create a basic inference configuration."""
    return InferenceConfig(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        seed=seed,
        enable_streaming=streaming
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
