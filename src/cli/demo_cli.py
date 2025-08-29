#!/usr/bin/env python3
"""
Local demo CLI for Daylily AI Avatar.

Demonstrates avatar generation on the user's RTX 3060 GPU.
"""

import argparse
import time
import sys
from pathlib import Path
import logging
import torch

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.app.model.loader import ModelLoader, ModelConfig, get_default_config
from src.app.model.runner import InferencePipeline, InferenceConfig, create_inference_config
from src.app.model.hf_manager import hf_manager
from src.app.utils import setup_logging, get_system_info, monitor_gpu_memory, PerformanceProfiler

logger = setup_logging(level="INFO")


def get_result_attr(result, attr, default=None):
    """Safely get attribute from result object or dict."""
    if hasattr(result, attr):
        return getattr(result, attr)
    elif isinstance(result, dict):
        return result.get(attr, default)
    return default


def print_system_info():
    """Print system information."""
    try:
        info = get_system_info()
        print("=" * 60)
        print("SYSTEM INFORMATION")
        print("=" * 60)
        print(f"Platform: {info['platform']}")
        print(f"Python: {info['python_version']}")
        print(f"CPU Count: {info['cpu_count']}")
        print(f"Memory: {info.get('total_memory_gb', 'unknown')} GB")
        
        if info['cuda_available']:
            print(f"CUDA: {info.get('cuda_version', 'unknown')}")
            print(f"GPU Count: {info['gpu_count']}")
            for i, gpu in enumerate(info['gpu_devices']):
                print(f"  GPU {i}: {gpu['name']} ({gpu['memory_gb']:.1f} GB)")
        else:
            print("CUDA: Not available")
        
        if info['mps_available']:
            print("MPS: Available (macOS Metal)")
        
        print()
    except Exception as e:
        print("=" * 60)
        print("SYSTEM INFORMATION")
        print("=" * 60)
        print(f"Error getting system info: {e}")
        print()


def run_demo(
    model_name: str = "stabilityai/stable-diffusion-2-1-base", 
    model_id: str = None,
    use_safetensors: bool = True,
    adapter_lora: str = None,
    controlnet: str = None,
    prompt: str = None, 
    exit_on_error: bool = True
):
    """Run the local demo with HF model support."""
    print_system_info()
    
    # Initialize profiler
    profiler = PerformanceProfiler()
    
    try:
        # Initialize model loader
        print("Initializing model loader...")
        with profiler.profile("model_loader_init"):
            model_loader = ModelLoader()
        
        # Initialize inference pipeline
        print("Initializing inference pipeline...")
        with profiler.profile("pipeline_init"):
            pipeline = InferencePipeline(model_loader)
        
        # Load model - prioritize model_id over model_name
        effective_model = model_id or model_name
        print(f"Loading model: {effective_model}")
        
        with profiler.profile("model_loading"):
            if model_id:
                # Use HF manager for model_id
                print(f"Using Hugging Face model: {model_id}")
                
                # Validate model compatibility
                try:
                    compatibility = hf_manager.validate_model_compatibility(model_id)
                    if compatibility["compatible"]:
                        print("✓ Model is compatible with the pipeline")
                        if compatibility["has_safetensors"]:
                            print("✓ Safetensors available")
                        else:
                            print("! No safetensors found, will use regular weights")
                    else:
                        print("⚠ Model may not be fully compatible:")
                        for warning in compatibility["warnings"]:
                            print(f"  - {warning}")
                        
                        if not input("Continue anyway? (y/N): ").lower().startswith('y'):
                            return
                except Exception as e:
                    print(f"⚠ Could not validate model compatibility: {e}")
                
                # Create config with HF settings
                config = ModelConfig(
                    model_id=model_id,
                    use_safetensors=use_safetensors,
                    torch_dtype=torch.float32,  # Use float32 for stability
                    enable_attention_slicing=True,
                    enable_xformers=False,  # Disable for compatibility
                )
                
                # Load via HF manager
                model_info = model_loader.load_model(
                    model_id=model_id,
                    config=config
                )
                
                print(f"✓ Model loaded in {model_info.load_time:.2f}s")
                print(f"  - Local path: {model_info.local_path}")
                print(f"  - Safetensors used: {model_info.safetensors_used}")
                print(f"  - Memory usage: {model_info.memory_usage:.2f} GB")
                
            else:
                # Use legacy model loading
                config = get_default_config(model_name)
                # Set the model_id to the model_name directly for HF models
                config.model_id = model_name
                pipeline.load_model(config)
        
        print(f"Model loaded successfully on device: {model_loader.device}")
        
        # Monitor GPU memory after model loading
        gpu_memory = monitor_gpu_memory()
        if gpu_memory["available"]:
            print(f"GPU Memory - Allocated: {gpu_memory['allocated']:.2f} GB, "
                  f"Total: {gpu_memory['total']:.2f} GB")
        
        # Show adapter info if provided
        if adapter_lora or controlnet:
            print("\nAdapter Configuration:")
            if adapter_lora:
                print(f"  LoRA: {adapter_lora}")
            if controlnet:
                print(f"  ControlNet: {controlnet}")
            print("  Note: Adapter loading not yet implemented in this demo")
        
        # Use provided prompt or default
        if prompt is None:
            prompt = "A professional business avatar, photorealistic, confident smile, professional lighting, corporate headshot style"
        
        print(f"\nGenerating image with prompt: '{prompt}'")
        
        # Create inference config
        inference_config = create_inference_config(
            prompt=prompt,
            width=512,
            height=512,
            steps=20,
            guidance=7.5,
            seed=42,
            streaming=False
        )
        inference_config.output_format = "PIL"
        # Add negative prompt to avoid black/corrupted images
        inference_config.negative_prompt = "black image, dark, void, empty, blank, corrupted, distorted, blurry, low quality"
        
        # Run inference
        with profiler.profile("inference"):
            result = pipeline.generate(inference_config)
        
        print(f"\nGeneration completed!")
        inference_time = get_result_attr(result, 'inference_time', 0.0)
        steps_completed = get_result_attr(result, 'steps_completed', 0)
        seed = get_result_attr(result, 'seed', 'unknown')
        
        print(f"Inference time: {inference_time:.2f} seconds")
        print(f"Steps completed: {steps_completed}")
        print(f"Seed used: {seed}")
        
        # Save result
        output_dir = Path("demo_output")
        output_dir.mkdir(exist_ok=True)
        
        timestamp = int(time.time())
        images = get_result_attr(result, 'images', [])
        for i, image in enumerate(images):
            output_path = output_dir / f"demo_avatar_{timestamp}_{i}.png"
            if hasattr(image, 'save'):  # PIL Image
                image.save(output_path)
                print(f"Saved: {output_path}")
        
        # Print performance stats
        print("\n" + "=" * 60)
        print("PERFORMANCE STATISTICS")
        print("=" * 60)
        stats = profiler.get_stats()
        for operation, metrics in stats.items():
            print(f"{operation}:")
            print(f"  Duration: {metrics['mean']:.3f}s")
            print(f"  Count: {metrics['count']}")
        
        # Final GPU memory check
        gpu_memory_final = monitor_gpu_memory()
        if gpu_memory_final["available"]:
            print(f"\nFinal GPU Memory - Allocated: {gpu_memory_final['allocated']:.2f} GB")
        
        print("\nDemo completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()
        if exit_on_error:
            sys.exit(1)
        else:
            raise


def run_streaming_demo(
    model_name: str = "stabilityai/stable-diffusion-2-1-base", 
    model_id: str = None,
    use_safetensors: bool = True,
    adapter_lora: str = None,
    controlnet: str = None,
    prompt: str = None, 
    exit_on_error: bool = True
):
    """Run streaming demo."""
    print("=" * 60)
    print("STREAMING DEMO")
    print("=" * 60)
    
    try:
        # Initialize components
        model_loader = ModelLoader()
        pipeline = InferencePipeline(model_loader)
        
        # Load model
        config = get_default_config(model_name)
        # Set the model_id to the model_name directly for HF models
        config.model_id = model_name
        pipeline.load_model(config)
        
        # Use provided prompt or default
        if prompt is None:
            prompt = "A friendly AI avatar, professional appearance, modern digital art style"
        
        print(f"Generating with streaming: '{prompt}'")
        print("Progress updates:")
        
        # Create optimized streaming config
        inference_config = create_inference_config(
            prompt=prompt,
            width=512,
            height=512,
            steps=16,  # Optimized for streaming
            guidance=6.0,  # Balanced guidance
            seed=123,
            streaming=True
        )
        
        # Apply streaming optimizations
        from src.app.model.runner import optimize_for_streaming
        inference_config = optimize_for_streaming(inference_config)
        
        print(f"Optimized settings: {inference_config.num_inference_steps} steps, "
              f"{inference_config.guidance_scale} guidance, "
              f"update every {inference_config.streaming_interval} steps")
        
        # Run streaming inference
        start_time = time.time()
        for update_or_result in pipeline.generate_streaming(inference_config):
            if hasattr(update_or_result, 'step'):  # StreamingUpdate
                progress_bar = "█" * int(update_or_result.progress * 20) + "░" * (20 - int(update_or_result.progress * 20))
                print(f"  Step {update_or_result.step:2d}/{update_or_result.total_steps} "
                      f"[{progress_bar}] {update_or_result.progress:.1%} "
                      f"({update_or_result.elapsed_time:.1f}s elapsed)")
            else:  # Final result
                total_time = time.time() - start_time
                print(f"\nStreaming completed in {total_time:.2f}s")
                
                # Save result
                output_dir = Path("demo_output")
                output_dir.mkdir(exist_ok=True)
                
                timestamp = int(time.time())
                images = get_result_attr(update_or_result, 'images', [])
                for i, image in enumerate(images):
                    output_path = output_dir / f"streaming_demo_{timestamp}_{i}.png"
                    if hasattr(image, 'save'):
                        image.save(output_path)
                        print(f"Saved: {output_path}")
        
    except Exception as e:
        logger.error(f"Streaming demo failed: {e}")
        import traceback
        traceback.print_exc()
        if exit_on_error:
            sys.exit(1)
        else:
            raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Daylily AI Avatar Local Demo")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-2-1-base", 
                       help="Model to use (default: stabilityai/stable-diffusion-2-1-base)")
    parser.add_argument("--model-id", help="Hugging Face model ID (overrides --model)")
    parser.add_argument("--use-safetensors", action="store_true", default=True,
                       help="Use safetensors format if available (default: True)")
    parser.add_argument("--adapter-lora", help="LoRA adapter model ID or path")
    parser.add_argument("--controlnet", help="ControlNet adapter model ID or path")
    parser.add_argument("--prompt", help="Custom prompt for generation")
    parser.add_argument("--streaming", action="store_true", 
                       help="Run streaming demo instead of standard demo")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Enable verbose logging")
    parser.add_argument("--system-info", action="store_true",
                       help="Print system information and exit")
    parser.add_argument("--demo", action="store_true",
                       help="Run demo (default behavior)")
    
    args = parser.parse_args()
    
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.DEBUG)
    
    # Handle system info option first
    if args.system_info:
        print_system_info()
        # Don't return early - allow demo to run too if requested
    
    # Only print header and run demo if not just system info
    if not args.system_info or args.demo or args.streaming:
        print("🌸 Daylily AI Avatar - Local Demo")
        print("Real-time AI avatar generation with HF model support")
        print()
        
        if args.streaming:
            run_streaming_demo(
                model_name=args.model,
                model_id=args.model_id,
                use_safetensors=args.use_safetensors,
                adapter_lora=args.adapter_lora,
                controlnet=args.controlnet,
                prompt=args.prompt
            )
        else:
            run_demo(
                model_name=args.model,
                model_id=args.model_id,
                use_safetensors=args.use_safetensors,
                adapter_lora=args.adapter_lora,
                controlnet=args.controlnet,
                prompt=args.prompt
            )


if __name__ == "__main__":
    main()
