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

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.app.model.loader import ModelLoader, ModelConfig, get_default_config
from src.app.model.runner import InferencePipeline, InferenceConfig, create_inference_config
from src.app.utils import setup_logging, get_system_info, monitor_gpu_memory, PerformanceProfiler

logger = setup_logging(level="INFO")


def print_system_info():
    """Print system information."""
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


def run_demo(model_name: str = "tiny-stable-diffusion", prompt: str = None):
    """Run the local demo."""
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
        
        # Load model
        print(f"Loading model: {model_name}")
        with profiler.profile("model_loading"):
            config = get_default_config(model_name)
            if model_name == "tiny-stable-diffusion":
                config.model_id = "segmind/tiny-sd"
            pipeline.load_model(config)
        
        print(f"Model loaded successfully on device: {model_loader.device}")
        
        # Monitor GPU memory after model loading
        gpu_memory = monitor_gpu_memory()
        if gpu_memory["available"]:
            print(f"GPU Memory - Allocated: {gpu_memory['allocated']:.2f} GB, "
                  f"Total: {gpu_memory['total']:.2f} GB")
        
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
        
        # Run inference
        with profiler.profile("inference"):
            result = pipeline.generate(inference_config)
        
        print(f"\nGeneration completed!")
        print(f"Inference time: {result.inference_time:.2f} seconds")
        print(f"Steps completed: {result.steps_completed}")
        print(f"Seed used: {result.seed}")
        
        # Save result
        output_dir = Path("demo_output")
        output_dir.mkdir(exist_ok=True)
        
        timestamp = int(time.time())
        for i, image in enumerate(result.images):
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
        sys.exit(1)


def run_streaming_demo(model_name: str = "tiny-stable-diffusion", prompt: str = None):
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
        if model_name == "tiny-stable-diffusion":
            config.model_id = "segmind/tiny-sd"
        pipeline.load_model(config)
        
        # Use provided prompt or default
        if prompt is None:
            prompt = "A friendly AI avatar, professional appearance, modern digital art style"
        
        print(f"Generating with streaming: '{prompt}'")
        print("Progress updates:")
        
        # Create streaming config
        inference_config = create_inference_config(
            prompt=prompt,
            width=512,
            height=512,
            steps=20,
            guidance=7.5,
            seed=123,
            streaming=True
        )
        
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
                for i, image in enumerate(update_or_result.images):
                    output_path = output_dir / f"streaming_demo_{timestamp}_{i}.png"
                    if hasattr(image, 'save'):
                        image.save(output_path)
                        print(f"Saved: {output_path}")
        
    except Exception as e:
        logger.error(f"Streaming demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Daylily AI Avatar Local Demo")
    parser.add_argument("--model", default="tiny-stable-diffusion", 
                       help="Model to use (default: tiny-stable-diffusion)")
    parser.add_argument("--prompt", help="Custom prompt for generation")
    parser.add_argument("--streaming", action="store_true", 
                       help="Run streaming demo instead of standard demo")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    print("🌸 Daylily AI Avatar - Local Demo")
    print("Real-time AI avatar generation on RTX 3060")
    print()
    
    if args.streaming:
        run_streaming_demo(args.model, args.prompt)
    else:
        run_demo(args.model, args.prompt)


if __name__ == "__main__":
    main()
