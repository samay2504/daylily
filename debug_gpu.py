#!/usr/bin/env python3
"""
GPU Allocation Diagnostic Script
Reproduces the issue and logs GPU memory usage at each stage.
"""

import torch
import gc
from src.app.model.loader import ModelLoader, ModelConfig
from src.app.model.runner import InferencePipeline, InferenceConfig

def print_gpu_memory(stage: str):
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"[{stage}] GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    else:
        print(f"[{stage}] CUDA not available")

def main():
    print("=== GPU Allocation Diagnostic ===")
    
    # Stage 1: Initial state
    print_gpu_memory("INITIAL")
    
    # Stage 2: Create model loader
    print("\n1. Creating ModelLoader...")
    loader = ModelLoader()
    print_gpu_memory("LOADER_CREATED")
    
    # Stage 3: Create inference pipeline
    print("\n2. Creating InferencePipeline...")
    pipeline = InferencePipeline(loader)
    print_gpu_memory("PIPELINE_CREATED")
    
    # Stage 4: Load model
    print("\n3. Loading model...")
    model_config = ModelConfig(
        model_id="stabilityai/stable-diffusion-2-1-base",
        device_type=None  # Let it auto-detect
    )
    
    try:
        pipeline.load_model(model_config)
        print_gpu_memory("MODEL_LOADED")
        
        # Stage 5: Check loader device
        print(f"\n4. Loader device: {loader.device}")
        print(f"   Loader device type: {type(loader.device)}")
        
        # Stage 6: Check pipeline device
        print(f"   Pipeline device: {pipeline.current_pipeline.device}")
        
        # Stage 7: Check individual component devices
        if hasattr(pipeline.current_pipeline, 'unet'):
            print(f"   UNet device: {next(pipeline.current_pipeline.unet.parameters()).device}")
        if hasattr(pipeline.current_pipeline, 'vae'):
            print(f"   VAE device: {next(pipeline.current_pipeline.vae.parameters()).device}")
        if hasattr(pipeline.current_pipeline, 'text_encoder'):
            print(f"   Text Encoder device: {next(pipeline.current_pipeline.text_encoder.parameters()).device}")
            
        print_gpu_memory("COMPONENTS_CHECKED")
        
        # Stage 7: Prepare for generation (create inputs)
        print("\n5. Preparing inputs...")
        inference_config = InferenceConfig(
            prompt="test prompt",
            seed=42,
            num_inference_steps=2,  # Very fast for testing
            width=256,
            height=256
        )
        
        inputs = pipeline._prepare_inputs(inference_config)
        print_gpu_memory("INPUTS_PREPARED")
        print(f"   Generator device: {inputs.get('generator', 'None')}")
        
        print("\n=== Diagnostic Complete ===")
        
    except Exception as e:
        print(f"Error during model loading: {e}")
        print_gpu_memory("ERROR_STATE")
    
    finally:
        # Cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print_gpu_memory("CLEANUP")

if __name__ == "__main__":
    main()
