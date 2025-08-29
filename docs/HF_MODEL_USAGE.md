# Hugging Face Model Usage Guide

This guide explains how to use the Hugging Face model discovery and dynamic loading features in Daylily AI Avatar.

## Overview

Daylily now supports full integration with Hugging Face Hub, allowing you to:

- Search and discover text-to-image models
- Download models with automatic safetensors preference
- Load models dynamically at runtime
- Support private models with authentication
- Use LoRA adapters and ControlNet (coming soon)

## Quick Start

### 1. Basic Model Selection

```bash
# Search for models
curl "http://localhost:8000/models/search?q=stable-diffusion&limit=5"

# Get model details
curl "http://localhost:8000/models/hf/runwayml/stable-diffusion-v1-5"

# Select a model
curl -X POST -H "Content-Type: application/json" \
  -d '{"model_id":"runwayml/stable-diffusion-v1-5"}' \
  http://localhost:8000/models/select

# Generate with selected model
curl -X POST -H "Content-Type: application/json" \
  -d '{"prompt":"A portrait", "model_id":"runwayml/stable-diffusion-v1-5"}' \
  http://localhost:8000/generate
```

### 2. CLI Usage

```bash
# Use default model
python -m src.cli.demo_cli

# Use specific HF model
python -m src.cli.demo_cli --model-id runwayml/stable-diffusion-v1-5

# Use safetensors format
python -m src.cli.demo_cli --model-id stabilityai/stable-diffusion-2-1 --use-safetensors

# Add LoRA adapter (coming soon)
python -m src.cli.demo_cli --model-id runwayml/stable-diffusion-v1-5 --adapter-lora civitai/portrait-lora
```

## Supported Models

### Recommended Models

| Model ID | Description | VRAM | Safetensors |
|----------|-------------|------|-------------|
| `runwayml/stable-diffusion-v1-5` | Popular SD 1.5 model | 4-6GB | ✅ |
| `stabilityai/stable-diffusion-2-1` | Improved SD 2.1 | 4-6GB | ✅ |
| `stabilityai/stable-diffusion-xl-base-1.0` | High-res SDXL | 8-12GB | ✅ |
| `segmind/tiny-sd` | Lightweight model | 2-4GB | ✅ |

### Model Categories

- **Stable Diffusion 1.x**: `runwayml/stable-diffusion-v1-5`, `CompVis/stable-diffusion-v1-4`
- **Stable Diffusion 2.x**: `stabilityai/stable-diffusion-2-1`, `stabilityai/stable-diffusion-2-base`
- **Stable Diffusion XL**: `stabilityai/stable-diffusion-xl-base-1.0`
- **Community Models**: Search by style, artist, or use case

## Configuration

### Environment Variables

Create a `.env` file (copy from `.env.sample`):

```bash
# Default model (used if not specified)
DEFAULT_MODEL=runwayml/stable-diffusion-v1-5

# Hugging Face authentication
HUGGINGFACE_TOKEN=your_token_here  # Required for private models

# Cache directory for downloaded models
HF_CACHE_DIR=~/.cache/huggingface

# Model preferences
PREFERRED_USE_SAFETENSORS=true

# Performance settings
ENABLE_XFORMERS=true
ENABLE_ATTENTION_SLICING=true
ENABLE_CPU_OFFLOAD=false  # Enable for GPUs with <8GB VRAM
```

### Private Models

For private or gated models:

1. Get your HF token from https://huggingface.co/settings/tokens
2. Set `HUGGINGFACE_TOKEN` environment variable
3. The system will automatically authenticate

```bash
export HUGGINGFACE_TOKEN=hf_your_token_here
```

## API Reference

### Search Models

**GET** `/models/search`

Query parameters:
- `q` (optional): Search query
- `limit` (optional): Max results (default: 50)
- `page` (optional): Page number (default: 1)

```json
{
  "models": [
    {
      "id": "runwayml/stable-diffusion-v1-5",
      "downloads": 50000,
      "likes": 1500,
      "tags": ["stable-diffusion", "text-to-image"],
      "pipeline_tag": "text-to-image",
      "library_name": "diffusers",
      "private": false,
      "gated": false
    }
  ],
  "total_count": 150,
  "page": 1,
  "limit": 50
}
```

### Get Model Metadata

**GET** `/models/hf/{model_id}`

```json
{
  "model_id": "runwayml/stable-diffusion-v1-5",
  "tags": ["stable-diffusion", "text-to-image"],
  "downloads": 50000,
  "likes": 1500,
  "has_safetensors": true,
  "safetensors_files": ["model.safetensors"],
  "model_files": ["model.safetensors", "model.bin"],
  "lora_files": [],
  "controlnet_files": [],
  "private": false,
  "gated": false,
  "compatibility": {
    "compatible": true,
    "is_diffusers": true,
    "is_text2img": true,
    "has_safetensors": true,
    "warnings": []
  }
}
```

### Select Model

**POST** `/models/select`

Request body:
```json
{
  "model_id": "runwayml/stable-diffusion-v1-5",
  "revision": "main",
  "use_safetensors": true
}
```

Response:
```json
{
  "status": "success",
  "model_id": "runwayml/stable-diffusion-v1-5",
  "local_path": "/path/to/cached/model",
  "safetensors_used": true,
  "load_time": 15.2,
  "memory_usage": 4.5,
  "compatibility": {
    "compatible": true,
    "warnings": []
  }
}
```

### Generate with Model

**POST** `/generate`

Include `model_id` in your generation request:

```json
{
  "prompt": "A beautiful portrait",
  "model_id": "runwayml/stable-diffusion-v1-5",
  "num_inference_steps": 20,
  "guidance_scale": 7.5
}
```

## Safetensors Support

### What are Safetensors?

Safetensors is a safer, faster format for storing model weights. Benefits:

- **Security**: Prevents code execution attacks
- **Speed**: Faster loading than pickle-based formats
- **Memory**: More efficient memory usage
- **Integrity**: Built-in checksums

### Automatic Fallback

The system automatically tries safetensors first, then falls back to regular weights:

1. Try loading with `use_safetensors=True`
2. If it fails, retry with `use_safetensors=False`
3. Log the fallback reason for debugging

### Force Safetensors

To require safetensors format:

```python
config = ModelConfig(
    model_id="runwayml/stable-diffusion-v1-5",
    use_safetensors=True
)
```

## Memory Optimization

### GPU Memory Tips

For different VRAM amounts:

**4GB VRAM:**
```bash
ENABLE_CPU_OFFLOAD=true
ENABLE_ATTENTION_SLICING=true
ENABLE_XFORMERS=false
```

**6-8GB VRAM:**
```bash
ENABLE_CPU_OFFLOAD=false
ENABLE_ATTENTION_SLICING=true
ENABLE_XFORMERS=true
```

**12GB+ VRAM:**
```bash
ENABLE_CPU_OFFLOAD=false
ENABLE_ATTENTION_SLICING=false
ENABLE_XFORMERS=true
```

### Model Size Guide

| Model Type | VRAM Usage | Description |
|------------|------------|-------------|
| SD 1.5 | 4-6GB | Standard resolution (512px) |
| SD 2.1 | 4-6GB | Higher quality, 768px |
| SDXL | 8-12GB | High resolution (1024px) |
| Tiny-SD | 2-4GB | Lightweight, fast |

## Troubleshooting

### Common Issues

**1. Model Not Found**
```
Error: Model 'user/model' not found on Hugging Face Hub
```
- Check model ID spelling
- Verify model exists on HuggingFace
- Check if model is private (need token)

**2. Authentication Error**
```
Error: Model is private. Please set HUGGINGFACE_TOKEN environment variable
```
- Get token from HuggingFace settings
- Set `HUGGINGFACE_TOKEN` environment variable
- Make sure token has correct permissions

**3. Out of Memory**
```
RuntimeError: CUDA out of memory
```
- Enable CPU offload: `ENABLE_CPU_OFFLOAD=true`
- Enable attention slicing: `ENABLE_ATTENTION_SLICING=true`
- Use smaller model or reduce batch size

**4. Safetensors Loading Failed**
```
Warning: Safetensors loading failed, falling back to regular weights
```
- This is normal for older models
- Check logs for specific error
- Regular weights will be used automatically

### Debug Mode

Enable verbose logging:

```bash
# CLI
python -m src.cli.demo_cli --verbose

# Server
LOG_LEVEL=DEBUG python -m uvicorn src.app.server:app
```

### Performance Profiling

Check model loading performance:

```bash
curl http://localhost:8000/performance
```

## Advanced Usage

### Custom Model Collections

Create model presets in your application:

```python
PRESET_MODELS = {
    "portrait": "runwayml/stable-diffusion-v1-5",
    "anime": "hakurei/waifu-diffusion",
    "artistic": "stabilityai/stable-diffusion-2-1",
    "fast": "segmind/tiny-sd"
}
```

### Model Switching

Switch models during runtime:

```python
# Load first model
response = requests.post("/models/select", json={
    "model_id": "runwayml/stable-diffusion-v1-5"
})

# Generate some images
generate_images(prompt="portraits")

# Switch to different model
response = requests.post("/models/select", json={
    "model_id": "stabilityai/stable-diffusion-2-1"
})

# Generate with new model
generate_images(prompt="landscapes")
```

### Batch Processing

Process multiple models efficiently:

```python
models = [
    "runwayml/stable-diffusion-v1-5",
    "stabilityai/stable-diffusion-2-1",
    "stabilityai/stable-diffusion-xl-base-1.0"
]

for model_id in models:
    # Select model
    select_model(model_id)
    
    # Generate test images
    results = generate_batch(prompts)
    
    # Save results with model name
    save_results(results, model_id)
```

## Coming Soon

### LoRA Adapters

```bash
# Load base model with LoRA
python -m src.cli.demo_cli \
  --model-id runwayml/stable-diffusion-v1-5 \
  --adapter-lora civitai/portrait-lora
```

### ControlNet Integration

```bash
# Use ControlNet for pose control
python -m src.cli.demo_cli \
  --model-id runwayml/stable-diffusion-v1-5 \
  --controlnet lllyasviel/sd-controlnet-openpose
```

### Model Quantization

- 8-bit and 4-bit quantized models
- Further VRAM reduction
- Maintained quality with faster inference

## Support

For issues and questions:

1. Check the troubleshooting section
2. Enable debug logging
3. Check model compatibility
4. Verify HuggingFace status

## References

- [Hugging Face Diffusers Documentation](https://huggingface.co/docs/diffusers)
- [Safetensors Format](https://github.com/huggingface/safetensors)
- [Stable Diffusion Models](https://huggingface.co/models?pipeline_tag=text-to-image)
- [HuggingFace Model Hub](https://huggingface.co/models)
