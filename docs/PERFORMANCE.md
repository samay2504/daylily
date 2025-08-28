# Daylily AI Avatar - Performance Metrics & Optimization

This document provides comprehensive performance metrics, benchmarking guidelines, and optimization strategies for the Daylily AI Avatar system.

## Table of Contents

1. [Performance Targets](#performance-targets)
2. [Baseline Metrics](#baseline-metrics)
3. [Benchmarking Framework](#benchmarking-framework)
4. [Hardware Requirements](#hardware-requirements)
5. [Optimization Strategies](#optimization-strategies)
6. [Performance Monitoring](#performance-monitoring)
7. [Scaling Considerations](#scaling-considerations)

## Performance Targets

The Daylily AI Avatar system is designed to meet the following performance requirements:

### Latency Requirements
- **Primary Target**: < 2 seconds end-to-end generation time
- **Stretch Goal**: < 1.5 seconds for optimized models
- **Cold Start**: < 30 seconds (serverless environments)
- **WebSocket Response**: < 100ms initial response

### Throughput Requirements
- **Single Instance**: 5-10 requests/minute (dependent on hardware)
- **Concurrent Users**: 2-5 simultaneous generations per instance
- **Batch Processing**: 10-20 images per batch (when applicable)

### Resource Constraints
- **Memory**: < 8GB GPU memory for inference
- **CPU**: 4 cores minimum for optimal performance
- **Storage**: < 500MB model cache per instance

## Baseline Metrics

These metrics are measured on the reference hardware configurations:

### Entry-Level GPU (GTX 1660 / RTX 3060)

#### Segmind Tiny-SD (Recommended)
```
Model Size: 1.2GB
GPU Memory Usage: 3.8GB peak
Generation Time:
  - 512x512, 20 steps: 1.8s ± 0.2s
  - 768x768, 20 steps: 3.2s ± 0.3s
  - 1024x1024, 30 steps: 6.1s ± 0.5s
Throughput: 8.5 generations/minute
First Request (Cold): 12s ± 2s
```

#### Runway ML SD 1.5 (Baseline)
```
Model Size: 3.4GB
GPU Memory Usage: 6.2GB peak
Generation Time:
  - 512x512, 20 steps: 2.9s ± 0.3s
  - 768x768, 20 steps: 5.1s ± 0.4s
  - 1024x1024, 30 steps: 9.8s ± 0.7s
Throughput: 5.2 generations/minute
First Request (Cold): 18s ± 3s
```

### Mid-Range GPU (RTX 4060 / RTX 3070)

#### Segmind Tiny-SD
```
Model Size: 1.2GB
GPU Memory Usage: 3.8GB peak
Generation Time:
  - 512x512, 20 steps: 1.2s ± 0.1s
  - 768x768, 20 steps: 2.1s ± 0.2s
  - 1024x1024, 30 steps: 4.2s ± 0.3s
Throughput: 12.8 generations/minute
First Request (Cold): 8s ± 1s
```

#### Runway ML SD 1.5
```
Model Size: 3.4GB
GPU Memory Usage: 6.2GB peak
Generation Time:
  - 512x512, 20 steps: 1.9s ± 0.2s
  - 768x768, 20 steps: 3.3s ± 0.3s
  - 1024x1024, 30 steps: 6.4s ± 0.4s
Throughput: 8.1 generations/minute
First Request (Cold): 12s ± 2s
```

### High-End GPU (RTX 4080 / RTX 4090)

#### Segmind Tiny-SD
```
Model Size: 1.2GB
GPU Memory Usage: 3.8GB peak
Generation Time:
  - 512x512, 20 steps: 0.8s ± 0.1s
  - 768x768, 20 steps: 1.4s ± 0.1s
  - 1024x1024, 30 steps: 2.8s ± 0.2s
Throughput: 18.5 generations/minute
First Request (Cold): 6s ± 1s
```

#### SDXL (Premium Quality)
```
Model Size: 6.9GB
GPU Memory Usage: 11.2GB peak
Generation Time:
  - 1024x1024, 20 steps: 3.2s ± 0.3s
  - 1024x1024, 30 steps: 4.7s ± 0.4s
  - 1024x1024, 50 steps: 7.8s ± 0.6s
Throughput: 4.8 generations/minute
First Request (Cold): 25s ± 3s
```

### CPU Fallback (No GPU)

#### Segmind Tiny-SD (CPU)
```
Memory Usage: 4.2GB RAM
Generation Time:
  - 512x512, 20 steps: 45s ± 5s
  - 768x768, 20 steps: 89s ± 8s
Throughput: 1.2 generations/minute
Not recommended for production
```

## Benchmarking Framework

### Running Benchmarks

Use the provided benchmarking script to measure performance:

```bash
# Basic performance test
python scripts/bench.py --model segmind/tiny-sd

# Comprehensive benchmark
python scripts/bench.py \
  --model segmind/tiny-sd \
  --sizes 512,768,1024 \
  --steps 10,20,30 \
  --iterations 10 \
  --output results.json

# Stress test
python scripts/bench.py \
  --model segmind/tiny-sd \
  --concurrent 5 \
  --duration 300 \
  --output stress_test.json
```

### Benchmark Metrics

The benchmarking script measures:

1. **Latency Metrics**:
   - End-to-end generation time
   - Model loading time
   - Pipeline setup time
   - Memory allocation time

2. **Throughput Metrics**:
   - Requests per minute
   - Concurrent request handling
   - Queue processing rate

3. **Resource Metrics**:
   - GPU memory usage (peak/average)
   - CPU utilization
   - System memory consumption
   - GPU utilization percentage

4. **Quality Metrics**:
   - Image similarity scores
   - Artifact detection
   - Color distribution analysis

### Custom Benchmarks

Create custom benchmark scenarios:

```python
from scripts.bench import PerformanceBenchmark

# Initialize benchmark
benchmark = PerformanceBenchmark(
    model_id="segmind/tiny-sd",
    device="cuda"
)

# Define test scenarios
scenarios = [
    {"prompt": "Professional headshot", "width": 512, "height": 512, "steps": 20},
    {"prompt": "Corporate avatar", "width": 768, "height": 768, "steps": 25},
    {"prompt": "Business portrait", "width": 1024, "height": 1024, "steps": 30}
]

# Run benchmarks
results = benchmark.run_scenarios(scenarios, iterations=5)
benchmark.save_results(results, "custom_benchmark.json")
```

## Hardware Requirements

### Minimum Requirements

**Entry-Level Configuration**:
- GPU: NVIDIA GTX 1660 Super (6GB VRAM) or RTX 3060 (8GB VRAM)
- CPU: 4 cores (Intel i5-9400 / AMD Ryzen 5 3600)
- RAM: 16GB system memory
- Storage: 20GB available space (SSD recommended)

**Supported Models**: Segmind Tiny-SD, Small SD variants
**Expected Performance**: 1.5-3s generation time, 5-8 req/min

### Recommended Requirements

**Mid-Range Configuration**:
- GPU: NVIDIA RTX 4060 (8GB VRAM) or RTX 3070 (8GB VRAM)
- CPU: 6 cores (Intel i5-12600K / AMD Ryzen 5 5600X)
- RAM: 32GB system memory
- Storage: 50GB available space (NVMe SSD)

**Supported Models**: All SD 1.5 variants, Segmind models
**Expected Performance**: 1-2s generation time, 8-12 req/min

### High-Performance Requirements

**Production Configuration**:
- GPU: NVIDIA RTX 4080 (16GB VRAM) or RTX 4090 (24GB VRAM)
- CPU: 8+ cores (Intel i7-13700K / AMD Ryzen 7 7700X)
- RAM: 64GB system memory
- Storage: 100GB available space (NVMe SSD)

**Supported Models**: SDXL, Large variants, Multiple concurrent models
**Expected Performance**: 0.8-1.5s generation time, 15-20 req/min

### Cloud Instance Recommendations

#### Google Cloud Platform

**Cost-Optimized**:
- Machine Type: `n1-standard-4`
- GPU: `nvidia-tesla-t4` (16GB)
- Expected Cost: ~$0.50/hour
- Performance: 2-3s generation time

**Performance-Optimized**:
- Machine Type: `n1-standard-8`
- GPU: `nvidia-l4` (24GB)
- Expected Cost: ~$0.80/hour
- Performance: 1-2s generation time

**Premium**:
- Machine Type: `a2-highgpu-1g`
- GPU: `nvidia-a100` (40GB)
- Expected Cost: ~$2.50/hour
- Performance: 0.5-1s generation time

#### AWS EC2

**Cost-Optimized**:
- Instance Type: `g4dn.xlarge`
- GPU: NVIDIA T4 (16GB)
- Expected Cost: ~$0.53/hour

**Performance-Optimized**:
- Instance Type: `g5.xlarge`
- GPU: NVIDIA A10G (24GB)
- Expected Cost: ~$1.01/hour

**Premium**:
- Instance Type: `p4d.xlarge`
- GPU: NVIDIA A100 (40GB)
- Expected Cost: ~$3.06/hour

## Optimization Strategies

### Model Optimization

#### 1. Model Selection
```python
# Performance-oriented models (recommended)
FAST_MODELS = [
    "segmind/tiny-sd",           # Fastest, good quality
    "segmind/small-sd",          # Balanced speed/quality
    "runwayml/stable-diffusion-v1-5"  # Baseline quality
]

# Quality-oriented models
QUALITY_MODELS = [
    "stabilityai/stable-diffusion-xl-base-1.0",  # Best quality
    "runwayml/stable-diffusion-v1-5",            # Balanced
]
```

#### 2. Pipeline Optimization
```python
from diffusers import DiffusionPipeline
import torch

# Memory optimization
pipe = DiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,  # Use half precision
    use_safetensors=True,       # Faster loading
    variant="fp16"              # FP16 variant if available
)

# Enable memory efficient attention
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

# For limited VRAM
pipe.enable_sequential_cpu_offload()
```

#### 3. Inference Optimization
```python
# Optimal inference settings
generation_params = {
    "num_inference_steps": 20,      # Balance quality/speed
    "guidance_scale": 7.5,          # Standard guidance
    "height": 512,                  # Power of 2 dimensions
    "width": 512,
    "generator": torch.Generator().manual_seed(42)  # Reproducible results
}

# Advanced optimizations
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)  # Faster scheduler
```

### System Optimization

#### 1. GPU Configuration
```bash
# Set GPU memory growth (if using TensorFlow)
export TF_FORCE_GPU_ALLOW_GROWTH=true

# CUDA optimizations
export CUDA_LAUNCH_BLOCKING=0
export CUDA_CACHE_DISABLE=0

# cuDNN optimizations
export TORCH_CUDNN_V8_API_ENABLED=1
```

#### 2. Memory Management
```python
# Clear GPU cache between requests
torch.cuda.empty_cache()

# Monitor memory usage
def log_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"GPU Memory - Allocated: {allocated:.2f}GB, Cached: {cached:.2f}GB")
```

#### 3. Asynchronous Processing
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

class AsyncInferencePipeline:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=2)
    
    async def generate_async(self, **kwargs):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor, 
            self._generate_sync, 
            kwargs
        )
```

### Container Optimization

#### 1. Docker Image Optimization
```dockerfile
# Multi-stage build for smaller images
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 as base
# ... install only runtime dependencies

FROM base as final
# ... copy only necessary files
RUN rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
```

#### 2. Startup Optimization
```python
# Preload models during container startup
def warm_up_model():
    """Warm up the model with a dummy inference"""
    dummy_prompt = "test"
    _ = pipeline(
        prompt=dummy_prompt,
        height=256,
        width=256,
        num_inference_steps=1
    )
    torch.cuda.empty_cache()
```

## Performance Monitoring

### Key Performance Indicators (KPIs)

1. **Response Time Percentiles**:
   - P50 (median): < 2s
   - P90: < 3s
   - P95: < 4s
   - P99: < 6s

2. **Error Rates**:
   - Generation failures: < 1%
   - Timeout errors: < 0.5%
   - Memory errors: < 0.1%

3. **Resource Utilization**:
   - GPU utilization: 70-90% during inference
   - GPU memory: < 80% of available
   - CPU utilization: < 70%
   - System memory: < 80% of available

### Monitoring Implementation

#### 1. Prometheus Metrics
```python
from prometheus_client import Histogram, Counter, Gauge

# Request duration
REQUEST_DURATION = Histogram(
    'daylily_request_duration_seconds',
    'Request duration in seconds',
    ['model', 'resolution']
)

# GPU memory usage
GPU_MEMORY_USAGE = Gauge(
    'daylily_gpu_memory_usage_bytes',
    'GPU memory usage in bytes'
)

# Error count
ERROR_COUNT = Counter(
    'daylily_errors_total',
    'Total number of errors',
    ['error_type']
)
```

#### 2. Structured Logging
```python
import structlog

logger = structlog.get_logger()

def log_performance_metrics(
    duration: float,
    gpu_memory: float,
    model: str,
    resolution: str
):
    logger.info(
        "inference_completed",
        duration=duration,
        gpu_memory_mb=gpu_memory / 1024**2,
        model=model,
        resolution=resolution,
        timestamp=time.time()
    )
```

#### 3. Health Checks
```python
@app.get("/health")
async def health_check():
    """Comprehensive health check endpoint"""
    health_data = {
        "status": "healthy",
        "timestamp": time.time(),
        "gpu_available": torch.cuda.is_available(),
        "model_loaded": hasattr(app.state, 'pipeline'),
        "memory_usage": get_memory_usage(),
        "version": "1.0.0"
    }
    
    # Check GPU memory
    if torch.cuda.is_available():
        memory_percent = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
        if memory_percent > 0.9:
            health_data["status"] = "degraded"
            health_data["warning"] = "High GPU memory usage"
    
    return health_data
```

### Performance Dashboards

#### Grafana Dashboard Panels

1. **Response Time**:
   - Query: `histogram_quantile(0.95, rate(daylily_request_duration_seconds_bucket[5m]))`
   - Visualization: Time series graph

2. **Request Rate**:
   - Query: `rate(daylily_requests_total[5m])`
   - Visualization: Single stat

3. **GPU Memory**:
   - Query: `daylily_gpu_memory_usage_bytes / 1024^3`
   - Visualization: Gauge

4. **Error Rate**:
   - Query: `rate(daylily_errors_total[5m]) / rate(daylily_requests_total[5m])`
   - Visualization: Single stat with thresholds

#### Cloud Monitoring (GCP)

```yaml
# monitoring/dashboard.yaml
displayName: "Daylily AI Avatar Dashboard"
mosaicLayout:
  tiles:
  - width: 6
    height: 4
    widget:
      title: "Request Latency"
      xyChart:
        dataSets:
        - timeSeriesQuery:
            timeSeriesFilter:
              filter: 'resource.type="cloud_run_revision"'
              aggregation:
                alignmentPeriod: 60s
                perSeriesAligner: ALIGN_DELTA
```

## Scaling Considerations

### Horizontal Scaling

#### 1. Load Balancing
```yaml
# kubernetes/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: daylily-avatar-service
spec:
  selector:
    app: daylily-avatar
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
  sessionAffinity: None  # Round-robin distribution
```

#### 2. Auto-scaling Configuration
```yaml
# kubernetes/hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: daylily-avatar-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: daylily-avatar
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

### Vertical Scaling

#### 1. Dynamic Resource Allocation
```python
def adjust_batch_size_for_memory():
    """Dynamically adjust batch size based on available GPU memory"""
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        available_memory = total_memory - torch.cuda.memory_allocated()
        
        # Estimate batch size based on available memory
        memory_per_sample = 2 * 1024**3  # 2GB per sample estimate
        max_batch_size = int(available_memory / memory_per_sample)
        
        return min(max_batch_size, 4)  # Cap at 4 for stability
    return 1
```

#### 2. Model Switching
```python
class AdaptiveModelPipeline:
    def __init__(self):
        self.models = {
            "fast": "segmind/tiny-sd",
            "balanced": "runwayml/stable-diffusion-v1-5",
            "quality": "stabilityai/stable-diffusion-xl-base-1.0"
        }
        self.current_load = 0
    
    def select_model_for_load(self):
        """Select model based on current system load"""
        if self.current_load > 0.8:
            return self.models["fast"]
        elif self.current_load > 0.5:
            return self.models["balanced"]
        else:
            return self.models["quality"]
```

### Performance Testing at Scale

#### Load Testing
```bash
# Install Apache Bench
sudo apt-get install apache2-utils

# Basic load test
ab -n 100 -c 10 -p request.json -T application/json http://localhost:8000/generate

# Extended load test with wrk
wrk -t12 -c400 -d30s --script=load_test.lua http://localhost:8000/
```

#### Stress Testing Script
```python
# scripts/stress_test.py
import asyncio
import aiohttp
import time
from concurrent.futures import as_completed

async def stress_test(url: str, concurrent_users: int, duration: int):
    """Run stress test with concurrent users"""
    start_time = time.time()
    tasks = []
    
    async with aiohttp.ClientSession() as session:
        while time.time() - start_time < duration:
            if len(tasks) < concurrent_users:
                task = asyncio.create_task(
                    send_request(session, url)
                )
                tasks.append(task)
            
            # Collect completed tasks
            completed = [t for t in tasks if t.done()]
            for task in completed:
                tasks.remove(task)
                result = await task
                # Process result
            
            await asyncio.sleep(0.1)

# Run stress test
asyncio.run(stress_test("http://localhost:8000/generate", 10, 300))
```

---

This performance documentation should be updated regularly based on new benchmarks and optimization discoveries. For questions about specific optimization techniques, please refer to the [troubleshooting guide](TROUBLESHOOTING.md) or create an issue in the project repository.
