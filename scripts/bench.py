#!/usr/bin/env python3
"""
Performance benchmarking script for Daylily AI Avatar.

Measures throughput, latency, and memory usage on different hardware configurations.
"""

import argparse
import json
import time
import statistics
import sys
from pathlib import Path
from typing import List, Dict, Any
import psutil
import gc

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.app.model.loader import ModelLoader, ModelConfig, get_default_config
from src.app.model.runner import InferencePipeline, InferenceConfig, create_inference_config
from src.app.utils import setup_logging, get_system_info, monitor_gpu_memory, PerformanceProfiler

logger = setup_logging(level="INFO")


class BenchmarkResult:
    """Container for benchmark results."""
    
    def __init__(self):
        self.device_info = {}
        self.model_info = {}
        self.latency_stats = {}
        self.memory_stats = {}
        self.throughput_stats = {}
        self.error_rate = 0.0
        self.test_config = {}


def measure_cold_start(model_loader: ModelLoader, config: ModelConfig, iterations: int = 3) -> Dict[str, float]:
    """Measure cold start time."""
    logger.info("Measuring cold start performance...")
    
    cold_start_times = []
    
    for i in range(iterations):
        # Clear any existing models
        for model_key in list(model_loader.loaded_models.keys()):
            model_loader.unload_model(model_key)
        
        # Force garbage collection
        gc.collect()
        
        # Measure loading time
        start_time = time.time()
        pipeline = InferencePipeline(model_loader)
        pipeline.load_model(config)
        load_time = time.time() - start_time
        
        cold_start_times.append(load_time)
        logger.info(f"Cold start {i+1}/{iterations}: {load_time:.2f}s")
    
    return {
        "mean": statistics.mean(cold_start_times),
        "std": statistics.stdev(cold_start_times) if len(cold_start_times) > 1 else 0.0,
        "min": min(cold_start_times),
        "max": max(cold_start_times),
        "p50": statistics.median(cold_start_times),
        "p95": cold_start_times[int(0.95 * len(cold_start_times))] if len(cold_start_times) > 1 else cold_start_times[0],
        "samples": cold_start_times
    }


def measure_inference_latency(
    pipeline: InferencePipeline, 
    configs: List[InferenceConfig], 
    iterations: int = 10
) -> Dict[str, float]:
    """Measure inference latency."""
    logger.info(f"Measuring inference latency with {len(configs)} different configs...")
    
    all_times = []
    errors = 0
    
    for config_idx, config in enumerate(configs):
        logger.info(f"Testing config {config_idx + 1}/{len(configs)}: "
                   f"{config.width}x{config.height}, steps={config.num_inference_steps}")
        
        config_times = []
        
        for i in range(iterations):
            try:
                start_time = time.time()
                result = pipeline.generate(config)
                inference_time = time.time() - start_time
                
                config_times.append(inference_time)
                all_times.append(inference_time)
                
                if i == 0:  # Log first iteration details
                    logger.info(f"  First iteration: {inference_time:.2f}s")
                
            except Exception as e:
                logger.error(f"Inference error: {e}")
                errors += 1
        
        if config_times:
            logger.info(f"  Config avg: {statistics.mean(config_times):.2f}s")
    
    if not all_times:
        return {"error": "No successful inferences"}
    
    return {
        "mean": statistics.mean(all_times),
        "std": statistics.stdev(all_times) if len(all_times) > 1 else 0.0,
        "min": min(all_times),
        "max": max(all_times),
        "p50": statistics.median(all_times),
        "p95": all_times[int(0.95 * len(all_times))] if len(all_times) > 1 else all_times[0],
        "samples": len(all_times),
        "errors": errors,
        "error_rate": errors / (len(all_times) + errors) if (len(all_times) + errors) > 0 else 0.0
    }


def measure_memory_usage(pipeline: InferencePipeline, config: InferenceConfig) -> Dict[str, float]:
    """Measure memory usage during inference."""
    logger.info("Measuring memory usage...")
    
    # Clear cache and measure baseline
    pipeline.clear_cache()
    gc.collect()
    
    # System memory baseline
    process = psutil.Process()
    baseline_memory = process.memory_info().rss / 1024**3  # GB
    
    # GPU memory baseline
    gpu_baseline = monitor_gpu_memory()
    
    # Run inference and measure peak memory
    try:
        result = pipeline.generate(config)
        peak_memory = process.memory_info().rss / 1024**3  # GB
        gpu_peak = monitor_gpu_memory()
        
        memory_stats = {
            "system_baseline_gb": baseline_memory,
            "system_peak_gb": peak_memory,
            "system_used_gb": peak_memory - baseline_memory,
        }
        
        if gpu_baseline["available"] and gpu_peak["available"]:
            memory_stats.update({
                "gpu_baseline_gb": gpu_baseline["allocated"],
                "gpu_peak_gb": gpu_peak["allocated"],
                "gpu_used_gb": gpu_peak["allocated"] - gpu_baseline["allocated"],
                "gpu_total_gb": gpu_peak["total"],
                "gpu_utilization": gpu_peak["allocated"] / gpu_peak["total"]
            })
        
        return memory_stats
        
    except Exception as e:
        logger.error(f"Memory measurement error: {e}")
        return {"error": str(e)}


def measure_throughput(pipeline: InferencePipeline, config: InferenceConfig, duration: int = 60) -> Dict[str, float]:
    """Measure throughput over a sustained period."""
    logger.info(f"Measuring throughput for {duration} seconds...")
    
    start_time = time.time()
    end_time = start_time + duration
    completed_inferences = 0
    total_steps = 0
    errors = 0
    
    while time.time() < end_time:
        try:
            inference_start = time.time()
            result = pipeline.generate(config)
            inference_time = time.time() - inference_start
            
            completed_inferences += 1
            total_steps += result.steps_completed
            
            if completed_inferences % 5 == 0:
                elapsed = time.time() - start_time
                current_throughput = completed_inferences / elapsed
                logger.info(f"  {completed_inferences} completed, "
                           f"current throughput: {current_throughput:.2f} inferences/sec")
            
        except Exception as e:
            logger.error(f"Throughput test error: {e}")
            errors += 1
    
    actual_duration = time.time() - start_time
    
    return {
        "duration_sec": actual_duration,
        "completed_inferences": completed_inferences,
        "total_steps": total_steps,
        "errors": errors,
        "inferences_per_sec": completed_inferences / actual_duration,
        "steps_per_sec": total_steps / actual_duration,
        "error_rate": errors / (completed_inferences + errors) if (completed_inferences + errors) > 0 else 0.0
    }


def run_benchmark(
    device: str = "auto",
    model: str = "tiny-stable-diffusion",
    output_file: str = None,
    quick: bool = False
) -> BenchmarkResult:
    """Run comprehensive benchmark."""
    
    result = BenchmarkResult()
    
    # Get system info
    result.device_info = get_system_info()
    
    # Configure test parameters
    if quick:
        latency_iterations = 3
        throughput_duration = 30
        cold_start_iterations = 2
    else:
        latency_iterations = 10
        throughput_duration = 120
        cold_start_iterations = 3
    
    result.test_config = {
        "model": model,
        "device": device,
        "latency_iterations": latency_iterations,
        "throughput_duration": throughput_duration,
        "cold_start_iterations": cold_start_iterations,
        "quick_mode": quick
    }
    
    try:
        # Initialize model loader
        logger.info("Initializing model loader...")
        model_loader = ModelLoader()
        
        # Get model config
        model_config = get_default_config(model)
        if model == "tiny-stable-diffusion":
            model_config.model_id = "segmind/tiny-sd"
        
        result.model_info = {
            "model_id": model_config.model_id,
            "torch_dtype": str(model_config.torch_dtype),
            "device": str(model_loader.device)
        }
        
        # Measure cold start
        result.latency_stats["cold_start"] = measure_cold_start(
            model_loader, model_config, cold_start_iterations
        )
        
        # Initialize pipeline
        pipeline = InferencePipeline(model_loader)
        pipeline.load_model(model_config)
        
        # Create test configurations
        test_configs = [
            create_inference_config("A professional avatar", 512, 512, 20, 7.5, 42),
            create_inference_config("A business headshot", 256, 256, 15, 6.0, 123),
            create_inference_config("An AI assistant avatar", 768, 768, 25, 8.0, 456),
        ]
        
        # Measure inference latency
        result.latency_stats["inference"] = measure_inference_latency(
            pipeline, test_configs, latency_iterations
        )
        
        # Measure memory usage
        memory_config = test_configs[0]  # Use first config for memory test
        result.memory_stats = measure_memory_usage(pipeline, memory_config)
        
        # Measure throughput
        throughput_config = test_configs[1]  # Use smaller config for throughput
        result.throughput_stats = measure_throughput(
            pipeline, throughput_config, throughput_duration
        )
        
        # Calculate error rates
        inference_errors = result.latency_stats["inference"].get("errors", 0)
        throughput_errors = result.throughput_stats.get("errors", 0)
        total_errors = inference_errors + throughput_errors
        total_attempts = (
            result.latency_stats["inference"].get("samples", 0) + 
            result.throughput_stats.get("completed_inferences", 0) + 
            total_errors
        )
        result.error_rate = total_errors / total_attempts if total_attempts > 0 else 0.0
        
        logger.info("Benchmark completed successfully!")
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        result.error_rate = 1.0
        import traceback
        traceback.print_exc()
    
    return result


def save_results(result: BenchmarkResult, output_file: Path):
    """Save benchmark results to files."""
    
    # Save JSON results
    json_file = output_file.with_suffix('.json')
    json_data = {
        "device_info": result.device_info,
        "model_info": result.model_info,
        "latency_stats": result.latency_stats,
        "memory_stats": result.memory_stats,
        "throughput_stats": result.throughput_stats,
        "error_rate": result.error_rate,
        "test_config": result.test_config,
        "timestamp": time.time()
    }
    
    with open(json_file, 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    
    logger.info(f"JSON results saved to: {json_file}")
    
    # Save markdown report
    md_file = output_file.with_suffix('.md')
    with open(md_file, 'w') as f:
        f.write("# Daylily AI Avatar - Performance Benchmark Report\n\n")
        
        # System info
        f.write("## System Information\n\n")
        f.write(f"- **Platform**: {result.device_info.get('platform', 'unknown')}\n")
        f.write(f"- **Python**: {result.device_info.get('python_version', 'unknown')}\n")
        f.write(f"- **CPU**: {result.device_info.get('cpu_count', 'unknown')} cores\n")
        f.write(f"- **Memory**: {result.device_info.get('total_memory_gb', 'unknown')} GB\n")
        
        if result.device_info.get('cuda_available'):
            f.write(f"- **CUDA**: {result.device_info.get('cuda_version', 'unknown')}\n")
            for i, gpu in enumerate(result.device_info.get('gpu_devices', [])):
                f.write(f"- **GPU {i}**: {gpu['name']} ({gpu['memory_gb']:.1f} GB)\n")
        
        # Model info
        f.write(f"\n## Model Configuration\n\n")
        f.write(f"- **Model ID**: {result.model_info.get('model_id', 'unknown')}\n")
        f.write(f"- **Device**: {result.model_info.get('device', 'unknown')}\n")
        f.write(f"- **Precision**: {result.model_info.get('torch_dtype', 'unknown')}\n")
        
        # Performance results
        f.write(f"\n## Performance Results\n\n")
        
        # Cold start
        if "cold_start" in result.latency_stats:
            cs = result.latency_stats["cold_start"]
            f.write(f"### Cold Start Performance\n\n")
            f.write(f"- **Mean**: {cs.get('mean', 0):.2f}s\n")
            f.write(f"- **P95**: {cs.get('p95', 0):.2f}s\n")
            f.write(f"- **Min/Max**: {cs.get('min', 0):.2f}s / {cs.get('max', 0):.2f}s\n\n")
        
        # Inference latency
        if "inference" in result.latency_stats:
            inf = result.latency_stats["inference"]
            f.write(f"### Inference Latency\n\n")
            f.write(f"- **Mean**: {inf.get('mean', 0):.2f}s\n")
            f.write(f"- **P50**: {inf.get('p50', 0):.2f}s\n")
            f.write(f"- **P95**: {inf.get('p95', 0):.2f}s\n")
            f.write(f"- **Min/Max**: {inf.get('min', 0):.2f}s / {inf.get('max', 0):.2f}s\n")
            f.write(f"- **Samples**: {inf.get('samples', 0)}\n")
            f.write(f"- **Error Rate**: {inf.get('error_rate', 0):.1%}\n\n")
        
        # Throughput
        if result.throughput_stats:
            tp = result.throughput_stats
            f.write(f"### Throughput\n\n")
            f.write(f"- **Inferences/sec**: {tp.get('inferences_per_sec', 0):.2f}\n")
            f.write(f"- **Steps/sec**: {tp.get('steps_per_sec', 0):.2f}\n")
            f.write(f"- **Duration**: {tp.get('duration_sec', 0):.1f}s\n")
            f.write(f"- **Total Inferences**: {tp.get('completed_inferences', 0)}\n\n")
        
        # Memory usage
        if result.memory_stats:
            mem = result.memory_stats
            f.write(f"### Memory Usage\n\n")
            f.write(f"- **System Peak**: {mem.get('system_peak_gb', 0):.2f} GB\n")
            if "gpu_peak_gb" in mem:
                f.write(f"- **GPU Peak**: {mem.get('gpu_peak_gb', 0):.2f} GB\n")
                f.write(f"- **GPU Utilization**: {mem.get('gpu_utilization', 0):.1%}\n")
        
        f.write(f"\n---\n*Generated on {time.strftime('%Y-%m-%d %H:%M:%S')}*\n")
    
    logger.info(f"Markdown report saved to: {md_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Daylily AI Avatar Performance Benchmark")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                       help="Device to use for benchmarking")
    parser.add_argument("--model", default="tiny-stable-diffusion",
                       help="Model to benchmark")
    parser.add_argument("--output", "-o", default="perf/benchmarks",
                       help="Output file prefix (without extension)")
    parser.add_argument("--quick", action="store_true",
                       help="Run quick benchmark with fewer iterations")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Daylily AI Avatar - Performance Benchmark")
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Quick mode: {args.quick}")
    print()
    
    # Run benchmark
    result = run_benchmark(
        device=args.device,
        model=args.model,
        quick=args.quick
    )
    
    # Save results
    save_results(result, output_path)
    
    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    
    if "inference" in result.latency_stats:
        inf_stats = result.latency_stats["inference"]
        print(f"Inference Latency - Mean: {inf_stats.get('mean', 0):.2f}s, "
              f"P95: {inf_stats.get('p95', 0):.2f}s")
    
    if result.throughput_stats:
        tp_stats = result.throughput_stats
        print(f"Throughput: {tp_stats.get('inferences_per_sec', 0):.2f} inferences/sec")
    
    if result.memory_stats and "gpu_peak_gb" in result.memory_stats:
        mem_stats = result.memory_stats
        print(f"GPU Memory: {mem_stats['gpu_peak_gb']:.2f} GB peak")
    
    print(f"Overall Error Rate: {result.error_rate:.1%}")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
