"""
FastAPI server for Daylily AI Avatar.

Provides REST API and WebSocket endpoints for real-time avatar generation.
"""

import asyncio
import logging
import time
import traceback
from typing import Dict, Any, List, Optional, Union
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, Response
from pydantic import BaseModel, Field
import uvicorn
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

from .model.loader import ModelLoader, ModelConfig, get_default_config
from .model.runner import InferencePipeline, InferenceConfig, StreamingUpdate
from .utils import setup_logging, get_system_info, monitor_gpu_memory, PerformanceProfiler

# Configure logging
logger = setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))

# Prometheus metrics
REQUEST_COUNT = Counter("daylily_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_DURATION = Histogram("daylily_request_duration_seconds", "Request duration")
INFERENCE_DURATION = Histogram("daylily_inference_duration_seconds", "Inference duration")
ACTIVE_CONNECTIONS = Gauge("daylily_active_connections", "Active WebSocket connections")
GPU_MEMORY_USAGE = Gauge("daylily_gpu_memory_usage_bytes", "GPU memory usage")

# Global state
model_loader: Optional[ModelLoader] = None
inference_pipeline: Optional[InferencePipeline] = None
active_connections: Dict[str, WebSocket] = {}
performance_profiler = PerformanceProfiler()


# Pydantic models for API
class GenerateRequest(BaseModel):
    """Request model for image generation."""
    prompt: str = Field(..., description="Text prompt for generation")
    negative_prompt: Optional[str] = Field(None, description="Negative prompt")
    width: int = Field(512, ge=64, le=2048, description="Image width")
    height: int = Field(512, ge=64, le=2048, description="Image height")
    num_inference_steps: int = Field(20, ge=1, le=100, description="Number of inference steps")
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(None, description="Random seed")
    batch_size: int = Field(1, ge=1, le=4, description="Batch size")
    output_format: str = Field("base64", regex="^(PIL|numpy|base64)$", description="Output format")
    enable_streaming: bool = Field(False, description="Enable streaming updates")
    model_id: Optional[str] = Field(None, description="Model ID to use")


class GenerateResponse(BaseModel):
    """Response model for image generation."""
    images: List[str]
    prompt: str
    seed: int
    inference_time: float
    steps_completed: int
    metadata: Dict[str, Any]
    request_id: str


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: float
    version: str = "1.0.0"
    device_info: Dict[str, Any]
    gpu_memory: Dict[str, Any]
    loaded_models: Dict[str, Any]


class StreamingMessage(BaseModel):
    """WebSocket message model for streaming."""
    type: str  # "update", "result", "error"
    data: Dict[str, Any]
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management."""
    global model_loader, inference_pipeline
    
    logger.info("Starting Daylily AI Avatar server")
    
    # Initialize model loader and pipeline
    try:
        model_loader = ModelLoader()
        inference_pipeline = InferencePipeline(model_loader)
        
        # Load default model if specified
        default_model = os.getenv("DEFAULT_MODEL", "segmind/tiny-sd")
        if default_model:
            logger.info(f"Loading default model: {default_model}")
            config = get_default_config("tiny-stable-diffusion")
            config.model_id = default_model
            inference_pipeline.load_model(config)
        
        logger.info("Server initialization complete")
        
    except Exception as e:
        logger.error(f"Failed to initialize server: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down server")
    if model_loader:
        # Unload models to free memory
        for model_key in list(model_loader.loaded_models.keys()):
            model_loader.unload_model(model_key)


# Create FastAPI app
app = FastAPI(
    title="Daylily AI Avatar",
    description="Real-time AI avatar generation service",
    version="1.0.0",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


# Middleware for metrics
@app.middleware("http")
async def metrics_middleware(request, call_next):
    """Middleware to collect metrics."""
    start_time = time.time()
    
    response = await call_next(request)
    
    # Record metrics
    duration = time.time() - start_time
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    REQUEST_DURATION.observe(duration)
    
    return response


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Get server health status."""
    try:
        device_info = model_loader.get_device_info() if model_loader else {}
        gpu_memory = monitor_gpu_memory()
        loaded_models = model_loader.list_loaded_models() if model_loader else {}
        
        # Update GPU memory metric
        if gpu_memory.get("available"):
            GPU_MEMORY_USAGE.set(gpu_memory["allocated"] * 1024**3)
        
        return HealthResponse(
            status="healthy",
            timestamp=time.time(),
            device_info=device_info,
            gpu_memory=gpu_memory,
            loaded_models={k: {"model_id": v.model_id, "device": v.device} for k, v in loaded_models.items()}
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


# Metrics endpoint
@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# System info endpoint
@app.get("/system")
async def system_info():
    """Get system information."""
    try:
        return get_system_info()
    except Exception as e:
        logger.error(f"System info failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to get system info")


# Performance stats endpoint
@app.get("/performance")
async def performance_stats():
    """Get performance statistics."""
    try:
        return performance_profiler.get_stats()
    except Exception as e:
        logger.error(f"Performance stats failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to get performance stats")


# Main generation endpoint
@app.post("/generate", response_model=GenerateResponse)
async def generate_image(request: GenerateRequest, background_tasks: BackgroundTasks):
    """Generate images from text prompt."""
    if not inference_pipeline:
        raise HTTPException(status_code=503, detail="Inference pipeline not initialized")
    
    request_id = f"req_{int(time.time())}_{hash(request.prompt) % 10000}"
    
    logger.info(f"Starting generation request {request_id}", 
                prompt=request.prompt, 
                dimensions=f"{request.width}x{request.height}")
    
    try:
        with performance_profiler.profile("image_generation"):
            start_time = time.time()
            
            # Load different model if requested
            if request.model_id and request.model_id != getattr(inference_pipeline.current_pipeline, 'model_id', None):
                logger.info(f"Loading requested model: {request.model_id}")
                config = ModelConfig(model_id=request.model_id)
                inference_pipeline.load_model(config)
            
            # Create inference config
            inference_config = InferenceConfig(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                width=request.width,
                height=request.height,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
                batch_size=request.batch_size,
                output_format=request.output_format,
                enable_streaming=False  # Non-streaming for REST API
            )
            
            # Generate images
            result = await inference_pipeline.generate_async(inference_config)
            
            # Record metrics
            inference_time = time.time() - start_time
            INFERENCE_DURATION.observe(inference_time)
            
            logger.info(f"Completed generation request {request_id}",
                       inference_time=inference_time,
                       steps=result.steps_completed)
            
            return GenerateResponse(
                images=result.images,
                prompt=result.prompt,
                seed=result.seed,
                inference_time=result.inference_time,
                steps_completed=result.steps_completed,
                metadata=result.metadata,
                request_id=request_id
            )
            
    except Exception as e:
        logger.error(f"Generation failed for request {request_id}: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


# WebSocket endpoint for streaming
@app.websocket("/ws/generate")
async def websocket_generate(websocket: WebSocket):
    """WebSocket endpoint for streaming generation."""
    await websocket.accept()
    
    if not inference_pipeline:
        await websocket.send_json({
            "type": "error",
            "data": {"message": "Inference pipeline not initialized"},
            "request_id": "unknown"
        })
        await websocket.close()
        return
    
    connection_id = f"conn_{int(time.time())}_{id(websocket)}"
    active_connections[connection_id] = websocket
    ACTIVE_CONNECTIONS.inc()
    
    logger.info(f"WebSocket connection established: {connection_id}")
    
    try:
        while True:
            # Receive request
            data = await websocket.receive_json()
            request = GenerateRequest(**data)
            request_id = f"ws_{int(time.time())}_{hash(request.prompt) % 10000}"
            
            logger.info(f"Starting WebSocket generation {request_id}",
                       prompt=request.prompt)
            
            try:
                # Create streaming inference config
                inference_config = InferenceConfig(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt,
                    width=request.width,
                    height=request.height,
                    num_inference_steps=request.num_inference_steps,
                    guidance_scale=request.guidance_scale,
                    seed=request.seed,
                    output_format=request.output_format,
                    enable_streaming=True,
                    streaming_interval=5
                )
                
                # Stream generation updates
                async for update in inference_pipeline.generate_streaming_async(inference_config):
                    message = StreamingMessage(
                        type="update",
                        data={
                            "step": update.step,
                            "total_steps": update.total_steps,
                            "progress": update.progress,
                            "elapsed_time": update.elapsed_time,
                            "estimated_remaining": update.estimated_remaining,
                            "intermediate_image": update.intermediate_image
                        },
                        request_id=request_id
                    )
                    await websocket.send_json(message.dict())
                
                # Send final result (this would need to be captured from the streaming generator)
                # For now, generate final result separately
                inference_config.enable_streaming = False
                result = await inference_pipeline.generate_async(inference_config)
                
                final_message = StreamingMessage(
                    type="result",
                    data={
                        "images": result.images,
                        "prompt": result.prompt,
                        "seed": result.seed,
                        "inference_time": result.inference_time,
                        "steps_completed": result.steps_completed,
                        "metadata": result.metadata
                    },
                    request_id=request_id
                )
                await websocket.send_json(final_message.dict())
                
                logger.info(f"Completed WebSocket generation {request_id}")
                
            except Exception as e:
                logger.error(f"WebSocket generation failed {request_id}: {e}")
                error_message = StreamingMessage(
                    type="error",
                    data={"message": str(e)},
                    request_id=request_id
                )
                await websocket.send_json(error_message.dict())
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {connection_id}")
    except Exception as e:
        logger.error(f"WebSocket error {connection_id}: {e}")
    finally:
        if connection_id in active_connections:
            del active_connections[connection_id]
        ACTIVE_CONNECTIONS.dec()


# Model management endpoints
@app.post("/models/load")
async def load_model(model_id: str, variant: Optional[str] = None):
    """Load a specific model."""
    if not model_loader:
        raise HTTPException(status_code=503, detail="Model loader not initialized")
    
    try:
        config = ModelConfig(model_id=model_id, variant=variant)
        inference_pipeline.load_model(config)
        
        return {"status": "success", "model_id": model_id, "variant": variant}
    except Exception as e:
        logger.error(f"Failed to load model {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


@app.post("/models/unload")
async def unload_model(model_key: str):
    """Unload a specific model."""
    if not model_loader:
        raise HTTPException(status_code=503, detail="Model loader not initialized")
    
    try:
        success = model_loader.unload_model(model_key)
        if success:
            return {"status": "success", "model_key": model_key}
        else:
            raise HTTPException(status_code=404, detail="Model not found")
    except Exception as e:
        logger.error(f"Failed to unload model {model_key}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to unload model: {str(e)}")


@app.get("/models")
async def list_models():
    """List loaded models."""
    if not model_loader:
        raise HTTPException(status_code=503, detail="Model loader not initialized")
    
    try:
        return model_loader.list_loaded_models()
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")


# Cache management
@app.post("/cache/clear")
async def clear_cache():
    """Clear GPU memory cache."""
    try:
        if inference_pipeline:
            inference_pipeline.clear_cache()
        return {"status": "success", "message": "Cache cleared"}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")


if __name__ == "__main__":
    # Configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    workers = int(os.getenv("WORKERS", "1"))
    
    # Run server
    uvicorn.run(
        "src.app.server:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
        access_log=True
    )
