"""
FastAPI server for Daylily AI Avatar.

Provides REST API and WebSocket endpoints for real-time avatar generation.
"""

import asyncio
import json
import logging
import os
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
from typing import Any, Dict, List, Optional

load_dotenv()

import uvicorn
from fastapi import (
    BackgroundTasks,
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from .model.hf_manager import hf_manager
from .model.loader import ModelConfig, ModelLoader, get_default_config
from .model.runner import InferenceConfig, InferencePipeline, StreamingUpdate
from .utils import (
    PerformanceProfiler,
    get_system_info,
    monitor_gpu_memory,
    setup_logging,
)

# Configure logging
logger = setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))

# Disable Prometheus metrics for now to avoid conflicts
REQUEST_COUNT = None
REQUEST_DURATION = None
INFERENCE_DURATION = None
ACTIVE_CONNECTIONS = None
GPU_MEMORY_USAGE = None

# Global state
model_loader: Optional[ModelLoader] = None
inference_pipeline: Optional[InferencePipeline] = None
active_connections: Dict[str, WebSocket] = {}
performance_profiler = PerformanceProfiler()


# Pydantic models for API
class GenerateRequest(BaseModel):
    """Request model for image generation."""

    model_config = {"protected_namespaces": ()}  # Allow model_ fields

    prompt: str = Field(..., description="Text prompt for generation")
    negative_prompt: Optional[str] = Field(None, description="Negative prompt")
    width: int = Field(512, ge=64, le=2048, description="Image width")
    height: int = Field(512, ge=64, le=2048, description="Image height")
    num_inference_steps: int = Field(
        20, ge=1, le=100, description="Number of inference steps"
    )
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(None, description="Random seed")
    batch_size: int = Field(1, ge=1, le=4, description="Batch size")
    output_format: str = Field(
        "base64", pattern="^(PIL|numpy|base64)$", description="Output format"
    )
    enable_streaming: bool = Field(False, description="Enable streaming updates")
    model_id: Optional[str] = Field(None, description="Model ID to use")


class ModelSelectRequest(BaseModel):
    """Request model for model selection."""

    model_config = {"protected_namespaces": ()}

    model_id: str = Field(..., description="Hugging Face model ID")
    revision: Optional[str] = Field(None, description="Model revision/branch")
    use_safetensors: bool = Field(True, description="Prefer safetensors format")


class ModelMetadataResponse(BaseModel):
    """Response model for model metadata."""

    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    tags: List[str]
    downloads: int
    likes: int
    pipeline_tag: Optional[str]
    library_name: Optional[str]
    has_safetensors: bool
    safetensors_files: List[str]
    model_files: List[str]
    lora_files: List[str]
    controlnet_files: List[str]
    private: bool
    gated: bool
    compatibility: Dict[str, Any]


class ModelSearchResponse(BaseModel):
    """Response model for model search."""

    models: List[Dict[str, Any]]
    total_count: int
    page: int
    limit: int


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
        default_model = os.getenv(
            "DEFAULT_MODEL", "stabilityai/stable-diffusion-2-1-base"
        )
        if default_model:
            logger.info(f"Loading default model: {default_model}")
            config = get_default_config("stable-diffusion-2-1-base")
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
    lifespan=lifespan,
)

# Setup static files and templates
static_dir = Path(__file__).parent / "static"
templates_dir = Path(__file__).parent / "templates"

static_dir.mkdir(exist_ok=True)
templates_dir.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))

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
    if REQUEST_COUNT:
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code,
        ).inc()
    if REQUEST_DURATION:
        REQUEST_DURATION.observe(duration)

    return response


# Root endpoint - serve the web interface
@app.get("/", response_class=HTMLResponse)
async def read_root():
    try:
        with open(templates_dir / "index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="""
        <html>
        <head><title>🌸 Daylily AI Avatar</title></head>
        <body>
        <h1>🌸 Daylily AI Avatar Server</h1>
        <p>Server is running, but index.html template not found.</p>
        <p>Available endpoints:</p>
        <ul>
        <li><a href="/health">/health</a> - Health check</li>
        <li><a href="/system">/system</a> - System info</li>
        <li><a href="/models">/models</a> - Model status</li>
        <li><a href="/docs">/docs</a> - API documentation</li>
        </ul>
        </body>
        </html>
        """)
    except Exception as e:
        return HTMLResponse(content=f"""
        <html>
        <head><title>🌸 Daylily AI Avatar - Error</title></head>
        <body>
        <h1>🌸 Daylily AI Avatar Server</h1>
        <p>Error loading template: {str(e)}</p>
        <p>Available endpoints:</p>
        <ul>
        <li><a href="/health">/health</a> - Health check</li>
        <li><a href="/system">/system</a> - System info</li>
        <li><a href="/models">/models</a> - Model status</li>
        <li><a href="/docs">/docs</a> - API documentation</li>
        </ul>
        </body>
        </html>
        """)


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Get server health status."""
    try:
        # Check if core components are available
        if not model_loader or not inference_pipeline:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "unhealthy",
                    "message": "Core components not initialized",
                },
            )

        device_info = model_loader.get_device_info() if model_loader else {}
        gpu_memory = monitor_gpu_memory()
        loaded_models = model_loader.list_loaded_models() if model_loader else {}

        # Update GPU memory metric
        if gpu_memory.get("available") and GPU_MEMORY_USAGE:
            GPU_MEMORY_USAGE.set(gpu_memory["allocated"] * 1024**3)

        return HealthResponse(
            status="healthy",
            timestamp=time.time(),
            device_info=device_info,
            gpu_memory=gpu_memory,
            loaded_models={
                k: {"model_id": v.model_id, "device": v.device}
                for k, v in loaded_models.items()
            },
        )
    except HTTPException:
        raise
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
        raise HTTPException(
            status_code=503, detail="Inference pipeline not initialized"
        )

    request_id = f"req_{int(time.time())}_{hash(request.prompt) % 10000}"

    logger.info(
        f"Starting generation request {request_id}",
        prompt=request.prompt,
        dimensions=f"{request.width}x{request.height}",
    )

    try:
        with performance_profiler.profile("image_generation"):
            start_time = time.time()

            # Load different model if requested
            if request.model_id and request.model_id != getattr(
                inference_pipeline.current_pipeline, "model_id", None
            ):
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
                enable_streaming=False,  # Non-streaming for REST API
            )

            # Generate images
            result = inference_pipeline.generate(inference_config)
            inference_time = time.time() - start_time

            # Record metrics
            if INFERENCE_DURATION:
                INFERENCE_DURATION.observe(inference_time)

            logger.info(
                f"Completed generation request {request_id}",
                steps=result.steps_completed,
            )

            return GenerateResponse(
                images=result.images,
                prompt=result.prompt,
                seed=result.seed,
                inference_time=inference_time,
                steps_completed=result.steps_completed,
                metadata=result.metadata,
                request_id=request_id,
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
        await websocket.send_json(
            {
                "type": "error",
                "data": {"message": "Inference pipeline not initialized"},
                "request_id": "unknown",
            }
        )
        await websocket.close()
        return

    connection_id = f"conn_{int(time.time())}_{id(websocket)}"
    active_connections[connection_id] = websocket
    if ACTIVE_CONNECTIONS:
        ACTIVE_CONNECTIONS.inc()

    logger.info(f"WebSocket connection established: {connection_id}")

    try:
        while True:
            # Receive request
            data = await websocket.receive_json()
            request = GenerateRequest(**data)
            request_id = f"ws_{int(time.time())}_{hash(request.prompt) % 10000}"

            logger.info(
                f"Starting WebSocket generation {request_id}", prompt=request.prompt
            )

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
                    streaming_interval=5,
                )

                # Stream generation updates
                async for update in inference_pipeline.generate_streaming_async(
                    inference_config
                ):
                    message = StreamingMessage(
                        type="update",
                        data={
                            "step": update.step,
                            "total_steps": update.total_steps,
                            "progress": update.progress,
                            "elapsed_time": update.elapsed_time,
                            "estimated_remaining": update.estimated_remaining,
                            "intermediate_image": update.intermediate_image,
                        },
                        request_id=request_id,
                    )
                    await websocket.send_json(message.model_dump())

                # Send final result (this would need to be captured from the streaming generator)
                # For now, generate final result separately
                inference_config.enable_streaming = False
                result = inference_pipeline.generate(inference_config)

                final_message = StreamingMessage(
                    type="result",
                    data={
                        "images": result.images,
                        "prompt": result.prompt,
                        "seed": result.seed,
                        "inference_time": result.inference_time,
                        "steps_completed": result.steps_completed,
                        "metadata": result.metadata,
                    },
                    request_id=request_id,
                )
                await websocket.send_json(final_message.model_dump())

                logger.info(f"Completed WebSocket generation {request_id}")

            except Exception as e:
                logger.error(f"WebSocket generation failed {request_id}: {e}")
                error_message = StreamingMessage(
                    type="error", data={"message": str(e)}, request_id=request_id
                )
                await websocket.send_json(error_message.model_dump())

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {connection_id}")
    except Exception as e:
        logger.error(f"WebSocket error {connection_id}: {e}")
    finally:
        if connection_id in active_connections:
            del active_connections[connection_id]
        if ACTIVE_CONNECTIONS:
            ACTIVE_CONNECTIONS.dec()


# Hugging Face Model Discovery endpoints
@app.get("/models/search", response_model=ModelSearchResponse)
async def search_models(
    q: Optional[str] = Query(None, description="Search query for model names"),
    limit: int = Query(50, ge=1, le=100, description="Number of models to return"),
    page: int = Query(1, ge=1, description="Page number for pagination"),
):
    """Search for Hugging Face text-to-image models."""
    try:
        # Calculate offset for pagination
        offset = (page - 1) * limit

        # Get models from HF
        models = hf_manager.list_models(
            query=q, limit=limit + offset  # Get more to handle offset
        )

        # Apply pagination
        paginated_models = models[offset : offset + limit]

        return ModelSearchResponse(
            models=paginated_models, total_count=len(models), page=page, limit=limit
        )

    except Exception as e:
        logger.error(f"Failed to search models: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to search models: {str(e)}"
        )


@app.get("/models/hf/{model_id:path}", response_model=ModelMetadataResponse)
async def get_model_metadata(model_id: str):
    """Get detailed metadata for a specific Hugging Face model."""
    try:
        # Get model metadata
        metadata = hf_manager.get_model_metadata(model_id)

        # Get compatibility info
        compatibility = hf_manager.validate_model_compatibility(model_id)

        return ModelMetadataResponse(
            model_id=metadata.model_id,
            tags=metadata.tags,
            downloads=metadata.downloads,
            likes=metadata.likes,
            pipeline_tag=metadata.pipeline_tag,
            library_name=metadata.library_name,
            has_safetensors=metadata.has_safetensors,
            safetensors_files=metadata.safetensors_files,
            model_files=metadata.model_files,
            lora_files=metadata.lora_files,
            controlnet_files=metadata.controlnet_files,
            private=metadata.private,
            gated=metadata.gated,
            compatibility=compatibility,
        )

    except ValueError as e:
        # Model not found or access denied
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to get model metadata for {model_id}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get model metadata: {str(e)}"
        )


@app.post("/models/select")
async def select_model(request: ModelSelectRequest):
    """Download and select a Hugging Face model for use."""
    try:
        # Validate model compatibility first
        compatibility = hf_manager.validate_model_compatibility(request.model_id)
        if not compatibility["compatible"]:
            logger.warning(
                f"Model {request.model_id} may not be compatible: {compatibility['warnings']}"
            )

        # Download the model
        local_path = hf_manager.download_model(
            model_id=request.model_id,
            use_safetensors=request.use_safetensors,
            revision=request.revision,
        )

        # Create config and load model
        if model_loader and inference_pipeline:
            config = ModelConfig(
                model_id=request.model_id, use_safetensors=request.use_safetensors
            )

            # Load the model in the inference pipeline
            model_info = model_loader.load_model(
                model_id=request.model_id, config=config
            )

            return {
                "status": "success",
                "model_id": request.model_id,
                "local_path": local_path,
                "safetensors_used": model_info.safetensors_used,
                "load_time": model_info.load_time,
                "memory_usage": model_info.memory_usage,
                "compatibility": compatibility,
            }
        else:
            # Just download without loading if components not available
            return {
                "status": "downloaded",
                "model_id": request.model_id,
                "local_path": local_path,
                "message": "Model downloaded but not loaded (loader not initialized)",
            }

    except ValueError as e:
        # Model not found or access denied
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to select model {request.model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to select model: {str(e)}")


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
    """List currently loaded models."""
    if not model_loader:
        raise HTTPException(status_code=503, detail="Model loader not initialized")

    try:
        loaded_models = model_loader.list_loaded_models() if model_loader else {}
        gpu_memory = monitor_gpu_memory()
        
        return {
            "loaded_models": {
                k: {
                    "model_id": v.model_id,
                    "device": v.device,
                    "version": v.version,
                    "memory_usage": getattr(v, 'memory_usage', 0.0)
                }
                for k, v in loaded_models.items()
            },
            "status": "success", 
            "total_loaded": len(loaded_models),
            "gpu_memory": gpu_memory,
        }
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
        access_log=True,
    )
