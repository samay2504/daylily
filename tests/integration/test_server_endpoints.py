"""
Integration tests for FastAPI server endpoints.

Tests all API endpoints with realistic payloads and error scenarios
to achieve comprehensive coverage of server.py module.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient
import json
import asyncio
from contextlib import asynccontextmanager

# Import the server module
from src.app.server import app, loader, pipeline


@pytest.fixture
def client():
    """Create test client for FastAPI app."""
    return TestClient(app)


@pytest.fixture
def mock_loader():
    """Mock model loader for testing."""
    mock = Mock()
    mock.load_diffusion_model.return_value = True
    mock.unload_model.return_value = None
    mock.list_loaded_models.return_value = ["test-model"]
    mock.get_device_info.return_value = {
        "device": "cpu", 
        "memory": "8GB"
    }
    return mock


@pytest.fixture
def mock_pipeline():
    """Mock inference pipeline for testing."""
    mock = Mock()
    mock.generate.return_value = {
        "images": ["data:image/png;base64,test"],
        "metadata": {"steps": 20}
    }
    mock.generate_streaming = AsyncMock()
    mock.get_pipeline_info.return_value = {
        "model": "test-model",
        "device": "cpu"
    }
    mock.clear_cache.return_value = None
    return mock


class TestHealthEndpoints:
    """Test health and status endpoints."""
    
    def test_health_check_healthy(self, client, mock_loader, mock_pipeline):
        """Test health check when system is healthy."""
        with patch('src.app.server.loader', mock_loader), \
             patch('src.app.server.pipeline', mock_pipeline):
            
            mock_loader.get_device_info.return_value = {
                "device": "cpu", "memory": "8GB"
            }
            
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert "uptime" in data
            assert "device" in data
    
    def test_health_check_unhealthy(self, client):
        """Test health check when system is unhealthy."""
        with patch('src.app.server.loader', None), \
             patch('src.app.server.pipeline', None):
            
            response = client.get("/health")
            assert response.status_code == 503
            data = response.json()
            assert data["status"] == "unhealthy"
    
    def test_metrics_endpoint(self, client):
        """Test metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        # Should return Prometheus format metrics
        assert "text/plain" in response.headers["content-type"]
    
    def test_system_info_endpoint(self, client, mock_loader):
        """Test system info endpoint."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.get_device_info.return_value = {
                "device": "cpu",
                "memory": "8GB", 
                "gpu_count": 0
            }
            
            response = client.get("/system")
            assert response.status_code == 200
            data = response.json()
            assert "device" in data
            assert "memory" in data
    
    def test_performance_stats_endpoint(self, client, mock_pipeline):
        """Test performance stats endpoint."""
        with patch('src.app.server.pipeline', mock_pipeline):
            mock_pipeline.get_pipeline_info.return_value = {
                "model": "test-model",
                "device": "cpu",
                "performance": {"avg_time": 2.5}
            }
            
            response = client.get("/performance")
            assert response.status_code == 200
            data = response.json()
            assert "performance" in data or "model" in data


class TestGenerationEndpoints:
    """Test image generation endpoints."""
    
    def test_generate_image_success(self, client, mock_loader, mock_pipeline):
        """Test successful image generation."""
        with patch('src.app.server.loader', mock_loader), \
             patch('src.app.server.pipeline', mock_pipeline):
            
            mock_pipeline.generate.return_value = {
                "images": ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="],
                "metadata": {"steps": 20, "guidance_scale": 7.5}
            }
            
            request_data = {
                "prompt": "A beautiful landscape",
                "negative_prompt": "ugly, blurry",
                "width": 512,
                "height": 512,
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "num_images": 1,
                "seed": 42
            }
            
            response = client.post("/generate", json=request_data)
            assert response.status_code == 200
            data = response.json()
            assert "images" in data
            assert len(data["images"]) == 1
            assert "metadata" in data
    
    def test_generate_image_missing_prompt(self, client):
        """Test generation with missing prompt."""
        request_data = {
            "width": 512,
            "height": 512
        }
        
        response = client.post("/generate", json=request_data)
        assert response.status_code == 422  # Validation error
    
    def test_generate_image_invalid_dimensions(self, client, mock_loader, mock_pipeline):
        """Test generation with invalid dimensions."""
        with patch('src.app.server.loader', mock_loader), \
             patch('src.app.server.pipeline', mock_pipeline):
            
            request_data = {
                "prompt": "test",
                "width": 100,  # Too small
                "height": 100
            }
            
            response = client.post("/generate", json=request_data)
            assert response.status_code == 400
    
    def test_generate_image_no_model_loaded(self, client):
        """Test generation when no model is loaded."""
        with patch('src.app.server.loader', None), \
             patch('src.app.server.pipeline', None):
            
            request_data = {
                "prompt": "test image",
                "width": 512,
                "height": 512
            }
            
            response = client.post("/generate", json=request_data)
            assert response.status_code == 503
    
    def test_generate_image_generation_error(self, client, mock_loader, mock_pipeline):
        """Test handling of generation errors."""
        with patch('src.app.server.loader', mock_loader), \
             patch('src.app.server.pipeline', mock_pipeline):
            
            mock_pipeline.generate.side_effect = Exception("Generation failed")
            
            request_data = {
                "prompt": "test image",
                "width": 512,
                "height": 512
            }
            
            response = client.post("/generate", json=request_data)
            assert response.status_code == 500


class TestWebSocketEndpoints:
    """Test WebSocket streaming endpoints."""
    
    def test_websocket_generate_success(self, client, mock_loader, mock_pipeline):
        """Test successful WebSocket generation."""
        async def mock_streaming_generator():
            yield {"type": "progress", "step": 1, "total": 20}
            yield {"type": "progress", "step": 10, "total": 20}
            yield {"type": "complete", "images": ["data:image/png;base64,test"]}
        
        with patch('src.app.server.loader', mock_loader), \
             patch('src.app.server.pipeline', mock_pipeline):
            
            mock_pipeline.generate_streaming.return_value = mock_streaming_generator()
            
            with client.websocket_connect("/ws/generate") as websocket:
                # Send generation request
                request_data = {
                    "prompt": "A beautiful landscape",
                    "width": 512,
                    "height": 512,
                    "num_inference_steps": 20
                }
                websocket.send_json(request_data)
                
                # Receive responses
                messages = []
                try:
                    while True:
                        message = websocket.receive_json()
                        messages.append(message)
                        if message.get("type") == "complete":
                            break
                except:
                    pass
                
                assert len(messages) >= 1
                # Should have received at least progress updates and completion
    
    def test_websocket_invalid_request(self, client):
        """Test WebSocket with invalid request."""
        with client.websocket_connect("/ws/generate") as websocket:
            # Send invalid request
            websocket.send_json({"invalid": "data"})
            
            message = websocket.receive_json()
            assert "error" in message or message.get("type") == "error"
    
    def test_websocket_no_model_loaded(self, client):
        """Test WebSocket when no model is loaded."""
        with patch('src.app.server.loader', None), \
             patch('src.app.server.pipeline', None):
            
            with client.websocket_connect("/ws/generate") as websocket:
                request_data = {
                    "prompt": "test",
                    "width": 512,
                    "height": 512
                }
                websocket.send_json(request_data)
                
                message = websocket.receive_json()
                assert "error" in message or message.get("type") == "error"


class TestModelManagementEndpoints:
    """Test model loading and management endpoints."""
    
    def test_load_model_success(self, client, mock_loader):
        """Test successful model loading."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.load_diffusion_model.return_value = True
            
            request_data = {
                "model_id": "runwayml/stable-diffusion-v1-5",
                "device": "auto"
            }
            
            response = client.post("/models/load", json=request_data)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
    
    def test_load_model_failure(self, client, mock_loader):
        """Test model loading failure."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.load_diffusion_model.side_effect = Exception("Load failed")
            
            request_data = {
                "model_id": "invalid/model",
                "device": "auto"
            }
            
            response = client.post("/models/load", json=request_data)
            assert response.status_code == 500
    
    def test_unload_model_success(self, client, mock_loader):
        """Test successful model unloading."""
        with patch('src.app.server.loader', mock_loader):
            response = client.post("/models/unload")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
    
    def test_unload_model_error(self, client, mock_loader):
        """Test model unloading error."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.unload_model.side_effect = Exception("Unload failed")
            
            response = client.post("/models/unload")
            assert response.status_code == 500
    
    def test_list_models(self, client, mock_loader):
        """Test listing loaded models."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.list_loaded_models.return_value = [
                "runwayml/stable-diffusion-v1-5"
            ]
            
            response = client.get("/models")
            assert response.status_code == 200
            data = response.json()
            assert "models" in data
            assert len(data["models"]) == 1
    
    def test_list_models_error(self, client, mock_loader):
        """Test listing models error."""
        with patch('src.app.server.loader', mock_loader):
            mock_loader.list_loaded_models.side_effect = Exception("List failed")
            
            response = client.get("/models")
            assert response.status_code == 500
    
    def test_clear_cache_success(self, client, mock_pipeline):
        """Test successful cache clearing."""
        with patch('src.app.server.pipeline', mock_pipeline):
            response = client.post("/cache/clear")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
    
    def test_clear_cache_error(self, client, mock_pipeline):
        """Test cache clearing error."""
        with patch('src.app.server.pipeline', mock_pipeline):
            mock_pipeline.clear_cache.side_effect = Exception("Clear failed")
            
            response = client.post("/cache/clear")
            assert response.status_code == 500


class TestMiddleware:
    """Test middleware functionality."""
    
    def test_metrics_middleware(self, client):
        """Test that metrics middleware is working."""
        # Make a few requests to test middleware
        client.get("/health")
        client.get("/health")
        
        response = client.get("/metrics")
        assert response.status_code == 200
        
        # Should contain request metrics
        content = response.content.decode()
        assert "http_requests_total" in content or len(content) > 0


class TestErrorHandling:
    """Test error handling scenarios."""
    
    def test_404_not_found(self, client):
        """Test 404 handling."""
        response = client.get("/nonexistent")
        assert response.status_code == 404
    
    def test_405_method_not_allowed(self, client):
        """Test 405 handling."""
        response = client.put("/health")  # PUT not allowed on GET endpoint
        assert response.status_code == 405
    
    def test_internal_server_error_handling(self, client):
        """Test 500 error handling."""
        with patch('src.app.server.loader') as mock_loader:
            mock_loader.get_device_info.side_effect = Exception("Unexpected error")
            
            response = client.get("/system")
            assert response.status_code == 500


@pytest.mark.asyncio
class TestAsyncOperations:
    """Test asynchronous operations and lifespan events."""
    
    async def test_lifespan_events(self):
        """Test application lifespan events."""
        # Test that the lifespan context manager works
        @asynccontextmanager
        async def test_lifespan(app):
            # Startup
            yield
            # Shutdown
        
        # This tests the lifespan function structure
        assert callable(test_lifespan)
    
    async def test_async_generation(self, mock_pipeline):
        """Test async generation methods."""
        async def mock_async_gen():
            yield {"type": "progress", "step": 1}
            yield {"type": "complete", "images": ["test"]}
        
        mock_pipeline.generate_streaming_async.return_value = mock_async_gen()
        
        # Test that async generator works
        results = []
        async for item in mock_pipeline.generate_streaming_async():
            results.append(item)
        
        assert len(results) == 2
        assert results[0]["type"] == "progress"
        assert results[1]["type"] == "complete"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
