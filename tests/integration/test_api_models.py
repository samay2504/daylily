"""
Integration tests for HF model API endpoints.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.app.server import app


class TestHFModelAPIEndpoints:
    """Test cases for HF model discovery API endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    @pytest.fixture
    def mock_hf_manager(self):
        """Mock HF manager for API tests."""
        with patch("src.app.server.hf_manager") as mock_manager:
            yield mock_manager

    @pytest.fixture
    def mock_model_loader(self):
        """Mock model loader for API tests."""
        with patch("src.app.server.model_loader") as mock_loader:
            mock_loader.load_model.return_value = Mock(
                model_id="test/model",
                local_path="/path/to/model",
                safetensors_used=True,
                load_time=10.5,
                memory_usage=4.2,
            )
            yield mock_loader

    def test_search_models_success(self, client, mock_hf_manager):
        """Test successful model search."""
        # Mock search results
        mock_models = [
            {
                "id": "runwayml/stable-diffusion-v1-5",
                "downloads": 50000,
                "likes": 1500,
                "tags": ["stable-diffusion", "text-to-image"],
                "pipeline_tag": "text-to-image",
                "library_name": "diffusers",
                "private": False,
                "gated": False,
                "created_at": "2023-01-01T00:00:00Z",
                "last_modified": "2023-01-02T00:00:00Z",
            },
            {
                "id": "stabilityai/stable-diffusion-2-1",
                "downloads": 30000,
                "likes": 800,
                "tags": ["stable-diffusion-2", "text-to-image"],
                "pipeline_tag": "text-to-image",
                "library_name": "diffusers",
                "private": False,
                "gated": False,
                "created_at": "2023-02-01T00:00:00Z",
                "last_modified": "2023-02-02T00:00:00Z",
            },
        ]

        mock_hf_manager.list_models.return_value = mock_models

        # Test
        response = client.get("/models/search?q=stable-diffusion&limit=10")

        # Assertions
        assert response.status_code == 200
        data = response.json()

        assert "models" in data
        assert "total_count" in data
        assert "page" in data
        assert "limit" in data

        assert len(data["models"]) == 2
        assert data["total_count"] == 2
        assert data["page"] == 1
        assert data["limit"] == 10

        # Check first model
        first_model = data["models"][0]
        assert first_model["id"] == "runwayml/stable-diffusion-v1-5"
        assert first_model["downloads"] == 50000
        assert first_model["pipeline_tag"] == "text-to-image"

    def test_search_models_pagination(self, client, mock_hf_manager):
        """Test model search with pagination."""
        # Create 15 mock models
        mock_models = []
        for i in range(15):
            mock_models.append(
                {
                    "id": f"test/model-{i}",
                    "downloads": 1000 - i,
                    "likes": 100 - i,
                    "tags": ["stable-diffusion"],
                    "pipeline_tag": "text-to-image",
                    "library_name": "diffusers",
                    "private": False,
                    "gated": False,
                    "created_at": "2023-01-01T00:00:00Z",
                    "last_modified": "2023-01-01T00:00:00Z",
                }
            )

        mock_hf_manager.list_models.return_value = mock_models

        # Test first page
        response = client.get("/models/search?limit=5&page=1")
        assert response.status_code == 200
        data = response.json()
        assert len(data["models"]) == 5
        assert data["page"] == 1
        assert data["models"][0]["id"] == "test/model-0"

        # Test second page
        response = client.get("/models/search?limit=5&page=2")
        assert response.status_code == 200
        data = response.json()
        assert len(data["models"]) == 5
        assert data["page"] == 2
        assert data["models"][0]["id"] == "test/model-5"

    def test_search_models_error(self, client, mock_hf_manager):
        """Test model search error handling."""
        mock_hf_manager.list_models.side_effect = Exception("API Error")

        response = client.get("/models/search")
        assert response.status_code == 500
        assert "Failed to search models" in response.json()["detail"]

    def test_get_model_metadata_success(self, client, mock_hf_manager):
        """Test successful model metadata retrieval."""
        from src.app.model.hf_manager import ModelMetadata

        # Mock metadata
        mock_metadata = ModelMetadata(
            model_id="runwayml/stable-diffusion-v1-5",
            tags=["stable-diffusion", "text-to-image"],
            downloads=50000,
            likes=1500,
            pipeline_tag="text-to-image",
            library_name="diffusers",
            has_safetensors=True,
            safetensors_files=["model.safetensors"],
            model_files=["model.safetensors", "model.bin"],
            lora_files=[],
            controlnet_files=[],
            private=False,
            gated=False,
            card_data={"test": "data"},
        )

        mock_compatibility = {
            "compatible": True,
            "is_diffusers": True,
            "is_text2img": True,
            "has_safetensors": True,
            "warnings": [],
        }

        mock_hf_manager.get_model_metadata.return_value = mock_metadata
        mock_hf_manager.validate_model_compatibility.return_value = mock_compatibility

        # Test
        response = client.get("/models/hf/runwayml/stable-diffusion-v1-5")

        # Assertions
        assert response.status_code == 200
        data = response.json()

        assert data["model_id"] == "runwayml/stable-diffusion-v1-5"
        assert data["has_safetensors"] == True
        assert data["library_name"] == "diffusers"
        assert data["pipeline_tag"] == "text-to-image"
        assert data["downloads"] == 50000
        assert data["private"] == False
        assert data["compatibility"]["compatible"] == True

    def test_get_model_metadata_not_found(self, client, mock_hf_manager):
        """Test model metadata for non-existent model."""
        mock_hf_manager.get_model_metadata.side_effect = ValueError("Model not found")

        response = client.get("/models/hf/nonexistent/model")
        assert response.status_code == 404
        assert "Model not found" in response.json()["detail"]

    def test_get_model_metadata_error(self, client, mock_hf_manager):
        """Test model metadata error handling."""
        mock_hf_manager.get_model_metadata.side_effect = Exception("API Error")

        response = client.get("/models/hf/test/model")
        assert response.status_code == 500
        assert "Failed to get model metadata" in response.json()["detail"]

    def test_select_model_success(self, client, mock_hf_manager, mock_model_loader):
        """Test successful model selection."""
        # Mock responses
        mock_compatibility = {"compatible": True, "warnings": []}
        mock_hf_manager.validate_model_compatibility.return_value = mock_compatibility
        mock_hf_manager.download_model.return_value = "/path/to/model"

        # Mock inference pipeline
        with patch("src.app.server.inference_pipeline") as mock_pipeline:
            mock_pipeline.__bool__.return_value = True  # Make it truthy

            # Test
            request_data = {
                "model_id": "runwayml/stable-diffusion-v1-5",
                "use_safetensors": True,
                "revision": None,
            }

            response = client.post("/models/select", json=request_data)

            # Assertions
            assert response.status_code == 200
            data = response.json()

            assert data["status"] == "success"
            assert data["model_id"] == "runwayml/stable-diffusion-v1-5"
            assert data["local_path"] == "/path/to/model"
            assert "safetensors_used" in data
            assert "load_time" in data
            assert "memory_usage" in data
            assert "compatibility" in data

    def test_select_model_incompatible(
        self, client, mock_hf_manager, mock_model_loader
    ):
        """Test selecting incompatible model (should proceed with warnings)."""
        # Mock incompatible model
        mock_compatibility = {
            "compatible": False,
            "warnings": ["Model may not be compatible", "Wrong pipeline type"],
        }
        mock_hf_manager.validate_model_compatibility.return_value = mock_compatibility
        mock_hf_manager.download_model.return_value = "/path/to/model"

        with patch("src.app.server.inference_pipeline") as mock_pipeline:
            mock_pipeline.__bool__.return_value = True

            # Test
            request_data = {"model_id": "test/incompatible", "use_safetensors": False}

            response = client.post("/models/select", json=request_data)

            # Should still succeed despite warnings
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
            assert len(data["compatibility"]["warnings"]) > 0

    def test_select_model_not_found(self, client, mock_hf_manager):
        """Test selecting non-existent model."""
        mock_hf_manager.validate_model_compatibility.side_effect = ValueError(
            "Model not found"
        )

        request_data = {"model_id": "nonexistent/model", "use_safetensors": True}

        response = client.post("/models/select", json=request_data)
        assert response.status_code == 404
        assert "Model not found" in response.json()["detail"]

    def test_select_model_download_error(self, client, mock_hf_manager):
        """Test model selection with download error."""
        mock_hf_manager.validate_model_compatibility.return_value = {
            "compatible": True,
            "warnings": [],
        }
        mock_hf_manager.download_model.side_effect = Exception("Download failed")

        request_data = {"model_id": "test/model", "use_safetensors": True}

        response = client.post("/models/select", json=request_data)
        assert response.status_code == 500
        assert "Failed to select model" in response.json()["detail"]

    def test_select_model_no_loader(self, client, mock_hf_manager):
        """Test model selection when loader not available."""
        mock_hf_manager.validate_model_compatibility.return_value = {
            "compatible": True,
            "warnings": [],
        }
        mock_hf_manager.download_model.return_value = "/path/to/model"

        # Mock no model loader or inference pipeline
        with (
            patch("src.app.server.model_loader", None),
            patch("src.app.server.inference_pipeline", None),
        ):

            request_data = {"model_id": "test/model", "use_safetensors": True}

            response = client.post("/models/select", json=request_data)

            # Should download but not load
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "downloaded"
            assert "not loaded" in data["message"]

    def test_list_models_legacy_endpoint(self, client):
        """Test legacy /models endpoint."""
        with patch("src.app.server.model_loader") as mock_loader:
            mock_loaded_models = {
                "model1": Mock(model_id="test/model1", device="cuda"),
                "model2": Mock(model_id="test/model2", device="cuda"),
            }
            mock_loader.list_loaded_models.return_value = mock_loaded_models

            response = client.get("/models")

            assert response.status_code == 200
            data = response.json()

            assert "loaded_models" in data
            assert "status" in data
            assert "total_loaded" in data
            assert data["status"] == "success"
            assert data["total_loaded"] == 0  # Hardcoded to 0 to avoid circular reference

    def test_generate_with_model_id(self, client):
        """Test generation endpoint with model_id parameter."""
        with patch("src.app.server.inference_pipeline") as mock_pipeline:
            # Create a simple object to avoid MagicMock issues
            class MockResult:
                def __init__(self):
                    self.images = ["base64_image_data"]
                    self.prompt = "test prompt"
                    self.seed = 12345
                    self.inference_time = 5.2
                    self.steps_completed = 20
                    self.metadata = {"model": "test/model"}

            mock_result = MockResult()
            # Mock the correct method - it's generate(), not generate_async()
            mock_pipeline.generate.return_value = mock_result
            mock_pipeline.current_pipeline = Mock()
            mock_pipeline.current_pipeline.model_id = "different/model"

            # Test generation with model_id
            request_data = {
                "prompt": "test prompt",
                "model_id": "runwayml/stable-diffusion-v1-5",
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
            }

            response = client.post("/generate", json=request_data)

            assert response.status_code == 200
            data = response.json()

            assert data["prompt"] == "test prompt"
            assert data["images"] == ["base64_image_data"]
            # The server calculates its own inference_time, so just check it's a reasonable value
            assert isinstance(data["inference_time"], float)
            assert data["inference_time"] >= 0
            assert "request_id" in data


@pytest.mark.integration
class TestHFModelIntegrationFlow:
    """End-to-end integration tests for HF model workflow."""

    @pytest.fixture
    def client(self):
        """Create test client with mocked heavy operations."""
        return TestClient(app)

    def test_complete_model_workflow(self, client):
        """Test complete workflow: search -> metadata -> select -> generate."""
        with (
            patch("src.app.server.hf_manager") as mock_hf_manager,
            patch("src.app.server.model_loader") as mock_loader,
            patch("src.app.server.inference_pipeline") as mock_pipeline,
        ):

            # Step 1: Search for models
            mock_hf_manager.list_models.return_value = [
                {
                    "id": "runwayml/stable-diffusion-v1-5",
                    "downloads": 50000,
                    "pipeline_tag": "text-to-image",
                }
            ]

            search_response = client.get("/models/search?q=stable-diffusion")
            assert search_response.status_code == 200
            models = search_response.json()["models"]
            assert len(models) > 0

            # Step 2: Get model metadata
            from src.app.model.hf_manager import ModelMetadata

            mock_metadata = ModelMetadata(
                model_id="runwayml/stable-diffusion-v1-5",
                tags=["stable-diffusion"],
                downloads=50000,
                likes=1500,
                pipeline_tag="text-to-image",
                library_name="diffusers",
                has_safetensors=True,
                safetensors_files=["model.safetensors"],
                model_files=["model.safetensors"],
                lora_files=[],
                controlnet_files=[],
                private=False,
                gated=False,
                card_data=None,
            )

            mock_hf_manager.get_model_metadata.return_value = mock_metadata
            mock_hf_manager.validate_model_compatibility.return_value = {
                "compatible": True,
                "warnings": [],
            }

            metadata_response = client.get("/models/hf/runwayml/stable-diffusion-v1-5")
            assert metadata_response.status_code == 200
            metadata = metadata_response.json()
            assert metadata["has_safetensors"] == True

            # Step 3: Select model
            mock_hf_manager.download_model.return_value = "/path/to/model"
            mock_loader.load_model.return_value = Mock(
                model_id="runwayml/stable-diffusion-v1-5",
                local_path="/path/to/model",
                safetensors_used=True,
                load_time=15.0,
                memory_usage=4.5,
            )

            select_request = {
                "model_id": "runwayml/stable-diffusion-v1-5",
                "use_safetensors": True,
            }

            select_response = client.post("/models/select", json=select_request)
            assert select_response.status_code == 200
            selection = select_response.json()
            assert selection["status"] == "success"

            # Step 4: Generate with selected model
            # Create a simple object to avoid MagicMock issues
            class MockResult:
                def __init__(self):
                    self.images = ["generated_image_base64"]
                    self.prompt = "test avatar"
                    self.seed = 42
                    self.inference_time = 8.5
                    self.steps_completed = 20
                    self.metadata = {"model": "runwayml/stable-diffusion-v1-5"}

            mock_result = MockResult()
            # Mock the correct method - it's generate(), not generate_async()
            mock_pipeline.generate.return_value = mock_result

            generate_request = {
                "prompt": "test avatar",
                "model_id": "runwayml/stable-diffusion-v1-5",
            }

            generate_response = client.post("/generate", json=generate_request)
            assert generate_response.status_code == 200
            result = generate_response.json()
            assert result["prompt"] == "test avatar"
            assert len(result["images"]) > 0
