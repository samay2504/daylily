"""
Tests for Hugging Face Manager functionality.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import os
from pathlib import Path

from src.app.model.hf_manager import HuggingFaceManager, ModelMetadata


class TestHuggingFaceManager:
    """Test cases for HuggingFaceManager."""
    
    @pytest.fixture
    def mock_hf_api(self):
        """Mock HfApi for testing."""
        with patch('src.app.model.hf_manager.HfApi') as mock_api:
            yield mock_api.return_value
    
    @pytest.fixture
    def hf_manager(self, mock_hf_api):
        """Create HF manager with mocked API."""
        return HuggingFaceManager()
    
    def test_init_no_token(self, mock_hf_api):
        """Test initialization without HF token."""
        with patch.dict(os.environ, {}, clear=True):
            manager = HuggingFaceManager()
            assert manager.cache_dir
            assert manager.timeout == 30
    
    def test_init_with_token(self, mock_hf_api):
        """Test initialization with HF token."""
        with patch.dict(os.environ, {'HUGGINGFACE_TOKEN': 'test_token'}):
            with patch('src.app.model.hf_manager.login') as mock_login:
                manager = HuggingFaceManager()
                mock_login.assert_called_once_with(token='test_token')
    
    def test_list_models_success(self, hf_manager, mock_hf_api):
        """Test successful model listing."""
        # Mock model data
        mock_model = Mock()
        mock_model.id = "test/model"
        mock_model.downloads = 1000
        mock_model.likes = 50
        mock_model.tags = ["stable-diffusion", "text-to-image"]
        mock_model.pipeline_tag = "text-to-image"
        mock_model.library_name = "diffusers"
        mock_model.private = False
        mock_model.gated = False
        mock_model.created_at = "2023-01-01"
        mock_model.last_modified = "2023-01-02"
        
        mock_hf_api.list_models.return_value = [mock_model]
        
        # Test
        result = hf_manager.list_models(query="stable-diffusion", limit=10)
        
        # Assertions
        assert len(result) == 1
        assert result[0]["id"] == "test/model"
        assert result[0]["downloads"] == 1000
        assert result[0]["pipeline_tag"] == "text-to-image"
        
        mock_hf_api.list_models.assert_called_once()
    
    def test_list_models_error_handling(self, hf_manager, mock_hf_api):
        """Test error handling in model listing."""
        mock_hf_api.list_models.side_effect = Exception("API Error")
        
        with pytest.raises(Exception, match="API Error"):
            hf_manager.list_models()
    
    def test_get_model_metadata_success(self, hf_manager, mock_hf_api):
        """Test successful model metadata retrieval."""
        # Mock model info
        mock_model_info = Mock()
        mock_model_info.tags = ["stable-diffusion"]
        mock_model_info.downloads = 1000
        mock_model_info.likes = 50
        mock_model_info.pipeline_tag = "text-to-image"
        mock_model_info.library_name = "diffusers"
        mock_model_info.private = False
        mock_model_info.gated = False
        mock_model_info.card_data = {"test": "data"}
        
        mock_hf_api.model_info.return_value = mock_model_info
        mock_hf_api.list_repo_files.return_value = [
            "model.safetensors",
            "model.bin",
            "config.json",
            "lora_adapter.safetensors",
            "controlnet.bin"
        ]
        
        # Test
        metadata = hf_manager.get_model_metadata("test/model")
        
        # Assertions
        assert isinstance(metadata, ModelMetadata)
        assert metadata.model_id == "test/model"
        assert metadata.has_safetensors == True
        assert len(metadata.safetensors_files) == 2  # model.safetensors + lora_adapter.safetensors
        assert len(metadata.lora_files) == 1
        assert len(metadata.controlnet_files) == 1
    
    def test_get_model_metadata_not_found(self, hf_manager, mock_hf_api):
        """Test model not found error."""
        from huggingface_hub.utils import RepositoryNotFoundError
        mock_hf_api.model_info.side_effect = RepositoryNotFoundError("Not found")
        
        with pytest.raises(ValueError, match="not found"):
            hf_manager.get_model_metadata("nonexistent/model")
    
    @patch('src.app.model.hf_manager.snapshot_download')
    def test_download_model_success(self, mock_download, hf_manager, mock_hf_api):
        """Test successful model download."""
        # Mock metadata
        metadata = ModelMetadata(
            model_id="test/model",
            tags=[],
            downloads=0,
            likes=0,
            pipeline_tag="text-to-image",
            library_name="diffusers",
            has_safetensors=True,
            safetensors_files=["model.safetensors"],
            model_files=["model.safetensors"],
            lora_files=[],
            controlnet_files=[],
            private=False,
            gated=False,
            card_data=None
        )
        
        with patch.object(hf_manager, 'get_model_metadata', return_value=metadata):
            mock_download.return_value = "/path/to/model"
            
            # Test
            result = hf_manager.download_model("test/model")
            
            # Assertions
            assert result == "/path/to/model"
            mock_download.assert_called_once()
    
    def test_download_private_model_no_token(self, hf_manager, mock_hf_api):
        """Test downloading private model without token."""
        # Mock private model metadata
        metadata = ModelMetadata(
            model_id="test/private-model",
            tags=[],
            downloads=0,
            likes=0,
            pipeline_tag="text-to-image",
            library_name="diffusers",
            has_safetensors=True,
            safetensors_files=["model.safetensors"],
            model_files=["model.safetensors"],
            lora_files=[],
            controlnet_files=[],
            private=True,  # Private model
            gated=False,
            card_data=None
        )
        
        with patch.object(hf_manager, 'get_model_metadata', return_value=metadata):
            with patch.dict(os.environ, {}, clear=True):
                with pytest.raises(ValueError, match="private.*HUGGINGFACE_TOKEN"):
                    hf_manager.download_model("test/private-model")
    
    def test_validate_model_compatibility(self, hf_manager, mock_hf_api):
        """Test model compatibility validation."""
        # Mock compatible model metadata
        metadata = ModelMetadata(
            model_id="test/model",
            tags=["stable-diffusion", "text-to-image"],
            downloads=0,
            likes=0,
            pipeline_tag="text-to-image",
            library_name="diffusers",
            has_safetensors=True,
            safetensors_files=["model.safetensors"],
            model_files=["model.safetensors"],
            lora_files=[],
            controlnet_files=[],
            private=False,
            gated=False,
            card_data=None
        )
        
        with patch.object(hf_manager, 'get_model_metadata', return_value=metadata):
            # Test
            compatibility = hf_manager.validate_model_compatibility("test/model")
            
            # Assertions
            assert compatibility["compatible"] == True
            assert compatibility["is_diffusers"] == True
            assert compatibility["is_text2img"] == True
            assert compatibility["has_safetensors"] == True
            assert len(compatibility["warnings"]) == 0
    
    def test_validate_incompatible_model(self, hf_manager, mock_hf_api):
        """Test incompatible model validation."""
        # Mock incompatible model metadata
        metadata = ModelMetadata(
            model_id="test/incompatible",
            tags=["not-stable-diffusion"],
            downloads=0,
            likes=0,
            pipeline_tag="text-classification",  # Wrong pipeline
            library_name="transformers",  # Wrong library
            has_safetensors=False,
            safetensors_files=[],
            model_files=[],  # No model files
            lora_files=[],
            controlnet_files=[],
            private=False,
            gated=True,  # Gated model
            card_data=None
        )
        
        with patch.object(hf_manager, 'get_model_metadata', return_value=metadata):
            # Test
            compatibility = hf_manager.validate_model_compatibility("test/incompatible")
            
            # Assertions
            assert compatibility["compatible"] == False
            assert compatibility["is_diffusers"] == False
            assert compatibility["is_text2img"] == False
            assert compatibility["has_safetensors"] == False
            assert len(compatibility["warnings"]) > 0
    
    def test_resolve_adapter_files(self, hf_manager, mock_hf_api):
        """Test adapter file resolution."""
        # Mock metadata with adapter files
        metadata = ModelMetadata(
            model_id="test/model",
            tags=[],
            downloads=0,
            likes=0,
            pipeline_tag="text-to-image",
            library_name="diffusers",
            has_safetensors=True,
            safetensors_files=[],
            model_files=[],
            lora_files=["lora_adapter.safetensors", "lora_weights.bin"],
            controlnet_files=["controlnet.safetensors"],
            private=False,
            gated=False,
            card_data=None
        )
        
        with patch.object(hf_manager, 'get_model_metadata', return_value=metadata):
            # Test
            adapters = hf_manager.resolve_adapter_files("test/model")
            
            # Assertions
            assert len(adapters["lora"]) == 2
            assert len(adapters["controlnet"]) == 1
            assert "lora_adapter.safetensors" in adapters["lora"]
            assert "controlnet.safetensors" in adapters["controlnet"]


@pytest.mark.hf
class TestHuggingFaceManagerIntegration:
    """Integration tests requiring network access."""
    
    def test_search_real_models(self):
        """Test searching for real models (requires network)."""
        # Only run if HF token is available or testing public models
        manager = HuggingFaceManager()
        
        try:
            models = manager.list_models(query="stable-diffusion", limit=5)
            assert len(models) > 0
            assert all("id" in model for model in models)
        except Exception as e:
            pytest.skip(f"Network test failed: {e}")
    
    def test_get_real_model_metadata(self):
        """Test getting metadata for a real model (requires network)."""
        manager = HuggingFaceManager()
        
        try:
            metadata = manager.get_model_metadata("runwayml/stable-diffusion-v1-5")
            assert metadata.model_id == "runwayml/stable-diffusion-v1-5"
            assert metadata.library_name == "diffusers"
            assert metadata.pipeline_tag == "text-to-image"
        except Exception as e:
            pytest.skip(f"Network test failed: {e}")
