"""
Tests for enhanced ModelLoader with HF integration.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import torch
from pathlib import Path

from src.app.model.loader import ModelLoader, ModelConfig, ModelInfo


class TestModelLoaderHF:
    """Test cases for ModelLoader HF integration."""
    
    @pytest.fixture
    def mock_hf_manager(self):
        """Mock HF manager for testing."""
        with patch('src.app.model.loader.hf_manager') as mock_manager:
            yield mock_manager
    
    @pytest.fixture
    def mock_diffusers(self):
        """Mock diffusers for testing."""
        with patch('src.app.model.loader.StableDiffusionPipeline') as mock_sd, \
             patch('src.app.model.loader.DiffusionPipeline') as mock_dp:
            yield mock_sd, mock_dp
    
    @pytest.fixture
    def model_loader(self, mock_hf_manager):
        """Create model loader with mocked dependencies."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.get_device_name', return_value="Mock GPU"), \
             patch('torch.cuda.get_device_properties') as mock_props:
            
            mock_props.return_value.total_memory = 8 * 1024**3  # 8GB
            return ModelLoader()
    
    def test_load_model_with_hf_id(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test loading model via HF model ID."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock HF manager responses
        mock_compatibility = {
            "compatible": True,
            "warnings": []
        }
        mock_hf_manager.validate_model_compatibility.return_value = mock_compatibility
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline creation
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # Test
        config = ModelConfig(
            model_id="runwayml/stable-diffusion-v1-5",
            use_safetensors=True
        )
        
        model_info = model_loader.load_model(
            model_id="runwayml/stable-diffusion-v1-5",
            config=config
        )
        
        # Assertions
        assert isinstance(model_info, ModelInfo)
        assert model_info.model_id == "runwayml/stable-diffusion-v1-5"
        assert model_info.local_path == "/path/to/model"
        assert model_info.is_hf_model == True
        
        # Verify HF manager was called
        mock_hf_manager.validate_model_compatibility.assert_called_once()
        mock_hf_manager.download_model.assert_called_once()
    
    def test_load_model_safetensors_fallback(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test safetensors fallback logic."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock HF manager
        mock_hf_manager.validate_model_compatibility.return_value = {"compatible": True, "warnings": []}
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline creation - first call fails, second succeeds
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        
        mock_sd.from_pretrained.side_effect = [
            Exception("Safetensors loading failed"),  # First call fails
            mock_pipeline  # Second call succeeds
        ]
        
        # Test
        config = ModelConfig(
            model_id="test/model",
            use_safetensors=True
        )
        
        model_info = model_loader.load_model(model_id="test/model", config=config)
        
        # Assertions
        assert model_info.safetensors_used == False  # Should be False after fallback
        assert mock_sd.from_pretrained.call_count == 2  # Called twice (fallback)
        
        # First call should have use_safetensors=True
        first_call_kwargs = mock_sd.from_pretrained.call_args_list[0][1]
        assert first_call_kwargs["use_safetensors"] == True
        
        # Second call should have use_safetensors=False
        second_call_kwargs = mock_sd.from_pretrained.call_args_list[1][1]
        assert second_call_kwargs["use_safetensors"] == False
    
    def test_load_model_incompatible_warning(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test loading model with compatibility warnings."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock incompatible model
        mock_compatibility = {
            "compatible": False,
            "warnings": ["Model may not be compatible", "Wrong pipeline type"]
        }
        mock_hf_manager.validate_model_compatibility.return_value = mock_compatibility
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline creation
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # Test (should proceed despite warnings)
        config = ModelConfig(model_id="test/incompatible")
        model_info = model_loader.load_model(model_id="test/incompatible", config=config)
        
        # Should still load despite warnings
        assert model_info.model_id == "test/incompatible"
    
    def test_load_model_download_failure(self, model_loader, mock_hf_manager):
        """Test handling of download failures."""
        # Mock download failure
        mock_hf_manager.validate_model_compatibility.return_value = {"compatible": True, "warnings": []}
        mock_hf_manager.download_model.side_effect = Exception("Download failed")
        
        # Test
        config = ModelConfig(model_id="test/model")
        
        with pytest.raises(Exception, match="Download failed"):
            model_loader.load_model(model_id="test/model", config=config)
    
    def test_load_model_caching(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test model caching functionality."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock HF manager
        mock_hf_manager.validate_model_compatibility.return_value = {"compatible": True, "warnings": []}
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # First load
        config = ModelConfig(model_id="test/model")
        model_info1 = model_loader.load_model(model_id="test/model", config=config)
        
        # Second load (should use cache)
        model_info2 = model_loader.load_model(model_id="test/model", config=config)
        
        # Should return cached result
        assert model_info1 is model_info2
        # HF manager should only be called once
        assert mock_hf_manager.download_model.call_count == 1
    
    def test_load_model_local_path(self, model_loader, mock_diffusers):
        """Test loading model from local path (bypassing HF)."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # Test with local path
        config = ModelConfig(model_id="test/model")
        model_info = model_loader.load_model(
            model_path="/local/path/to/model",
            config=config
        )
        
        # Should not use HF manager when local path is provided
        assert model_info.local_path == "/local/path/to/model"
        assert model_info.is_hf_model == False
    
    def test_load_model_device_override(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test device override functionality."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock HF manager
        mock_hf_manager.validate_model_compatibility.return_value = {"compatible": True, "warnings": []}
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cpu")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # Test with device override
        config = ModelConfig(
            model_id="test/model",
            torch_dtype=torch.float32  # Should use float32 for CPU
        )
        
        model_info = model_loader.load_model(
            model_id="test/model",
            device="cpu",
            config=config
        )
        
        # Should respect device override
        assert model_info.device == "cpu"
    
    def test_legacy_load_diffusion_model(self, model_loader, mock_hf_manager, mock_diffusers):
        """Test legacy load_diffusion_model method."""
        mock_sd, mock_dp = mock_diffusers
        
        # Mock HF manager
        mock_hf_manager.validate_model_compatibility.return_value = {"compatible": True, "warnings": []}
        mock_hf_manager.download_model.return_value = "/path/to/model"
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.device = torch.device("cuda")
        mock_sd.from_pretrained.return_value = mock_pipeline
        
        # Test legacy method
        config = ModelConfig(model_id="test/model")
        
        with patch.object(model_loader, '_get_pipeline_from_model_info', return_value=mock_pipeline):
            result = model_loader.load_diffusion_model(config)
            assert result == mock_pipeline


class TestModelInfo:
    """Test cases for ModelInfo dataclass."""
    
    def test_model_info_creation(self):
        """Test ModelInfo creation and attributes."""
        config = ModelConfig(model_id="test/model")
        
        model_info = ModelInfo(
            model_id="test/model",
            local_path="/path/to/model",
            safetensors_used=True,
            variant="fp16",
            config=config,
            device="cuda",
            memory_usage=4.5,
            load_time=15.2,
            checksum="abc123",
            is_hf_model=True
        )
        
        assert model_info.model_id == "test/model"
        assert model_info.safetensors_used == True
        assert model_info.is_hf_model == True
        assert model_info.memory_usage == 4.5
    
    def test_model_info_defaults(self):
        """Test ModelInfo default values."""
        config = ModelConfig(model_id="test/model")
        
        model_info = ModelInfo(
            model_id="test/model",
            local_path="/path",
            safetensors_used=False,
            variant=None,
            config=config,
            device="cuda",
            memory_usage=0.0,
            load_time=0.0,
            checksum=""
            # is_hf_model should default to True
        )
        
        assert model_info.is_hf_model == True  # Default value


class TestModelConfig:
    """Test cases for ModelConfig enhancements."""
    
    def test_model_config_defaults(self):
        """Test ModelConfig default values."""
        config = ModelConfig(model_id="test/model")
        
        assert config.model_id == "test/model"
        assert config.use_safetensors == True
        assert config.enable_attention_slicing == True
        assert config.enable_xformers == True
        assert config.enable_cpu_offload == False
    
    def test_model_config_custom_values(self):
        """Test ModelConfig with custom values."""
        config = ModelConfig(
            model_id="test/model",
            variant="fp16",
            torch_dtype=torch.float32,
            use_safetensors=False,
            enable_cpu_offload=True
        )
        
        assert config.variant == "fp16"
        assert config.torch_dtype == torch.float32
        assert config.use_safetensors == False
        assert config.enable_cpu_offload == True
