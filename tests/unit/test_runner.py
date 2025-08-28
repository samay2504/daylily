"""
Unit tests for inference runner functionality.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np
from PIL import Image

# Skip if dependencies not available
pytest.importorskip("torch")


class TestInferencePipeline:
    """Test cases for InferencePipeline class."""
    
    def test_pipeline_initialization(self, mock_model_loader):
        """Test pipeline initialization."""
        from src.app.model.runner import InferencePipeline
        pipeline = InferencePipeline(mock_model_loader)
        assert pipeline.model_loader == mock_model_loader
        assert pipeline.device == mock_model_loader.device
        assert pipeline.current_pipeline is None
    
    def test_load_model(self, mock_model_loader, mock_pipeline):
        """Test model loading."""
        from src.app.model.runner import InferencePipeline
        from src.app.model.loader import ModelConfig
        
        mock_model_loader.load_diffusion_model.return_value = mock_pipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        config = ModelConfig(model_id="test/model")
        
        pipeline.load_model(config)
        assert pipeline.current_pipeline == mock_pipeline
        mock_model_loader.load_diffusion_model.assert_called_once_with(config)
    
    def test_inference_config_creation(self):
        """Test InferenceConfig creation."""
        from src.app.model.runner import InferenceConfig
        config = InferenceConfig(
            prompt="test prompt",
            width=512,
            height=512,
            num_inference_steps=20
        )
        assert config.prompt == "test prompt"
        assert config.width == 512
        assert config.height == 512
        assert config.num_inference_steps == 20
    
    def test_prepare_inputs(self, mock_model_loader):
        """Test input preparation for pipeline."""
        from src.app.model.runner import InferencePipeline, InferenceConfig
        
        pipeline = InferencePipeline(mock_model_loader)
        config = InferenceConfig(
            prompt="test prompt",
            negative_prompt="bad",
            width=512,
            height=512,
            num_inference_steps=20,
            guidance_scale=7.5,
            seed=42
        )
        
        inputs = pipeline._prepare_inputs(config)
        assert inputs["prompt"] == "test prompt"
        assert inputs["negative_prompt"] == "bad"
        assert inputs["width"] == 512
        assert inputs["height"] == 512
        assert inputs["num_inference_steps"] == 20
        assert inputs["guidance_scale"] == 7.5
        assert "generator" in inputs
    
    def test_format_output_pil(self, mock_model_loader):
        """Test output formatting to PIL."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        
        # Create mock PIL images
        mock_image = Mock(spec=Image.Image)
        images = [mock_image]
        
        result = pipeline._format_output(images, "PIL")
        assert result == images
        assert result[0] == mock_image
    
    @patch('src.app.model.runner.np.array')
    def test_format_output_numpy(self, mock_array, mock_model_loader):
        """Test output formatting to numpy."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        
        mock_image = Mock(spec=Image.Image)
        mock_array.return_value = np.zeros((512, 512, 3))
        images = [mock_image]
        
        result = pipeline._format_output(images, "numpy")
        assert len(result) == 1
        mock_array.assert_called_once_with(mock_image)
    
    @patch('src.app.model.runner.base64.b64encode')
    def test_format_output_base64(self, mock_b64encode, mock_model_loader):
        """Test output formatting to base64."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        
        mock_image = Mock(spec=Image.Image)
        mock_b64encode.return_value = b"encoded_image"
        images = [mock_image]
        
        result = pipeline._format_output(images, "base64")
        assert len(result) == 1
        assert result[0] == "encoded_image"
    
    def test_format_output_invalid(self, mock_model_loader):
        """Test output formatting with invalid format."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        images = [Mock()]
        
        with pytest.raises(ValueError, match="Unsupported output format"):
            pipeline._format_output(images, "invalid")
    
    def test_generate_without_model(self, mock_model_loader):
        """Test generation without loaded model raises error."""
        from src.app.model.runner import InferencePipeline, InferenceConfig
        
        pipeline = InferencePipeline(mock_model_loader)
        config = InferenceConfig(prompt="test")
        
        with pytest.raises(RuntimeError, match="No model loaded"):
            pipeline.generate(config)
    
    @patch('src.app.model.runner.torch.autocast')
    @patch('src.app.model.runner.torch.inference_mode')
    def test_generate_success(self, mock_inference_mode, mock_autocast, mock_model_loader, mock_pipeline, sample_config):
        """Test successful generation."""
        from src.app.model.runner import InferencePipeline
        
        # Setup mocks
        mock_result = Mock()
        mock_result.images = [Mock(spec=Image.Image)]
        mock_pipeline.return_value = mock_result
        
        pipeline = InferencePipeline(mock_model_loader)
        pipeline.current_pipeline = mock_pipeline
        
        # Mock context managers
        mock_autocast.return_value.__enter__ = Mock()
        mock_autocast.return_value.__exit__ = Mock()
        mock_inference_mode.return_value.__enter__ = Mock()
        mock_inference_mode.return_value.__exit__ = Mock()
        
        result = pipeline.generate(sample_config)
        
        assert result is not None
        assert result.prompt == sample_config.prompt
        assert result.seed == sample_config.seed
        assert isinstance(result.inference_time, float)
        assert result.steps_completed == sample_config.num_inference_steps
    
    def test_pipeline_info_no_model(self, mock_model_loader):
        """Test pipeline info when no model loaded."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        info = pipeline.get_pipeline_info()
        
        assert info["loaded"] is False
    
    def test_pipeline_info_with_model(self, mock_model_loader, mock_pipeline):
        """Test pipeline info with loaded model."""
        from src.app.model.runner import InferencePipeline
        
        pipeline = InferencePipeline(mock_model_loader)
        pipeline.current_pipeline = mock_pipeline
        
        info = pipeline.get_pipeline_info()
        
        assert info["loaded"] is True
        assert "device" in info
        assert "model_type" in info
    
    @patch('src.app.model.runner.torch.cuda.empty_cache')
    def test_clear_cache(self, mock_empty_cache, mock_model_loader):
        """Test cache clearing."""
        from src.app.model.runner import InferencePipeline
        
        with patch('src.app.model.runner.torch.cuda.is_available', return_value=True):
            pipeline = InferencePipeline(mock_model_loader)
            pipeline.clear_cache()
            mock_empty_cache.assert_called_once()
    
    def test_utility_functions(self):
        """Test utility functions."""
        from src.app.model.runner import create_inference_config, optimize_for_speed, optimize_for_quality
        
        # Test create_inference_config
        config = create_inference_config("test prompt", width=256, height=256)
        assert config.prompt == "test prompt"
        assert config.width == 256
        assert config.height == 256
        
        # Test optimize_for_speed
        speed_config = optimize_for_speed(config)
        assert speed_config.num_inference_steps <= 15
        assert speed_config.guidance_scale <= 5.0
        
        # Test optimize_for_quality
        quality_config = optimize_for_quality(config)
        assert quality_config.num_inference_steps >= 30
        assert quality_config.guidance_scale >= 8.0
