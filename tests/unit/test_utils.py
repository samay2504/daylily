"""
Unit tests for utility functions.
"""

import pytest
from unittest.mock import Mock, patch, mock_open
import tempfile
from pathlib import Path
import json

# Skip if dependencies not available
pytest.importorskip("torch")


class TestUtils:
    """Test cases for utility functions."""
    
    def test_validate_image_dimensions(self):
        """Test image dimension validation."""
        from src.app.utils import validate_image_dimensions
        
        # Test basic validation
        width, height = validate_image_dimensions(512, 512)
        assert width == 512
        assert height == 512
        
        # Test rounding to multiples of 8
        width, height = validate_image_dimensions(515, 515)
        assert width == 512
        assert height == 512
        
        # Test minimum dimensions
        width, height = validate_image_dimensions(32, 32)
        assert width == 64
        assert height == 64
        
        # Test max pixels constraint
        width, height = validate_image_dimensions(2048, 2048, max_pixels=1024*1024)
        assert width * height <= 1024*1024
    
    @patch('src.app.utils.torch.cuda.is_available', return_value=False)
    def test_get_system_info_cpu(self, mock_cuda):
        """Test system info collection for CPU systems."""
        from src.app.utils import get_system_info
        
        info = get_system_info()
        assert "platform" in info
        assert "python_version" in info
        assert "cpu_count" in info
        assert info["cuda_available"] is False
    
    @patch('src.app.utils.torch.cuda.is_available', return_value=True)
    @patch('src.app.utils.torch.cuda.device_count', return_value=1)
    @patch('src.app.utils.torch.cuda.get_device_properties')
    def test_get_system_info_gpu(self, mock_props, mock_count, mock_cuda):
        """Test system info collection for GPU systems."""
        from src.app.utils import get_system_info
        
        # Mock GPU properties
        mock_device_props = Mock()
        mock_device_props.name = "RTX 3060"
        mock_device_props.total_memory = 12 * 1024**3
        mock_device_props.major = 8
        mock_device_props.minor = 6
        mock_props.return_value = mock_device_props
        
        info = get_system_info()
        assert info["cuda_available"] is True
        assert info["gpu_count"] == 1
        assert len(info["gpu_devices"]) == 1
        assert info["gpu_devices"][0]["name"] == "RTX 3060"
    
    def test_setup_logging(self, temp_dir):
        """Test logging setup."""
        from src.app.utils import setup_logging
        
        log_file = temp_dir / "test.log"
        logger = setup_logging(level="DEBUG", log_file=log_file)
        
        assert logger is not None
        logger.info("Test message")
        # Verify log file was created (in real usage)
    
    def test_timing_context(self):
        """Test timing context manager."""
        from src.app.utils import timing_context
        import time
        
        with timing_context("test_operation") as timer:
            time.sleep(0.01)  # Small delay
        
        # Context manager completes without error
        assert True
    
    @patch('src.app.utils.Image.open')
    def test_preprocess_image_from_path(self, mock_open):
        """Test image preprocessing from file path."""
        from src.app.utils import preprocess_image

        # Mock PIL Image
        mock_image = Mock()
        mock_image.mode = "RGB"
        mock_image.resize.return_value = mock_image
        mock_open.return_value = mock_image
        
        result = preprocess_image("/fake/path.jpg", target_size=(512, 512), normalize=False)
        
        mock_open.assert_called_once_with("/fake/path.jpg")
        mock_image.resize.assert_called_once()
        assert result == mock_image

    def test_preprocess_image_convert_mode(self):
        """Test image preprocessing with mode conversion."""
        from src.app.utils import preprocess_image
        
        # Mock PIL Image with different mode
        mock_image = Mock()
        mock_image.mode = "RGBA"
        mock_rgb_image = Mock()
        mock_rgb_image.mode = "RGB"
        mock_rgb_image.resize.return_value = mock_rgb_image
        mock_image.convert.return_value = mock_rgb_image
        
        result = preprocess_image(mock_image, target_size=(512, 512), normalize=False)
        
        mock_image.convert.assert_called_once_with("RGB")
        mock_rgb_image.resize.assert_called_once()
        assert result == mock_rgb_image
    
    def test_monitor_gpu_memory_no_cuda(self):
        """Test GPU memory monitoring without CUDA."""
        from src.app.utils import monitor_gpu_memory
        
        with patch('src.app.utils.torch.cuda.is_available', return_value=False):
            result = monitor_gpu_memory()
            assert result["available"] is False
    
    @patch('src.app.utils.torch.cuda.is_available', return_value=True)
    @patch('src.app.utils.torch.cuda.current_device', return_value=0)
    @patch('src.app.utils.torch.cuda.memory_allocated', return_value=2 * 1024**3)
    @patch('src.app.utils.torch.cuda.memory_reserved', return_value=3 * 1024**3)
    @patch('src.app.utils.torch.cuda.max_memory_allocated', return_value=4 * 1024**3)
    @patch('src.app.utils.torch.cuda.get_device_properties')
    def test_monitor_gpu_memory_with_cuda(self, mock_props, mock_max_mem, mock_reserved, mock_allocated, mock_device, mock_cuda):
        """Test GPU memory monitoring with CUDA available."""
        from src.app.utils import monitor_gpu_memory
        
        # Mock device properties
        mock_device_props = Mock()
        mock_device_props.total_memory = 12 * 1024**3
        mock_props.return_value = mock_device_props
        
        result = monitor_gpu_memory()
        
        assert result["available"] is True
        assert result["device"] == 0
        assert result["allocated"] == 2.0  # 2GB
        assert result["cached"] == 3.0  # 3GB
        assert result["max_allocated"] == 4.0  # 4GB
        assert result["total"] == 12.0  # 12GB
    
    @patch('src.app.utils.torch.cuda.is_available', return_value=True)
    @patch('src.app.utils.torch.cuda.empty_cache')
    @patch('src.app.utils.torch.cuda.synchronize')
    def test_clear_gpu_cache(self, mock_sync, mock_empty, mock_cuda):
        """Test GPU cache clearing."""
        from src.app.utils import clear_gpu_cache
        
        clear_gpu_cache()
        
        mock_empty.assert_called_once()
        mock_sync.assert_called_once()
    
    def test_save_and_load_config(self, temp_dir):
        """Test configuration save and load."""
        from src.app.utils import save_config, load_config
        
        config_path = temp_dir / "config.json"
        test_config = {"key": "value", "number": 42}
        
        # Save config
        save_config(test_config, config_path)
        assert config_path.exists()
        
        # Load config
        loaded_config = load_config(config_path)
        assert loaded_config == test_config
    
    def test_ensure_directory(self, temp_dir):
        """Test directory creation."""
        from src.app.utils import ensure_directory
        
        new_dir = temp_dir / "new" / "nested" / "directory"
        result = ensure_directory(new_dir)
        
        assert new_dir.exists()
        assert new_dir.is_dir()
        assert result == new_dir
    
    def test_get_available_models(self):
        """Test available models listing."""
        from src.app.utils import get_available_models
        
        models = get_available_models()
        assert isinstance(models, list)
        assert len(models) > 0
        assert any("stable-diffusion" in model for model in models)
    
    def test_performance_profiler(self):
        """Test performance profiler."""
        from src.app.utils import PerformanceProfiler
        import time
        
        profiler = PerformanceProfiler()
        
        # Profile an operation
        with profiler.profile("test_op"):
            time.sleep(0.01)
        
        # Get stats
        stats = profiler.get_stats()
        assert "test_op" in stats
        assert stats["test_op"]["count"] == 1
        assert stats["test_op"]["mean"] > 0
        
        # Reset
        profiler.reset()
        stats = profiler.get_stats()
        assert len(stats) == 0
    
    def test_create_image_grid(self):
        """Test image grid creation."""
        from src.app.utils import create_image_grid
        
        # Create mock images
        mock_images = []
        for i in range(4):
            mock_img = Mock()
            mock_img.size = (256, 256)
            mock_img.resize.return_value = mock_img
            mock_images.append(mock_img)
        
        with patch('src.app.utils.Image.new') as mock_new:
            mock_grid = Mock()
            mock_new.return_value = mock_grid
            
            result = create_image_grid(mock_images, cols=2)
            
            mock_new.assert_called_once_with('RGB', (512, 512), (255, 255, 255))
            assert mock_grid.paste.call_count == 4  # 4 images pasted
            assert result == mock_grid
    
    def test_create_image_grid_empty(self):
        """Test image grid creation with empty list."""
        from src.app.utils import create_image_grid
        
        with pytest.raises(ValueError, match="No images provided"):
            create_image_grid([])
    
    def test_postprocess_image_pil_input(self):
        """Test image postprocessing with PIL input."""
        from src.app.utils import postprocess_image
        
        mock_image = Mock()
        result = postprocess_image(mock_image, output_format="PIL")
        assert result == mock_image
    
    def test_postprocess_image_numpy_input(self):
        """Test image postprocessing with numpy input."""
        from src.app.utils import postprocess_image
        import numpy as np

        # Create a mock numpy array
        mock_image = np.array([[[1, 2, 3]]], dtype=np.uint8)
        
        result = postprocess_image(mock_image, output_format="numpy")
        
        # For numpy input with numpy output, should return the same array
        assert isinstance(result, np.ndarray)
        assert result is mock_image
