"""
Unit tests for model loader functionality.
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

# Skip if dependencies not available
pytest.importorskip("torch")


class TestModelLoader:
    """Test cases for ModelLoader class."""

    def test_device_detection_cpu(self, mock_cuda_available):
        """Test device detection defaults to CPU when CUDA unavailable."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=False):
            with patch(
                "src.app.model.loader.torch.backends.mps.is_available",
                return_value=False,
            ):
                from src.app.model.loader import ModelLoader

                loader = ModelLoader()
                assert loader.device.type == "cpu"

    def test_device_detection_cuda(self):
        """Test device detection with CUDA available."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=True):
            with patch(
                "src.app.model.loader.torch.cuda.get_device_name",
                return_value="RTX 3060",
            ):
                with patch(
                    "src.app.model.loader.torch.cuda.get_device_properties"
                ) as mock_props:
                    mock_props.return_value.total_memory = 12 * 1024**3  # 12GB
                    from src.app.model.loader import ModelLoader

                    loader = ModelLoader()
                    assert loader.device.type == "cuda"

    def test_model_config_creation(self):
        """Test ModelConfig creation with defaults."""
        from src.app.model.loader import ModelConfig

        config = ModelConfig(model_id="test/model")
        assert config.model_id == "test/model"
        assert config.torch_dtype == torch.float16
        assert config.enable_attention_slicing is True

    def test_default_config_retrieval(self):
        """Test retrieval of default configurations."""
        from src.app.model.loader import get_default_config

        config = get_default_config("stable-diffusion-xl-base-1.0")
        assert "stabilityai/stable-diffusion-xl-base-1.0" in config.model_id
        assert config.enable_xformers is True

    @patch("src.app.model.loader.torch.cuda.is_available", return_value=False)
    @patch("src.app.model.loader.torch.backends.mps.is_available", return_value=False)
    @patch("src.app.model.loader.hasattr", return_value=False)
    def test_loader_initialization(self, mock_hasattr, mock_mps, mock_cuda):
        """Test ModelLoader initialization."""
        with patch("src.app.model.loader.torch.backends"):
            from src.app.model.loader import ModelLoader

            loader = ModelLoader()
            assert loader.device.type == "cpu"
            assert isinstance(loader.loaded_models, dict)
            assert isinstance(loader.model_metadata, dict)

    def test_device_info_cpu(self, mock_cuda_available):
        """Test device info for CPU."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=False):
            with patch(
                "src.app.model.loader.torch.backends.mps.is_available",
                return_value=False,
            ):
                from src.app.model.loader import ModelLoader

                loader = ModelLoader()
                info = loader.get_device_info()
                assert info["device_type"] == "cpu"
                assert "cuda_version" not in info

    def test_checksum_computation(self, temp_dir):
        """Test model checksum computation."""
        from src.app.model.loader import ModelLoader

        loader = ModelLoader()

        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")

        checksum = loader._compute_model_checksum(test_file)
        assert isinstance(checksum, str)
        assert len(checksum) == 64  # Full SHA256

    def test_model_unloading(self, mock_cuda_available):
        """Test model unloading functionality."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=False):
            with patch(
                "src.app.model.loader.torch.backends.mps.is_available",
                return_value=False,
            ):
                from src.app.model.loader import ModelLoader

                loader = ModelLoader()

                # Add a mock model
                loader.loaded_models["test_model"] = Mock()
                loader.model_metadata["test_model"] = Mock()

                # Unload it
                result = loader.unload_model("test_model")
                assert result is True
                assert "test_model" not in loader.loaded_models
                assert "test_model" not in loader.model_metadata

    def test_list_loaded_models(self, mock_cuda_available):
        """Test listing loaded models."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=False):
            with patch(
                "src.app.model.loader.torch.backends.mps.is_available",
                return_value=False,
            ):
                from src.app.model.loader import ModelLoader

                loader = ModelLoader()

                # Initially empty
                models = loader.list_loaded_models()
                assert isinstance(models, dict)
                assert len(models) == 0

    @patch("src.app.model.loader.torch.manual_seed")
    @patch("src.app.model.loader.torch.use_deterministic_algorithms")
    def test_deterministic_setup(
        self, mock_deterministic, mock_seed, mock_cuda_available
    ):
        """Test deterministic execution setup."""
        with patch("src.app.model.loader.torch.cuda.is_available", return_value=False):
            with patch(
                "src.app.model.loader.torch.backends.mps.is_available",
                return_value=False,
            ):
                from src.app.model.loader import ModelLoader

                loader = ModelLoader()
                mock_seed.assert_called_with(42)
                mock_deterministic.assert_called_with(True, warn_only=True)
