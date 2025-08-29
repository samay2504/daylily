"""
Test configuration for pytest.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import torch

# Configure test environment
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU for tests


@pytest.fixture
def temp_dir():
    """Provide a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_cuda_available():
    """Mock CUDA availability."""
    from unittest.mock import patch

    with patch("torch.cuda.is_available", return_value=False):
        yield


@pytest.fixture
def mock_model_loader():
    """Mock model loader for testing."""
    mock_loader = Mock()
    mock_loader.device = torch.device("cpu")
    mock_loader.load_diffusion_model = Mock()
    mock_loader.get_device_info = Mock(
        return_value={
            "device": "cpu",
            "device_type": "cpu",
        }
    )
    return mock_loader


@pytest.fixture
def mock_pipeline():
    """Mock diffusion pipeline for testing."""
    mock_pipe = Mock()
    mock_pipe.device = torch.device("cpu")
    mock_pipe.model_id = "test/model"

    # Mock inference result
    mock_result = Mock()
    mock_result.images = [Mock()]  # Mock PIL Image
    mock_pipe.return_value = mock_result

    return mock_pipe


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    from src.app.model.runner import InferenceConfig

    return InferenceConfig(
        prompt="test prompt",
        width=512,
        height=512,
        num_inference_steps=10,
        guidance_scale=7.5,
        seed=42,
    )
