"""
Hugging Face Model Discovery and Management

This module provides functionality for:
- Discovering and searching Hugging Face text-to-image models
- Downloading models with safetensors preference
- Managing model metadata and adapter files
- Supporting private models via HUGGINGFACE_TOKEN
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
from huggingface_hub import HfApi, hf_hub_download, login, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Configure structured logging
logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a Hugging Face model"""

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
    card_data: Optional[Dict[str, Any]]


class HuggingFaceManager:
    """Manager for Hugging Face model operations"""

    def __init__(self, cache_dir: Optional[str] = None, timeout: int = 30):
        """
        Initialize HF Manager

        Args:
            cache_dir: Optional cache directory for downloaded models
            timeout: Request timeout in seconds
        """
        self.api = HfApi()
        self.cache_dir = cache_dir or os.getenv(
            "HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface")
        )
        self.timeout = timeout

        # Setup HTTP session with retries
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        # Handle authentication
        self._setup_auth()

        logger.info(
            "HuggingFaceManager initialized",
            extra={
                "cache_dir": self.cache_dir,
                "timeout": self.timeout,
                "has_token": bool(os.getenv("HUGGINGFACE_TOKEN")),
            },
        )

    def _setup_auth(self):
        """Setup Hugging Face authentication if token is available"""
        token = os.getenv("HUGGINGFACE_TOKEN")
        if token and token != "__REPLACE__":
            try:
                login(token=token)
                logger.info("Authenticated with Hugging Face Hub")
            except Exception as e:
                logger.warning(f"Failed to authenticate with Hugging Face: {e}")
        else:
            logger.debug(
                "No HUGGINGFACE_TOKEN found, proceeding without authentication"
            )

    def list_models(
        self,
        query: Optional[str] = None,
        limit: int = 50,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        List Hugging Face text-to-image models

        Args:
            query: Search query string
            limit: Maximum number of models to return
            filters: Additional filters to apply

        Returns:
            List of model information dictionaries
        """
        try:
            # Build filter parameters
            filter_params = {"pipeline_tag": "text-to-image", "library": "diffusers"}

            if filters:
                filter_params.update(filters)

            logger.info(
                "Searching for models",
                extra={"query": query, "limit": limit, "filters": filter_params},
            )

            # Search models
            models = self.api.list_models(
                search=query,
                filter=filter_params,
                limit=limit,
                sort="downloads",
                direction=-1,  # Descending by downloads
            )

            results = []
            for model in models:
                try:
                    model_info = {
                        "id": model.id,
                        "downloads": getattr(model, "downloads", 0),
                        "likes": getattr(model, "likes", 0),
                        "tags": getattr(model, "tags", []),
                        "pipeline_tag": getattr(model, "pipeline_tag", None),
                        "library_name": getattr(model, "library_name", None),
                        "private": getattr(model, "private", False),
                        "gated": getattr(model, "gated", False),
                        "created_at": str(getattr(model, "created_at", "")),
                        "last_modified": str(getattr(model, "last_modified", "")),
                    }
                    results.append(model_info)
                except Exception as e:
                    logger.warning(
                        f"Error processing model {getattr(model, 'id', 'unknown')}: {e}"
                    )
                    continue

            logger.info(f"Found {len(results)} models")
            return results

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            raise

    def get_model_metadata(self, model_id: str) -> ModelMetadata:
        """
        Get detailed metadata for a specific model

        Args:
            model_id: Hugging Face model identifier

        Returns:
            ModelMetadata object with complete model information
        """
        try:
            logger.info(f"Getting metadata for model: {model_id}")

            # Get model info
            model_info = self.api.model_info(model_id)

            # Get repository files
            try:
                repo_files = self.api.list_repo_files(model_id)
            except Exception as e:
                logger.warning(f"Could not list files for {model_id}: {e}")
                repo_files = []

            # Categorize files
            safetensors_files = [f for f in repo_files if f.endswith(".safetensors")]
            model_files = [
                f
                for f in repo_files
                if f.endswith((".bin", ".pth", ".ckpt", ".safetensors"))
            ]
            lora_files = [
                f for f in repo_files if "lora" in f.lower() or "adapter" in f.lower()
            ]
            controlnet_files = [f for f in repo_files if "controlnet" in f.lower()]

            has_safetensors = len(safetensors_files) > 0

            # Get card data
            card_data = None
            try:
                if hasattr(model_info, "card_data") and model_info.card_data:
                    card_data = model_info.card_data
            except Exception as e:
                logger.debug(f"Could not get card data for {model_id}: {e}")

            metadata = ModelMetadata(
                model_id=model_id,
                tags=getattr(model_info, "tags", []),
                downloads=getattr(model_info, "downloads", 0),
                likes=getattr(model_info, "likes", 0),
                pipeline_tag=getattr(model_info, "pipeline_tag", None),
                library_name=getattr(model_info, "library_name", None),
                has_safetensors=has_safetensors,
                safetensors_files=safetensors_files,
                model_files=model_files,
                lora_files=lora_files,
                controlnet_files=controlnet_files,
                private=getattr(model_info, "private", False),
                gated=getattr(model_info, "gated", False),
                card_data=card_data,
            )

            logger.info(
                "Retrieved model metadata",
                extra={
                    "model_id": model_id,
                    "has_safetensors": has_safetensors,
                    "num_safetensors": len(safetensors_files),
                    "num_model_files": len(model_files),
                    "private": metadata.private,
                    "gated": metadata.gated,
                },
            )

            return metadata

        except RepositoryNotFoundError:
            logger.error(f"Model not found: {model_id}")
            raise ValueError(f"Model '{model_id}' not found on Hugging Face Hub")
        except Exception as e:
            logger.error(f"Error getting metadata for {model_id}: {e}")
            raise

    def download_model(
        self,
        model_id: str,
        cache_dir: Optional[str] = None,
        use_safetensors: bool = True,
        revision: Optional[str] = None,
        force_download: bool = False,
    ) -> str:
        """
        Download a model from Hugging Face Hub

        Args:
            model_id: Hugging Face model identifier
            cache_dir: Optional override for cache directory
            use_safetensors: Prefer safetensors format if available
            revision: Specific model revision/branch to download
            force_download: Force re-download even if cached

        Returns:
            Path to downloaded model directory
        """
        try:
            # Check for private model without token
            metadata = self.get_model_metadata(model_id)
            if metadata.private and not os.getenv("HUGGINGFACE_TOKEN"):
                raise ValueError(
                    f"Model '{model_id}' is private. Please set HUGGINGFACE_TOKEN environment variable."
                )

            download_cache_dir = cache_dir or self.cache_dir

            logger.info(
                "Starting model download",
                extra={
                    "model_id": model_id,
                    "cache_dir": download_cache_dir,
                    "use_safetensors": use_safetensors,
                    "revision": revision,
                    "force_download": force_download,
                    "has_safetensors": metadata.has_safetensors,
                },
            )

            # Download model repository
            local_path = snapshot_download(
                repo_id=model_id,
                cache_dir=download_cache_dir,
                revision=revision,
                force_download=force_download,
                local_files_only=False,
            )

            logger.info(
                "Model download completed",
                extra={
                    "model_id": model_id,
                    "local_path": local_path,
                    "size_mb": self._get_directory_size_mb(local_path),
                },
            )

            return local_path

        except Exception as e:
            logger.error(f"Error downloading model {model_id}: {e}")
            raise

    def resolve_adapter_files(self, model_id: str) -> Dict[str, List[str]]:
        """
        Resolve LoRA and ControlNet adapter files for a model

        Args:
            model_id: Hugging Face model identifier

        Returns:
            Dictionary with 'lora' and 'controlnet' file lists
        """
        try:
            metadata = self.get_model_metadata(model_id)

            result = {
                "lora": metadata.lora_files,
                "controlnet": metadata.controlnet_files,
            }

            logger.info(
                "Resolved adapter files",
                extra={
                    "model_id": model_id,
                    "lora_files": len(result["lora"]),
                    "controlnet_files": len(result["controlnet"]),
                },
            )

            return result

        except Exception as e:
            logger.error(f"Error resolving adapter files for {model_id}: {e}")
            raise

    def _get_directory_size_mb(self, path: str) -> float:
        """Get directory size in MB"""
        try:
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        total_size += os.path.getsize(filepath)
            return total_size / (1024 * 1024)  # Convert to MB
        except Exception:
            return 0.0

    def validate_model_compatibility(self, model_id: str) -> Dict[str, Any]:
        """
        Validate if a model is compatible with the current pipeline

        Args:
            model_id: Hugging Face model identifier

        Returns:
            Dictionary with compatibility information
        """
        try:
            metadata = self.get_model_metadata(model_id)

            # Check for basic compatibility
            is_diffusers = metadata.library_name == "diffusers"
            is_text2img = metadata.pipeline_tag == "text-to-image"
            has_model_files = len(metadata.model_files) > 0

            # Check for specific architectures in tags
            supported_architectures = [
                "stable-diffusion",
                "stable-diffusion-xl",
                "stable-diffusion-2",
                "controlnet",
                "latent-diffusion",
            ]

            has_supported_arch = any(
                arch in " ".join(metadata.tags).lower()
                for arch in supported_architectures
            )

            compatibility = {
                "compatible": is_diffusers and is_text2img and has_model_files,
                "is_diffusers": is_diffusers,
                "is_text2img": is_text2img,
                "has_model_files": has_model_files,
                "has_supported_arch": has_supported_arch,
                "has_safetensors": metadata.has_safetensors,
                "architecture_tags": [
                    tag
                    for tag in metadata.tags
                    if any(arch in tag.lower() for arch in supported_architectures)
                ],
                "warnings": [],
            }

            # Add warnings
            if not is_diffusers:
                compatibility["warnings"].append(
                    "Model may not be compatible with diffusers library"
                )
            if not is_text2img:
                compatibility["warnings"].append("Model is not tagged as text-to-image")
            if not has_model_files:
                compatibility["warnings"].append("No model weight files found")
            if metadata.gated:
                compatibility["warnings"].append("Model requires approval to access")

            logger.info(
                "Model compatibility check completed",
                extra={
                    "model_id": model_id,
                    "compatible": compatibility["compatible"],
                    "warnings": len(compatibility["warnings"]),
                },
            )

            return compatibility

        except Exception as e:
            logger.error(f"Error validating model compatibility for {model_id}: {e}")
            return {
                "compatible": False,
                "error": str(e),
                "warnings": [f"Could not validate compatibility: {e}"],
            }


# Default instance for easy importing
hf_manager = HuggingFaceManager()
