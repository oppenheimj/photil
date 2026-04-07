"""Shared embedding backends for image-to-text search.

Supported backends (EmbeddingModel enum):
    openclip   — OpenCLIP  ViT-B-32 (pip install open_clip_torch)
    imagebind  — Meta ImageBind Huge  (pip install imagebind)
    qwen3_vl   — Qwen3-VL-Embedding   (pip install transformers qwen-vl-utils)
"""

from .base import Embedder, EmbeddingModel, default_device, resolve_device
from .imagebind import ImageBindEmbedder
from .openclip import OpenCLIPEmbedder
from .qwen3_vl import Qwen3VLEmbedder

_EMBEDDERS = {
    EmbeddingModel.OPENCLIP: OpenCLIPEmbedder,
    EmbeddingModel.IMAGEBIND: ImageBindEmbedder,
    EmbeddingModel.QWEN3_VL: Qwen3VLEmbedder,
}


def get_embedder(model, device):
    return _EMBEDDERS[model](device)


__all__ = [
    "Embedder",
    "EmbeddingModel",
    "default_device",
    "resolve_device",
    "get_embedder",
    "OpenCLIPEmbedder",
    "ImageBindEmbedder",
    "Qwen3VLEmbedder",
]
