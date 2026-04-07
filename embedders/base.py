"""Common interface and helpers for all embedding backends."""

import abc
import enum


# ---------------------------------------------------------------------------
# Enum for model selection
# ---------------------------------------------------------------------------

class EmbeddingModel(enum.Enum):
    OPENCLIP = "openclip"
    IMAGEBIND = "imagebind"
    QWEN3_VL = "qwen3_vl"

    def __str__(self):
        return self.value


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def default_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(name):
    import torch
    if name is None:
        return default_device()
    return torch.device(name)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class Embedder(abc.ABC):
    """Common interface for all embedding backends."""

    @abc.abstractmethod
    def embed_images_batched(self, paths, batch_size=32):
        """Yield (batch_paths, batch_embeddings) per batch.

        batch_paths:      list[Path] — the paths successfully embedded
        batch_embeddings: np.ndarray[B, D] — L2-normalised vectors
        """

    @abc.abstractmethod
    def embed_text(self, query):
        """Return a 1-D L2-normalised embedding vector (np.ndarray[D])."""
