"""Meta ImageBind Huge embedding backend."""

import sys

from .base import Embedder


class ImageBindEmbedder(Embedder):
    def __init__(self, device):
        try:
            from imagebind.models import imagebind_model
        except ImportError:
            sys.exit(
                "ImageBind not installed. Install from source:\n"
                "  pip install git+https://github.com/facebookresearch/ImageBind"
            )

        import torch
        self.device = device
        self.model = imagebind_model.imagebind_huge(pretrained=True)
        self.model.to(device)
        self.model.eval()
        self.torch = torch

    def embed_images_batched(self, paths, batch_size=32):
        from imagebind import data as bind_data
        from imagebind.models.imagebind_model import ModalityType

        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            str_paths = [str(p) for p in batch_paths]
            inputs = {
                ModalityType.VISION: bind_data.load_and_transform_vision_data(
                    str_paths, self.device,
                ),
            }
            with self.torch.no_grad():
                emb = self.model(inputs)[ModalityType.VISION]
            emb = emb / emb.norm(dim=-1, keepdim=True)
            yield batch_paths, emb.cpu().numpy()

    def embed_text(self, query):
        from imagebind import data as bind_data
        from imagebind.models.imagebind_model import ModalityType

        inputs = {
            ModalityType.TEXT: bind_data.load_and_transform_text(
                [query], self.device,
            ),
        }
        with self.torch.no_grad():
            emb = self.model(inputs)[ModalityType.TEXT]
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().squeeze()
