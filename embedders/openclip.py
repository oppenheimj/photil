"""OpenCLIP embedding backend (ViT-B-32)."""

import sys

import numpy as np

from .base import Embedder


class OpenCLIPEmbedder(Embedder):
    MODEL = "ViT-B-32"
    PRETRAINED = "laion2b_s34b_b79k"

    def __init__(self, device):
        try:
            import open_clip
        except ImportError:
            sys.exit("OpenCLIP not installed. Run:  pip install open_clip_torch")

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.MODEL, pretrained=self.PRETRAINED, device=device,
        )
        self.tokenizer = open_clip.get_tokenizer(self.MODEL)
        self.model.eval()

    def embed_images_batched(self, paths, batch_size=32):
        import torch
        from PIL import Image

        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            tensors, ok_paths = [], []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    tensors.append(self.preprocess(img))
                    ok_paths.append(p)
                except Exception as e:
                    print(f"  Skipping {p.name}: {e}")
            if not tensors:
                continue
            batch = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                emb = self.model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            yield ok_paths, emb.cpu().numpy()

    def embed_text(self, query):
        import torch
        tokens = self.tokenizer([query]).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().squeeze()
