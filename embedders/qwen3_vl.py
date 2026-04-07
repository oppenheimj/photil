"""Qwen3-VL-Embedding backend."""

import sys
from pathlib import Path

import numpy as np

from .base import Embedder


class Qwen3VLEmbedder(Embedder):
    HF_MODEL = "Qwen/Qwen3-Embedding"
    TASK = "default"

    def __init__(self, device):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            sys.exit(
                "transformers not installed. Run:\n"
                "  pip install transformers qwen-vl-utils torch"
            )

        import torch
        self.device = device
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.HF_MODEL)
        self.model = AutoModel.from_pretrained(
            self.HF_MODEL,
            torch_dtype=torch.float16 if device.type != "cpu" else torch.float32,
        ).to(device)
        self.model.eval()

    def _get_image_messages(self, path):
        import base64
        raw = Path(path).read_bytes()
        b64 = base64.b64encode(raw).decode()
        return [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            ]}
        ]

    def _pool(self, hidden_states, attention_mask):
        seq_lens = attention_mask.sum(dim=1, dtype=self.torch.int32)
        indices = (seq_lens - 1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, hidden_states.size(-1))
        pooled = hidden_states.gather(1, indices).squeeze(1)
        pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled

    def embed_images_batched(self, paths, batch_size=32):
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            ok_paths, all_emb = [], []
            for p in batch_paths:
                try:
                    messages = self._get_image_messages(p)
                    text = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                    )
                    inputs = self.tokenizer(
                        [text], return_tensors="pt", padding=True, truncation=True,
                    ).to(self.device)
                    with self.torch.no_grad():
                        outputs = self.model(**inputs)
                    emb = self._pool(outputs.last_hidden_state, inputs["attention_mask"])
                    all_emb.append(emb.cpu().float().numpy())
                    ok_paths.append(p)
                except Exception as e:
                    print(f"  Skipping {p.name}: {e}")
            if all_emb:
                yield ok_paths, np.concatenate(all_emb, axis=0)
