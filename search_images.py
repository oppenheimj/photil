#!/usr/bin/env python3
"""Search a photo collection by text prompt using pre-computed embeddings.

Usage:
    photil-search "sunset over water"
    photil-search "kids playing" 20
    photil-search "mountain landscape" --threshold 0.25
"""

import argparse
import os
import pickle
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from embedders import EmbeddingModel, get_embedder, resolve_device

DEFAULT_BASE_DIR = Path(".")


def open_files(file_paths):
    """Open image files in the OS default viewer."""
    paths = [str(p) for p in file_paths]
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-a", "Preview"] + paths)
    elif sys.platform == "win32":
        for p in paths:
            os.startfile(p)
    else:
        # Linux / other — try xdg-open
        for p in paths:
            subprocess.Popen(["xdg-open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"\nOpened {len(paths)} image(s).")


def extract_year(path_str):
    """Extract the year component from a path like .../Pictures/2024/..."""
    m = re.search(r"/(\d{4})/", path_str)
    return m.group(1) if m else "unknown"


def main():
    parser = argparse.ArgumentParser(
        description="Text-to-image search over pre-computed photo embeddings.",
    )
    parser.add_argument(
        "query",
        help="Text prompt to search for",
    )
    parser.add_argument(
        "n",
        nargs="?",
        type=int,
        default=3,
        help="Number of results to return (default: 3)",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=None,
        help="Minimum similarity score (optional, overrides n)",
    )
    parser.add_argument(
        "-d", "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Base photos directory (default: current directory)",
    )
    parser.add_argument(
        "-m", "--model",
        type=EmbeddingModel,
        default=None,
        choices=list(EmbeddingModel),
        help="Override model (default: auto-detect from store)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (default: auto-detect cuda/mps/cpu)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Don't open matching images in the default viewer",
    )
    args = parser.parse_args()

    store_path = args.base_dir / "embeddings.pkl"
    if not store_path.exists():
        sys.exit(
            f"Embeddings not found: {store_path}\n"
            "Run photil-embed first to generate embeddings."
        )

    # --- Load store ---
    with open(store_path, "rb") as f:
        store = pickle.load(f)

    stored_model = store.get("model", "openclip")
    model = args.model or EmbeddingModel(stored_model)

    if model.value != stored_model:
        sys.exit(
            f"Model mismatch: store was built with '{stored_model}' "
            f"but --model={model.value} was requested.\n"
            "Re-run photil-embed with the matching model or omit --model."
        )

    paths = store["paths"]
    embeddings = store["embeddings"]

    # --- Embed query ---
    device = resolve_device(args.device)
    print(f"Model: {model.value}  |  Device: {device}  |  {len(paths)} images indexed\n")

    embedder = get_embedder(model, device)
    text_emb = embedder.embed_text(args.query)

    # --- Rank results ---
    scores = embeddings @ text_emb
    ranked = np.argsort(scores)[::-1]

    if args.threshold is not None:
        result_indices = [i for i in ranked if scores[i] >= args.threshold]
    else:
        result_indices = ranked[: args.n].tolist()

    if not result_indices:
        print(f'No results above threshold {args.threshold} for: "{args.query}"')
        return

    # --- Display ranked results ---
    print(f'Top {len(result_indices)} results for: "{args.query}"\n')
    result_paths = []
    for rank, idx in enumerate(result_indices, 1):
        p = paths[idx]
        result_paths.append(p)
        # Show path relative to base_dir for readability
        try:
            rel = Path(p).relative_to(args.base_dir.resolve())
        except ValueError:
            rel = p
        print(f"  {rank:>3}. {rel}  ({scores[idx]:.4f})")

    # --- Per-year summary ---
    year_counts = Counter(extract_year(p) for p in result_paths)
    print(f"\nResults by year:")
    for year in sorted(year_counts):
        print(f"  {year}: {year_counts[year]}")

    # --- Open results ---
    if not args.no_open:
        open_files(sorted(result_paths, reverse=True))


if __name__ == "__main__":
    main()
