#!/usr/bin/env python3
"""Recursively embed all images in a directory, saving a single embeddings store.

Usage:
    python embed_images.py                 # embed all new images (default settings)
    python embed_images.py --force         # re-embed everything from scratch
    python embed_images.py --model openclip --batch-size 64
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from embedders import EmbeddingModel, get_embedder, resolve_device

DEFAULT_BASE_DIR = Path(".")
STORE_FILENAME = "embeddings.pkl"

STANDARD_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".webp"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_size(size_bytes):
    """Return a human-readable file size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def discover_images(base_dir):
    """Recursively find all standard-format images under *base_dir*.

    Returns a sorted list of Path objects (absolute).
    """
    base = Path(base_dir).resolve()
    images = []
    for f in base.rglob("*"):
        if f.is_file() and f.suffix.lower() in STANDARD_EXTENSIONS:
            images.append(f)
    return sorted(images)


def get_mtime(path):
    """Return the modification time of *path* as a float."""
    return Path(path).stat().st_mtime


def load_store(store_path):
    """Load existing embeddings store, or return None."""
    if store_path.exists():
        with open(store_path, "rb") as f:
            return pickle.load(f)
    return None


def save_store(store, store_path):
    """Save embeddings store to disk."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "wb") as f:
        pickle.dump(store, f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Recursively embed images and save to an embeddings store.",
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
        default=EmbeddingModel.OPENCLIP,
        choices=list(EmbeddingModel),
        help="Embedding model backend (default: openclip)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (default: auto-detect cuda/mps/cpu)",
    )
    parser.add_argument(
        "-b", "--batch-size",
        type=int,
        default=32,
        help="Images per batch (default: 32)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed everything (ignore existing store)",
    )
    args = parser.parse_args()

    store_path = (args.base_dir / STORE_FILENAME).resolve()

    # --- Discover images ---
    print(f"\nRecursively searching {args.base_dir.resolve()}...")
    all_images = discover_images(args.base_dir)
    if not all_images:
        sys.exit("No standard-format images found.")

    all_paths_set = {str(p) for p in all_images}

    # --- Load existing store ---
    existing_store = None if args.force else load_store(store_path)

    if existing_store and existing_store.get("model") != args.model.value:
        print(
            f"\nWarning: existing store uses model '{existing_store['model']}' "
            f"but you requested '{args.model.value}'.\n"
            f"Use --force to re-embed with the new model.\n"
        )
        sys.exit(1)

    # --- Diff against existing store ---
    if existing_store:
        stored_paths = existing_store["paths"]
        stored_mtimes = existing_store.get("mtimes", {})
        stored_paths_set = set(stored_paths)

        # Build index: path -> row position in existing arrays
        path_to_idx = {p: i for i, p in enumerate(stored_paths)}

        # Paths that no longer exist on disk
        removed_paths = stored_paths_set - all_paths_set

        # Paths that still exist and whose mtime hasn't changed
        kept_indices = []
        kept_paths = []
        kept_mtimes = {}

        # Paths that need (re-)embedding: new or modified
        to_embed = []

        for img in all_images:
            p = str(img)
            if p in stored_paths_set:
                current_mtime = get_mtime(img)
                if p in stored_mtimes and stored_mtimes[p] == current_mtime:
                    # Unchanged — keep existing embedding
                    kept_indices.append(path_to_idx[p])
                    kept_paths.append(p)
                    kept_mtimes[p] = current_mtime
                else:
                    # Modified — re-embed
                    to_embed.append(img)
            else:
                # New file
                to_embed.append(img)

        kept_embeddings = existing_store["embeddings"][kept_indices] if kept_indices else np.empty((0, 0))
        modified = len(to_embed) - (len(all_paths_set) - len(stored_paths_set) - len(removed_paths - all_paths_set))
    else:
        kept_paths = []
        kept_mtimes = {}
        kept_embeddings = np.empty((0, 0))
        removed_paths = set()
        to_embed = list(all_images)
        modified = 0

    new_count = len(to_embed) - modified if existing_store else len(to_embed)
    removed_count = len(removed_paths)

    # --- Print summary ---
    device = resolve_device(args.device)
    print(f"\n  Model:           {args.model.value}")
    print(f"  Device:          {device}")
    print(f"  Total images:    {len(all_images)}")
    print(f"  Already stored:  {len(kept_paths)}")
    if removed_count:
        print(f"  Removed (gone):  {removed_count}")
    if modified and existing_store:
        print(f"  Modified:        {modified}")
    if new_count:
        print(f"  New:             {new_count}")
    print(f"  To embed:        {len(to_embed)}\n")

    if not to_embed and not removed_paths:
        print("Everything is up to date. Nothing to do.")
        return

    if not to_embed:
        # Only removals — save the pruned store
        store = {
            "paths": kept_paths,
            "embeddings": kept_embeddings,
            "mtimes": kept_mtimes,
            "model": args.model.value,
        }
        save_store(store, store_path)
        size = store_path.stat().st_size
        print(f"Pruned store saved: {store_path}")
        print(f"  {len(kept_paths)} embeddings, {format_size(size)}")
        return

    # --- Embed new / modified images ---
    print(f"Loading {args.model.value} model...")
    embedder = get_embedder(args.model, device)

    new_paths_str = []
    new_mtimes = {}
    new_embeddings = []

    with tqdm(total=len(to_embed), unit="img", desc="Embedding") as pbar:
        for ok_paths, batch_emb in embedder.embed_images_batched(
            to_embed, batch_size=args.batch_size,
        ):
            for p in ok_paths:
                ps = str(p)
                new_paths_str.append(ps)
                new_mtimes[ps] = get_mtime(p)
            new_embeddings.append(batch_emb)
            pbar.update(len(ok_paths))

    if not new_embeddings:
        print("No images were successfully embedded.")
        if kept_paths:
            store = {
                "paths": kept_paths,
                "embeddings": kept_embeddings,
                "mtimes": kept_mtimes,
                "model": args.model.value,
            }
            save_store(store, store_path)
        return

    new_emb_array = np.concatenate(new_embeddings, axis=0)

    # --- Merge with existing ---
    if len(kept_paths) > 0 and kept_embeddings.shape[1] > 0:
        final_paths = kept_paths + new_paths_str
        final_embeddings = np.concatenate([kept_embeddings, new_emb_array], axis=0)
    else:
        final_paths = new_paths_str
        final_embeddings = new_emb_array

    final_mtimes = {**kept_mtimes, **new_mtimes}

    store = {
        "paths": final_paths,
        "embeddings": final_embeddings,
        "mtimes": final_mtimes,
        "model": args.model.value,
    }
    save_store(store, store_path)

    size = store_path.stat().st_size
    print(f"\nSaved: {store_path}")
    print(f"  {len(final_paths)} embeddings, {format_size(size)}")

    print("\nWhat's next?")
    print("  photil-search \"a dog on the beach\"   — find similar images by text")
    print("  photil-viz                            — explore embeddings in 3D")
    print("  photil-viz --method pca               — faster 3D view with PCA")


if __name__ == "__main__":
    main()
