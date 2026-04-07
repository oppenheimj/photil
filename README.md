<p align="center">
  <img src="photil_logo.png" alt="photil logo" width="128">
</p>

# photil

Command-line tool for photo management

## Install

### With pipx (recommended)

[pipx](https://pipx.pypa.io/) installs photil into its own isolated environment and puts the commands on your `$PATH` — no virtual environment activation needed.

```bash
brew install pipx
# or: python3 -m pip install --user pipx && pipx ensurepath

pipx install git+https://github.com/joppenheim/photil
```

### Update || uninstall

```bash
pipx upgrade photil     # pull the latest version
pipx uninstall photil   # remove completely
```

## Usage

### `photil-embed`

Execute this command in your photo library directory to recursively search all subdirectories for standard-format images, embed them, and save to `embeddings.pkl`. Subsequent runs are incremental — only new or modified images are embedded.

```bash
photil-embed                    # embed all new images (default: openclip)
photil-embed --batch-size 64    # larger batches (if you have VRAM)
```

### `photil-search`

Text-to-image search over the pre-computed embeddings.

```bash
photil-search "sunset" 20
```

_NOTE: This command must be run in a directory containing an `embeddings.pkl` file._

### `photil-viz`

Interactive 3D scatter plot of your embeddings (PCA or t-SNE). Points are colored by year. Hover to see the filename; click a point to open the image in macOS Preview.

```bash
photil-viz                      # default: t-SNE, opens in browser
photil-viz --method pca         # faster PCA reduction
```

_NOTE: This command must be run in a directory containing an `embeddings.pkl` file._

<p align="center">
  <img src="photil-viz_demo.gif" alt="photil-viz demo" width="600">
</p>

### `photil-clean`

Clean up orphaned `.CR3` raw files after culling JPGs. The typical workflow is: shoot JPG+RAW, cull JPGs you don't want, then run `photil-clean` to delete the raw files whose matching JPGs were removed.

Expects this directory structure:

```
photos/
└── 2025/
    ├── IMG_0001.JPG      ← kept after manual culling
    ├── IMG_0002.JPG      ← kept after manual culling
    └── raw/
        ├── IMG_0001.CR3  ← kept (matching JPG exists)
        ├── IMG_0002.CR3  ← kept (matching JPG exists)
        └── IMG_0003.CR3  ← orphaned (IMG_0003.JPG was deleted)
```

A `.CR3` is considered orphaned if no `.JPG` with the same filename stem exists in the parent year directory.

```bash
photil-clean 2025            # find and delete orphaned .CR3 files
photil-clean 2025 --dry-run  # preview without deleting
```

## Development

```bash
git clone https://github.com/joppenheim/photil
cd photil
python3 -m venv .venv                        # create a virtual environment
source .venv/bin/activate                    # activate it (needed for pip)
pip install -e .                             # editable install with all deps
```

Code changes take effect immediately (editable install).

If you change `pyproject.toml` (dependencies, entry points), re-run:

```bash
pip install -e .
```

To use `photil-*` commands in a new terminal session, activate the venv first:

```bash
source /path/to/photil/.venv/bin/activate
```
