#!/usr/bin/env python3
"""Visualize image embeddings as an interactive 3D scatter plot.

Loads the pre-computed embeddings store, reduces dimensionality to 3D via
PCA or t-SNE, and serves an interactive Plotly scatter plot in the browser.
Points are colored by year.  Hover to see the filename; click to open the
image in macOS Preview.

Usage:
    python visualize_embeddings.py                          # default t-SNE
    python visualize_embeddings.py --method pca             # faster PCA
    python visualize_embeddings.py --method tsne --perplexity 50
    python visualize_embeddings.py --sample 2000            # subsample for speed
"""

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_BASE_DIR = Path(".")
STORE_FILENAME = "embeddings.pkl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_store(store_path):
    """Load the embeddings pickle store."""
    if not store_path.exists():
        sys.exit(f"Store not found: {store_path}")
    with open(store_path, "rb") as f:
        return pickle.load(f)


def reduce_pca(embeddings, n_components=3):
    from sklearn.decomposition import PCA
    print(f"Running PCA to {n_components}D on {len(embeddings)} points...")
    return PCA(n_components=n_components).fit_transform(embeddings)


def reduce_tsne(embeddings, n_components=3, perplexity=30):
    from sklearn.manifold import TSNE
    print(
        f"Running t-SNE to {n_components}D on {len(embeddings)} points "
        f"(perplexity={perplexity})..."
    )
    return TSNE(
        n_components=n_components,
        perplexity=perplexity,
        init="pca",
        random_state=42,
    ).fit_transform(embeddings)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize image embeddings as an interactive 3D scatter plot.",
    )
    parser.add_argument(
        "-d", "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Base photos directory (default: current directory)",
    )
    parser.add_argument(
        "--method",
        choices=["pca", "tsne"],
        default="tsne",
        help="Dimensionality reduction method (default: tsne)",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30,
        help="t-SNE perplexity (default: 30, ignored for PCA)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Randomly subsample to this many points (default: use all)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port for the Dash server (default: 8050)",
    )
    args = parser.parse_args()

    store_path = args.base_dir / STORE_FILENAME

    # --- Load store ---
    print(f"Loading {store_path} ...")
    store = load_store(store_path)
    paths = store["paths"]
    embeddings = store["embeddings"]
    model_name = store.get("model", "unknown")
    print(f"  {len(paths)} embeddings ({embeddings.shape[1]}D, model: {model_name})")

    # --- Optional subsampling ---
    if args.sample and args.sample < len(paths):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(paths), size=args.sample, replace=False)
        idx.sort()
        paths = [paths[i] for i in idx]
        embeddings = embeddings[idx]
        print(f"  Subsampled to {len(paths)} points")

    # --- Dimensionality reduction ---
    if args.method == "pca":
        coords = reduce_pca(embeddings)
    else:
        coords = reduce_tsne(embeddings, perplexity=args.perplexity)

    # --- Prepare data ---
    mtimes = store.get("mtimes", {})
    filenames = [Path(p).name for p in paths]
    rel_paths = []
    base_str = str(args.base_dir)
    for p in paths:
        if p.startswith(base_str):
            rel_paths.append(p[len(base_str):].lstrip("/"))
        else:
            rel_paths.append(Path(p).name)

    # File ages (modification times) for coloring
    from datetime import datetime

    # 1980-01-01 as minimum plausible file date; treat anything earlier as bogus
    MIN_PLAUSIBLE_MTIME = datetime(1980, 1, 1).timestamp()

    raw_mtimes = [mtimes.get(p, 0.0) for p in paths]

    # Compute range from only plausible timestamps
    valid_mtimes = [m for m in raw_mtimes if m >= MIN_PLAUSIBLE_MTIME]
    mtime_min = min(valid_mtimes) if valid_mtimes else MIN_PLAUSIBLE_MTIME
    mtime_max = max(valid_mtimes) if valid_mtimes else mtime_min + 1
    if mtime_min == mtime_max:
        mtime_max = mtime_min + 1  # avoid division by zero

    # Clamp bogus timestamps to the valid range floor
    clamped_mtimes = [max(m, mtime_min) for m in raw_mtimes]

    # Format dates for hover text
    mtime_dates = [datetime.fromtimestamp(m).strftime("%Y-%m-%d") for m in raw_mtimes]
    hover_texts = [f"{rp}<br>{d}" for rp, d in zip(rel_paths, mtime_dates)]

    # --- Build Dash app ---
    import plotly.graph_objects as go
    from dash import Dash, Input, Output, callback_context, dcc, html

    # Black (oldest) to Red (newest) colorscale
    colorscale = [[0, "rgb(0,0,0)"], [1, "rgb(255,0,0)"]]

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode="markers",
        marker=dict(
            size=3,
            opacity=0.7,
            color=clamped_mtimes,
            colorscale=colorscale,
            cmin=mtime_min,
            cmax=mtime_max,
            colorbar=dict(
                title="File date",
                tickvals=[mtime_min, mtime_max],
                ticktext=[
                    datetime.fromtimestamp(mtime_min).strftime("%Y-%m-%d"),
                    datetime.fromtimestamp(mtime_max).strftime("%Y-%m-%d"),
                ],
            ),
        ),
        text=hover_texts,
        customdata=list(paths),
        hoverinfo="text",
    ))

    method_label = args.method.upper()
    fig.update_layout(
        title=f"Image Embeddings — {method_label} 3D ({len(paths)} images, {model_name})",
        scene=dict(
            xaxis_title=f"{method_label} 1",
            yaxis_title=f"{method_label} 2",
            zaxis_title=f"{method_label} 3",
        ),
        legend_title="",
        margin=dict(l=0, r=0, b=0, t=40),
        hovermode="closest",
    )

    app = Dash(__name__)
    app.layout = html.Div(
        style={"display": "flex", "height": "100vh", "overflow": "hidden"},
        children=[
            # Left: scatter plot
            html.Div(
                style={"flex": "1", "minWidth": 0},
                children=[
                    dcc.Graph(
                        id="scatter3d",
                        figure=fig,
                        style={"height": "95vh"},
                    ),
                    html.Div(id="click-output", style={
                        "padding": "8px",
                        "fontFamily": "monospace",
                        "fontSize": "13px",
                    }),
                ],
            ),
            # Right: thumbnail preview
            html.Div(
                id="preview-panel",
                style={
                    "width": "320px",
                    "flexShrink": "0",
                    "display": "flex",
                    "flexDirection": "column",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "borderLeft": "1px solid #ccc",
                    "background": "#1a1a1a",
                    "padding": "12px",
                },
                children=[
                    html.Div(
                        "Hover over a point to preview",
                        id="preview-label",
                        style={
                            "color": "#888",
                            "fontFamily": "monospace",
                            "fontSize": "12px",
                            "marginBottom": "8px",
                            "textAlign": "center",
                        },
                    ),
                    html.Img(
                        id="preview-img",
                        style={
                            "maxWidth": "100%",
                            "maxHeight": "80vh",
                            "objectFit": "contain",
                            "display": "none",
                        },
                    ),
                ],
            ),
        ],
    )

    @app.callback(
        Output("preview-img", "src"),
        Output("preview-img", "style"),
        Output("preview-label", "children"),
        Input("scatter3d", "hoverData"),
    )
    def on_hover(hover_data):
        hidden = {"maxWidth": "100%", "maxHeight": "80vh", "objectFit": "contain", "display": "none"}
        visible = {**hidden, "display": "block"}

        if not hover_data:
            return "", hidden, "Hover over a point to preview"

        point = hover_data["points"][0]
        full_path = point.get("customdata", "")
        if not full_path or not Path(full_path).is_file():
            return "", hidden, "File not found"

        import base64
        from PIL import Image
        from io import BytesIO

        try:
            img = Image.open(full_path)
            img.thumbnail((600, 600))
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode()
            src = f"data:image/jpeg;base64,{b64}"
            return src, visible, Path(full_path).name
        except Exception:
            return "", hidden, "Cannot load preview"

    @app.callback(
        Output("click-output", "children"),
        Input("scatter3d", "clickData"),
    )
    def on_click(click_data):
        if not click_data:
            return "Click a point to open the image in Preview."
        point = click_data["points"][0]
        full_path = point.get("customdata", "")
        if not full_path or not Path(full_path).is_file():
            return f"File not found: {full_path}"
        try:
            subprocess.Popen(["open", "-a", "Preview", full_path])
        except Exception as e:
            return f"Failed to open: {e}"
        return f"Opened: {Path(full_path).name}"

    print(f"\nStarting server on http://localhost:{args.port}")
    print("Click a point to open the image in Preview. Ctrl+C to stop.\n")
    app.run(debug=False, port=args.port)


if __name__ == "__main__":
    main()
