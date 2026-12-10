# MERci/plots/round_mosaic_plots.py
"""Plotting for ``notebooks/during_imaging/round_mosaics.ipynb`` (see
:mod:`MERci.live_round_mosaic` for the logic that builds the canvases)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Dict

import numpy as np
from matplotlib.figure import Figure
from IPython.display import Image as DisplayImage, clear_output, display
from PIL import Image


def _downsample_for_preview(canvas: np.ndarray, max_px: int) -> np.ndarray:
    """
    Long side capped at *max_px* -- PIL's own resize, confirmed directly to
    cost well under 0.1s even for a real ~10600x6700 px canvas (vs. ~6s for
    matplotlib to ``imshow``+draw that array at full resolution). Returns
    the canvas unchanged if it's already small enough (e.g. early in a
    round, before many FOVs are placed).
    """
    scale = min(1.0, max_px / max(canvas.shape))
    if scale >= 1.0:
        return canvas
    new_w, new_h = max(1, int(canvas.shape[1] * scale)), max(1, int(canvas.shape[0] * scale))
    return np.array(Image.fromarray(canvas).resize((new_w, new_h)))


# One figure per number of colors, kept for the whole session and updated in
# place by show_round_mosaic. Made with Figure(), not pyplot, so the inline
# backend does not track it: it is not shown again when a cell ends.
_LIVE_FIGURES: Dict[int, tuple] = {}


def show_round_mosaic(
    round_id: int,
    canvases: Dict[float, np.ndarray],
    label,
    mosaic_paths: Dict[float, Path],
    live_preview_max_px: int,
    save_full_res: bool = True,
) -> None:
    """
    Redraw the on-screen figure from a DOWNSAMPLED preview
    (:func:`_downsample_for_preview` -- the full-resolution array is
    expensive for matplotlib to draw at real production scale, confirmed
    directly, which would otherwise dominate wall-clock time and make
    per-tile "live" redraws arrive only every several seconds).

    The figure is created once per number of colors and then only updated
    (``set_data``). Creating a figure per call leaked about 5 MB per call in
    a Jupyter kernel, even with ``plt.close``: over a week-long run that
    exhausted the acquisition computer's memory (2026-12-06). ``set_data``
    does not rescale colors, so the image is drawn with fixed 0-255 limits;
    the canvases are already contrast-stretched uint8.

    The figure is shown as PNG bytes (``IPython.display.Image``), not with
    ``display(fig)``: IPython draws a ``Figure`` as an image only once the
    inline backend has been loaded, which happens when pyplot first makes a
    figure. The notebook makes none, so ``display(fig)`` showed only the text
    ``<Figure size ...>`` (MF4, 2026-12-09).

    *save_full_res* controls whether every color's current FULL-RESOLUTION
    canvas also gets (re)written to *mosaic_paths* this call -- also
    expensive at real scale (confirmed directly), so the caller
    (``LiveRoundMosaicBuilder.build_round_mosaic``'s ``maybe_redraw``)
    throttles this far more coarsely than the cheap on-screen preview.
    """
    colors = sorted(canvases)
    previews = [_downsample_for_preview(canvases[c], live_preview_max_px) for c in colors]
    n = max(len(colors), 1)
    if n not in _LIVE_FIGURES:
        fig = Figure(figsize=(6 * n, 6))
        axes = fig.subplots(1, n, squeeze=False)[0]
        images = []
        for ax in axes:
            images.append(ax.imshow(np.zeros((2, 2), np.uint8), cmap="gray", vmin=0, vmax=255))
            ax.axis("off")
        _LIVE_FIGURES[n] = (fig, axes, images)
    fig, axes, images = _LIVE_FIGURES[n]
    for ax, im, color_nm, preview in zip(axes, images, colors, previews):
        im.set_data(preview)
        im.set_extent((-0.5, preview.shape[1] - 0.5, preview.shape[0] - 0.5, -0.5))
        ax.set_title(f"round {label} — {color_nm:.0f} nm")
    fig.tight_layout()
    png = BytesIO()
    fig.savefig(png, format="png")
    clear_output(wait=True)
    display(DisplayImage(data=png.getvalue(), format="png"))
    if save_full_res:
        for color_nm, canvas in canvases.items():
            Image.fromarray(canvas).save(str(mosaic_paths[color_nm]))
