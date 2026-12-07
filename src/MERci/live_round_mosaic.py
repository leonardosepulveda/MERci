# MERci/live_round_mosaic.py
"""
Logic behind ``notebooks/during_imaging/round_mosaics.ipynb``: a live
quick-look mosaic (one per imaging color) from one frame per FOV near a
target stage z, for the selected rounds. Unlike
:func:`MERci.scheduler.build_round_mosaics` (mid-z, optional FFC, built once
a round is complete), it runs during acquisition and shows partial progress.

``LiveRoundMosaicBuilder`` keeps per-session state (FFC fields, contrast
ranges, tile layout, canvases) across polls so nothing is recomputed.

**Tile cache before FFC and stretch.** Each FOV's tile is cached as the
oriented, resized float32 frame (:meth:`tile_cache_path`, ``.npy``), before
the FFC division and the contrast stretch. Both are applied when a tile is
placed, so a round can be re-rendered with another contrast range or FFC
setting from the cache, without reading raw frames. FFC on a cached tile
divides by the field resized to the tile size; the field is smooth, so this
is close to dividing at full resolution (see :meth:`render_tile`).

**Tile by tile.** Each round/color has a persistent canvas
(:meth:`get_canvas`) laid out by :meth:`get_round_layout` for every FOV
*planned* for the round, at the positions ``analysis.round`` would use, so
tiles never move as FOVs arrive. :meth:`build_round_mosaic` first loads all
tiles already cached on disk and shows them once, then reads/corrects/places
the rest one by one with a throttled redraw.

**Cheap redraws.** On a ~10600x6700 px canvas a full ``imshow`` takes ~6 s
and a full PNG write ~3 s. The on-screen preview is downsampled first
(:func:`MERci.plots.round_mosaic_plots.show_round_mosaic`, < 0.1 s) and
redrawn every ``live_redraw_min_interval_sec``; the full PNG is rewritten
only every ``disk_save_min_interval_sec``, and only when a tile was placed
since the last write (a poll that places nothing, e.g. while a movie is
still being written, redraws the screen but leaves the PNG alone).

**Memory.** The notebook runs for a whole experiment next to the
acquisition software, so its memory has to stay flat. By design the builder
holds one uint8 canvas per round and color (about 4 GB for 27 rounds). The
notebook's polling loop checks :func:`kernel_memory_gb` every poll and
stops above a limit, so a leak stops the mosaic and not the acquisition.

**Camera orientation.** Every raw frame is oriented with
``apply_microscope_orientation`` right after reading, before
FFC/stretch/placement; the thumbnails it writes are therefore oriented, like
``fov.analyze_file``'s. A cached FFC field is estimated from raw pixels and
oriented once (equivalent, since averaging, isotropic smoothing,
percentiles and clipping commute with a transpose/flip).

**Existing is not the same as readable.** HAL creates a FOV's image store
when it starts writing, so :meth:`round_imaged_fov_ids`'s ``.exists()``
check can call a FOV imaged while it is still being written.
``is_path_stable`` is checked right before each read, and an unstable FOV
is retried on the next poll.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import psutil
from skimage.transform import resize as sk_resize

from .common.config import ExperimentConfig
from .common.io import is_path_stable, read_image_frames
from .common.metadata import (
    FOCUSTEST_ROUND_ID, ExperimentMetadata, RoundInfo, SeriesInfo, first_existing_path,
)
from .acquisition.configs import iter_round_frame_tables
from .acquisition.configs import apply_microscope_orientation, load_microscope_orientation
from .acquisition.positions import find_exterior_fovs, median_nn_distance
from .analysis.ffc import apply_ffc, compute_ffc_field_for_color, load_ffc_field, save_ffc_field
from .analysis.fov import create_thumbnail
from .analysis.round import layout_tiles
from .progress import thumbnail_filename
from .scheduler import resolve_round_flip_y
from .plots.round_mosaic_plots import show_round_mosaic



def register_focustest_round(
    metadata: ExperimentMetadata,
    config: ExperimentConfig,
    microscope: str,
    focustest_round_id: int = FOCUSTEST_ROUND_ID,
) -> bool:
    """
    Register the focus-lock test (``before_imaging``'s
    ``create_focus_test_dave_config``) as a synthetic round in *metadata*,
    if this experiment has one.

    It's a standalone calibration procedure, not a real imaging round in
    ``round_info.csv``, so :meth:`ExperimentMetadata.load` never sees it.
    Registering it here (as *focustest_round_id*) lets it show up
    in a round-selection UI exactly like any other round, with no further
    setup, whenever this experiment actually has a focus-test HAL config and
    its own ``data/focus_test/`` movies.

    Returns True iff a round was registered (False if already present, or no
    focus-test HAL config was found).
    """
    if focustest_round_id in metadata.rounds:
        return False
    mic = microscope.lower()
    hal_configs = sorted(config.settings_dir.glob(f"hal-config-{mic}-focustest-*.xml"))
    if not hal_configs:
        return False
    # Same per-FOV zero-pad width Dave itself uses for these movies' filenames
    # (v2Generator's copyChildren pads to len(str(n_fovs)) -- confirmed
    # directly against the real source -- distinct from round_info.csv series
    # patterns' fov_pad_width convention used everywhere else).
    pad = len(str(metadata.n_fovs))
    series = SeriesInfo(
        name         = f"hal-{mic}-focustest_{{fov:0{pad}d}}",
        round_id     = focustest_round_id,
        imaging_type = "focustest",
        hal_config   = hal_configs[-1].name,
        data_dir     = config.data_dir / "focus_test",
    )
    series.candidate_dirs = [series.data_dir]
    round_info = RoundInfo(round_id=focustest_round_id, series=[series])
    for fov_id in sorted(metadata.fovs):
        round_info.fov_files[fov_id] = [series.resolve_path(fov_id, config.image_suffix)]
    metadata.rounds[focustest_round_id] = round_info
    metadata.all_series.append(series)
    return True


def resize_tile(frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize *frame* to *target_size* ``(width, height)`` as float32, no stretch."""
    tw, th = target_size
    return sk_resize(frame.astype(np.float32), (th, tw), anti_aliasing=True,
                     preserve_range=True).astype(np.float32)


def stretch_tile(tile: np.ndarray, vmin_vmax: Tuple[float, float]) -> np.ndarray:
    """Contrast-stretch *tile* with a fixed ``(vmin, vmax)`` to uint8."""
    vmin, vmax = vmin_vmax
    if vmax <= vmin:
        return np.zeros(tile.shape, dtype=np.uint8)
    stretched = np.clip((tile.astype(np.float32) - vmin) / (vmax - vmin), 0.0, 1.0)
    return (stretched * 255).astype(np.uint8)


def stretch_to_uint8(
    frame: np.ndarray, target_size: Tuple[int, int], vmin_vmax: Tuple[float, float],
) -> np.ndarray:
    """
    Resize *frame* to *target_size*, then contrast-stretch it with a FIXED
    ``(vmin, vmax)`` (see
    :meth:`LiveRoundMosaicBuilder.get_or_compute_contrast_range` -- not a
    per-frame percentile). Resizing first only changes saturated pixels:
    the stretch is a per-pixel clip plus a linear map.
    """
    return stretch_tile(resize_tile(frame, target_size), vmin_vmax)


def kernel_memory_gb() -> float:
    """
    Memory of this process in GB: the private (committed) bytes on Windows,
    which is what exhausts the machine's virtual memory, and the resident
    set size elsewhere.
    """
    info = psutil.Process().memory_info()
    return getattr(info, "private", info.rss) / 2**30


class LiveRoundMosaicBuilder:
    """
    Per-session state + logic for one live-mosaic notebook run. See module
    docstring for the overall design.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        metadata: ExperimentMetadata,
        microscope: str,
        microscope_orientation_dir: Path,
        cache_dir: Path,
        figures_dir: Path,
        thumbnails_dir: Path,
        notebook_name: str,
        target_z_um: float,
        excluded_colors: List[float],
        focustest_round_id: Optional[int] = FOCUSTEST_ROUND_ID,
        enable_ffc: bool = False,
        ffc_n_fovs: int = 10,
        contrast_sample_n_fovs: int = 10,
        contrast_low_pct: float = 5.0,
        contrast_high_pct: float = 99.0,
        live_preview_max_px: int = 1400,
        live_redraw_min_interval_sec: float = 0.5,
        disk_save_min_interval_sec: float = 20.0,
        catchup_read_delay_sec: float = 0.02,
    ):
        self.config = config
        self.metadata = metadata
        self.microscope = microscope
        self.cache_dir = Path(cache_dir)
        self.figures_dir = Path(figures_dir)
        self.thumbnails_dir = Path(thumbnails_dir)
        self.notebook_name = notebook_name
        self.target_z_um = target_z_um
        self.excluded_colors = excluded_colors
        self.focustest_round_id = focustest_round_id
        self.enable_ffc = enable_ffc
        self.ffc_n_fovs = ffc_n_fovs
        self.contrast_sample_n_fovs = contrast_sample_n_fovs
        self.contrast_low_pct = contrast_low_pct
        self.contrast_high_pct = contrast_high_pct
        self.live_preview_max_px = live_preview_max_px
        self.live_redraw_min_interval_sec = live_redraw_min_interval_sec
        self.disk_save_min_interval_sec = disk_save_min_interval_sec
        self.catchup_read_delay_sec = catchup_read_delay_sec

        self.microscope_orientation = load_microscope_orientation(microscope, microscope_orientation_dir)

        # Exterior FOVs (outer edge of the imaged grid) are used both for FFC
        # sampling (likely near-empty) and excluded from contrast sampling
        # (likely NOT to carry real tissue signal) -- computed once from the
        # full planned FOV grid, independent of what's imaged so far.
        positions = {f: metadata.fovs[f].position for f in metadata.fovs}
        self.step_size_um = median_nn_distance([positions[f] for f in sorted(positions)])
        self.exterior_fov_ids: Set[int] = find_exterior_fovs(positions, self.step_size_um)

        self._ffc_fields: Dict[float, np.ndarray] = {}
        self._ffc_tile_fields: Dict[float, np.ndarray] = {}
        self._contrast_ranges: Dict[Tuple[int, float], Tuple[float, float]] = {}
        self._round_layouts: Dict[int, dict] = {}
        self._mosaic_canvases: Dict[Tuple[int, float], np.ndarray] = {}
        self._placed_tiles: Dict[Tuple[int, float], Set[int]] = {}
        # FOVs placed with a per-tile stretch because no shared range existed
        # yet; re-placed from the tile cache once one does.
        self._provisional_tiles: Dict[Tuple[int, float], Set[int]] = {}

    # ── Round/color/frame resolution ────────────────────────────────────────

    def resolve_round_color_frames(self, round_id: int) -> Dict[float, int]:
        """
        Return ``{color_nm: frame_idx}`` for *round_id*'s own frame table --
        the frame closest to ``target_z_um`` for every real color it has,
        except ``excluded_colors`` (and blanks, which have no color at all).

        The focus-test round is exempt from ``excluded_colors``: its only
        real channel is normally 488 nm (the bead/focus-lock color, excluded
        everywhere else as "not real tissue signal"), but for the focus-test
        round itself 488 nm IS the signal being checked -- excluding it would
        leave the round with no resolved colors at all.
        """
        color_frames: Dict[float, int] = {}
        for _, frame_table in iter_round_frame_tables(round_id, self.config, self.metadata):
            for color in sorted(frame_table["color"].dropna().unique()):
                if round_id != self.focustest_round_id and any(
                    round(color) == round(excluded) for excluded in self.excluded_colors
                ):
                    continue
                candidates = frame_table[frame_table["color"].round(0) == round(color)]
                frame_idx = int((candidates["z"] - self.target_z_um).abs().idxmin())
                resolved_z = float(candidates.loc[frame_idx, "z"])
                color_frames[float(color)] = frame_idx
                if abs(resolved_z - self.target_z_um) > 5.0:
                    print(f"  round {round_id}, color {color:.0f} nm: nearest available z is "
                          f"{resolved_z:.1f} um (requested {self.target_z_um:.1f} um) -- frame {frame_idx}")
        return color_frames

    def resolve_round_token(self, token) -> int:
        """``int`` -> that round id directly; ``str`` -> resolved by imaging_type."""
        if isinstance(token, str):
            return self.metadata.round_for_imaging_type(token)
        return int(token)

    def round_label_for(self, round_id: int):
        """``"cells"`` if *round_id* has a cells series, else *round_id* itself."""
        return "cells" if self.metadata.is_cells_round(round_id) else round_id

    # ── FOV / processed-state bookkeeping ───────────────────────────────────

    def round_imaged_fov_ids(self, round_id: int) -> List[int]:
        series = self.metadata.series_for_round(round_id)
        return [
            fov_id for fov_id in sorted(self.metadata.fovs)
            if first_existing_path(series, fov_id, self.config.image_suffix) is not None
        ]

    def thumbnail_path_for(self, image_path: Path, frame_idx: int) -> Path:
        return self.thumbnails_dir / thumbnail_filename(image_path.stem, frame_idx)

    def fov_is_processed(
        self, round_id: int, fov_id: int, color_frames: Dict[float, int], series: List[SeriesInfo],
    ) -> bool:
        """True iff *fov_id* has a cached thumbnail for EVERY color of this round."""
        image_path = first_existing_path(series, fov_id, self.config.image_suffix)
        if image_path is None:
            return False
        return all(self.thumbnail_path_for(image_path, frame_idx).exists()
                   for frame_idx in color_frames.values())

    def build_state_df(self, round_ids: List[int], round_color_frames: Dict[int, Dict[float, int]]) -> pd.DataFrame:
        """
        One row per round in *round_ids*: how many of its FOVs are imaged
        right now, how many already have a computed thumbnail for every one
        of that round's colors ("processed"), and the experiment's total FOV
        count.
        """
        rows = []
        for round_id in round_ids:
            color_frames = round_color_frames[round_id]
            series = self.metadata.series_for_round(round_id)
            imaged_ids = self.round_imaged_fov_ids(round_id)
            processed_ids = [f for f in imaged_ids if self.fov_is_processed(round_id, f, color_frames, series)]
            rows.append({
                "round": self.round_label_for(round_id), "round_id": round_id,
                "imaged_fovs": len(imaged_ids), "processed_fovs": len(processed_ids),
                "total_fovs": self.metadata.n_fovs,
            })
        return pd.DataFrame(rows, columns=["round", "round_id", "imaged_fovs", "processed_fovs", "total_fovs"])

    # ── Canvas / tile-cache paths ────────────────────────────────────────────

    def mosaic_path(self, round_id: int, color_nm: float) -> Path:
        return self.figures_dir / f"{self.notebook_name}.round{round_id:03d}_{color_nm:.0f}nm.png"

    def tile_cache_path(self, round_id: int, color_nm: float, fov_id: int) -> Path:
        """
        Per-round/color/FOV canvas-tile cache, distinct from
        :meth:`thumbnail_path_for`'s per-frame-percentile "processed" marker.
        Holds the oriented frame resized to ``thumbnail_size`` as float32
        (``.npy``), before FFC and the contrast stretch, so it serves any
        FFC setting or contrast range (:meth:`render_tile`). Older ``.png``
        tile caches (already stretched) are ignored.
        """
        d = self.cache_dir / "tiles"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"round{round_id:03d}_{color_nm:.0f}nm_fov{fov_id:04d}.npy"

    def render_tile(
        self, tile: np.ndarray, color_nm: float, ffc_field: Optional[np.ndarray],
        vmin_vmax: Optional[Tuple[float, float]],
    ) -> Tuple[np.ndarray, bool]:
        """
        Turn a cached float tile into canvas pixels: divide by *ffc_field*
        resized to the tile (when given), then stretch with *vmin_vmax*.
        Without a shared range yet, stretch with this tile's own
        ``contrast_low_pct``/``contrast_high_pct`` percentiles instead.
        Returns ``(uint8 tile, used the shared range)``.

        Dividing after downsampling differs from dividing the full frame
        first only where the field varies within one tile pixel. The field is
        smooth: on 30 LT066 lineage FOVs (127 px tiles, 560/650 nm) the
        median relative difference was 0.05% (max 2.3%), and 99.8-99.9% of
        8-bit pixels were within one gray level.
        """
        if ffc_field is not None:
            if color_nm not in self._ffc_tile_fields:
                self._ffc_tile_fields[color_nm] = resize_tile(ffc_field, self.config.thumbnail_size)
            tile = apply_ffc(tile, self._ffc_tile_fields[color_nm])
        if vmin_vmax is None:
            lo, hi = np.percentile(tile, [self.contrast_low_pct, self.contrast_high_pct])
            return stretch_tile(tile, (float(lo), float(hi))), False
        return stretch_tile(tile, vmin_vmax), True

    def set_contrast_range(self, round_id: int, color_nm: float, vmin_vmax: Tuple[float, float]) -> None:
        """
        Use a hand-set ``(vmin, vmax)`` for this round/color (in the space
        tiles are placed in: oriented, FFC-divided if enabled). The next
        :meth:`build_round_mosaic` re-places every cached tile with it,
        without raw reads. Not written to the contrast-range cache.
        """
        key = (round_id, color_nm)
        self._contrast_ranges[key] = (float(vmin_vmax[0]), float(vmin_vmax[1]))
        self._placed_tiles.pop(key, None)
        self._provisional_tiles.pop(key, None)
        self._mosaic_canvases.pop(key, None)

    def get_round_layout(self, round_id: int) -> dict:
        """
        Tile pixel-placement geometry for EVERY FOV *planned* for this round
        (``metadata.rounds[...].fov_files`` covers the full positions-file
        grid, independent of which files actually exist on disk yet),
        computed once and cached -- so a tile never shifts position as more
        FOVs arrive, and matches exactly where
        ``analysis.round.create_mosaic``/``create_mosaic_ffc`` would place
        the same FOV.
        """
        if round_id not in self._round_layouts:
            round_info = self.metadata.rounds[round_id]
            all_fov_ids = sorted(round_info.fov_files)
            positions = {f: self.metadata.fovs[f].position for f in all_fov_ids}
            flip_y = resolve_round_flip_y(round_id, self.config, self.metadata)
            tw, th = self.config.thumbnail_size
            pixel_xs, pixel_ys, canvas_w, canvas_h, _ = layout_tiles(
                all_fov_ids, positions, tw, th, self.config.mosaic_padding, None, flip_y)
            self._round_layouts[round_id] = {
                "pixel_xy": {f: (int(x), int(y)) for f, x, y in zip(all_fov_ids, pixel_xs, pixel_ys)},
                "w": canvas_w, "h": canvas_h,
            }
        return self._round_layouts[round_id]

    def get_canvas(self, round_id: int, color_nm: float) -> np.ndarray:
        key = (round_id, color_nm)
        if key not in self._mosaic_canvases:
            layout = self.get_round_layout(round_id)
            self._mosaic_canvases[key] = np.zeros((layout["h"], layout["w"]), dtype=np.uint8)
            self._placed_tiles[key] = set()
        return self._mosaic_canvases[key]

    def place_tile(self, round_id: int, color_nm: float, fov_id: int, tile: np.ndarray) -> None:
        layout = self.get_round_layout(round_id)
        canvas = self.get_canvas(round_id, color_nm)
        tw, th = self.config.thumbnail_size
        if tile.dtype != np.uint8:
            tile = tile.clip(0, 255).astype(np.uint8)
        if tile.shape[:2] != (th, tw):
            tile = (sk_resize(tile, (th, tw), anti_aliasing=True, preserve_range=True)
                    .clip(0, 255).astype(np.uint8))
        x0, y0 = layout["pixel_xy"][fov_id]
        x1, y1 = min(x0 + tw, canvas.shape[1]), min(y0 + th, canvas.shape[0])
        canvas[y0:y1, x0:x1] = tile[: y1 - y0, : x1 - x0]
        self._placed_tiles[(round_id, color_nm)].add(fov_id)

    # ── FFC / contrast range ─────────────────────────────────────────────────

    def get_or_compute_ffc_field(
        self, color_nm: float, frame_idx: int, available_fov_ids: List[int], series: List[SeriesInfo],
    ) -> Optional[np.ndarray]:
        """
        Returns the field already oriented via ``microscope_orientation`` --
        the cache on disk stays in RAW (un-oriented) pixel space either way,
        since averaging + isotropic Gaussian smoothing + percentile
        normalization + clipping all commute exactly with a fixed
        transpose/flip, so orienting the finished field once here is
        identical to orienting every raw sample frame before computing it,
        just cheaper. Samples come from real exterior FOVs (the outer edge
        of the imaged grid) already imaged in whatever round first needs
        this color's field -- not a fixed reference round, since the
        first-processed round might not yet have all ``ffc_n_fovs`` exterior
        FOVs done. Cached to disk and reused for every round afterward,
        since vignetting is a fixed property of the microscope/channel, not
        of any one round.
        """
        if not self.enable_ffc:
            return None
        if color_nm in self._ffc_fields:
            return self._ffc_fields[color_nm]

        cache_path = self.cache_dir / f"ffc_field_{color_nm:.0f}nm.npz"
        if cache_path.exists():
            field, _ = load_ffc_field(cache_path)
            field = apply_microscope_orientation(field, **self.microscope_orientation)
            self._ffc_fields[color_nm] = field
            print(f"Loaded cached FFC field ({color_nm:.0f} nm): {cache_path}")
            return field

        candidate_ids = sorted(self.exterior_fov_ids & set(available_fov_ids))[:self.ffc_n_fovs]
        if not candidate_ids:
            print(f"  FFC ({color_nm:.0f} nm): no exterior FOVs available yet -- will retry later.")
            return None

        samples = []
        for fov_id in candidate_ids:
            path = first_existing_path(series, fov_id, self.config.image_suffix, stable=True)
            if path is not None:
                samples.append((path, frame_idx))
        if not samples:
            return None

        field, field_meta = compute_ffc_field_for_color(
            samples, frame_width=self.config.frame_width, frame_height=self.config.frame_height)
        save_ffc_field(cache_path, field, field_meta)   # cache stays RAW-space
        field = apply_microscope_orientation(field, **self.microscope_orientation)
        self._ffc_fields[color_nm] = field
        print(f"Computed FFC field ({color_nm:.0f} nm) from {len(samples)} exterior FOV(s): {cache_path}")
        return field

    def get_or_compute_contrast_range(
        self, round_id: int, color_nm: float, frame_idx: int,
        series: List[SeriesInfo], available_fov_ids: List[int],
    ) -> Optional[Tuple[float, float]]:
        """
        ``(vmin, vmax)`` from the pooled histogram of ``contrast_sample_n_fovs``
        random interior FOVs, in the SAME space tiles are placed in (oriented,
        and FFC-divided if enabled) -- returns None if no interior FOV is
        imaged yet (very early in a round), so the caller can fall back to a
        per-tile percentile stretch temporarily rather than caching a
        meaningless range. A single shared range per (round, color) keeps
        every tile visually consistent with its neighbours without needing
        the whole round done first, unlike a single shared whole-canvas
        stretch computed only after the fact.
        """
        key = (round_id, color_nm)
        if key in self._contrast_ranges:
            return self._contrast_ranges[key]

        # Keyed by the percentiles and FFC setting, so changing either
        # computes a new range instead of reusing one made for other settings.
        ffc_tag = "_ffc" if self.enable_ffc else ""
        cache_path = self.cache_dir / (
            f"contrast_range_round{round_id:03d}_{color_nm:.0f}nm"
            f"_p{self.contrast_low_pct:g}-{self.contrast_high_pct:g}{ffc_tag}.npz")
        if cache_path.exists():
            npz = np.load(cache_path)
            vmin_vmax = (float(npz["vmin"]), float(npz["vmax"]))
            self._contrast_ranges[key] = vmin_vmax
            print(f"Loaded cached contrast range (round {round_id}, {color_nm:.0f} nm): "
                  f"vmin={vmin_vmax[0]:.1f}, vmax={vmin_vmax[1]:.1f}")
            return vmin_vmax

        interior_ids = sorted(set(available_fov_ids) - self.exterior_fov_ids)
        if not interior_ids:
            return None

        rng = np.random.default_rng()
        sample_ids = rng.choice(interior_ids, size=min(self.contrast_sample_n_fovs, len(interior_ids)),
                                 replace=False)

        ffc_field = self.get_or_compute_ffc_field(color_nm, frame_idx, available_fov_ids, series) \
            if self.enable_ffc else None
        pooled = []
        for fov_id in sample_ids:
            # stable=True: a file HAL is still writing can't be read yet;
            # skipping it only shrinks this one-time sample.
            path = first_existing_path(series, fov_id, self.config.image_suffix, stable=True)
            if path is None:
                continue
            try:
                frame = read_image_frames(path, [frame_idx],
                                           frame_width=self.config.frame_width,
                                           frame_height=self.config.frame_height)[0]
            except Exception as exc:
                print(f"  round {round_id}, {color_nm:.0f} nm, FOV {fov_id}: "
                      f"contrast-sample read failed ({exc!r}) -- skipping this sample.")
                continue
            frame = apply_microscope_orientation(frame, **self.microscope_orientation)
            if ffc_field is not None:
                frame = apply_ffc(frame, ffc_field)
            pooled.append(frame.ravel())
        if not pooled:
            return None

        pooled_arr = np.concatenate(pooled)
        vmin, vmax = np.percentile(pooled_arr, [self.contrast_low_pct, self.contrast_high_pct])
        vmin_vmax = (float(vmin), float(vmax))
        np.savez_compressed(cache_path, vmin=vmin_vmax[0], vmax=vmin_vmax[1])
        self._contrast_ranges[key] = vmin_vmax
        print(f"Contrast range (round {round_id}, {color_nm:.0f} nm): vmin={vmin_vmax[0]:.1f}, "
              f"vmax={vmin_vmax[1]:.1f} (from {len(sample_ids)} interior FOV(s))")
        return vmin_vmax

    # ── Main build step ──────────────────────────────────────────────────────

    def build_round_mosaic(
        self, round_id: int, color_frames: Dict[float, int], fov_ids: List[int], label,
    ) -> Dict[float, np.ndarray]:
        """
        For each color: bulk-load whatever's already in ``tile_cache_path``
        (fast, no raw reads) with no per-tile redraw, show that accumulated
        state once, then read, orient, resize, cache, correct, stretch and
        place any remaining FOV one at a time with a throttled redraw after
        each. Tiles placed with a per-tile stretch (no shared range yet) are
        re-placed from the cache on a later call, once the range exists.
        So a round that's already mostly processed (e.g. from a prior kernel
        session) shows that state immediately instead of re-crawling through
        already-done FOVs. Returns ``{color_nm: canvas}`` (the same mutable
        arrays :meth:`get_canvas` holds).
        """
        series = self.metadata.series_for_round(round_id)
        last_redraw = last_disk_save = 0.0
        unsaved_tiles = False   # a tile was placed since the last full PNG write

        def maybe_redraw(force: bool = False) -> None:
            nonlocal last_redraw, last_disk_save, unsaved_tiles
            now = time.time()
            if not (force or (now - last_redraw) >= self.live_redraw_min_interval_sec):
                return
            save_full_res = unsaved_tiles and (
                force or (now - last_disk_save) >= self.disk_save_min_interval_sec)
            show_round_mosaic(
                round_id, {c: self.get_canvas(round_id, c) for c in color_frames}, label,
                mosaic_paths={c: self.mosaic_path(round_id, c) for c in color_frames},
                live_preview_max_px=self.live_preview_max_px, save_full_res=save_full_res,
            )
            last_redraw = now
            if save_full_res:
                last_disk_save = now
                unsaved_tiles = False

        for color_nm, frame_idx in color_frames.items():
            key = (round_id, color_nm)
            ffc_field = self.get_or_compute_ffc_field(color_nm, frame_idx, fov_ids, series)
            vmin_vmax = self.get_or_compute_contrast_range(round_id, color_nm, frame_idx, series, fov_ids)
            self.get_canvas(round_id, color_nm)   # creates the placed/provisional sets too
            provisional = self._provisional_tiles.setdefault(key, set())
            if vmin_vmax is not None and provisional:
                self._placed_tiles[key] -= provisional
                provisional.clear()
            placed = self._placed_tiles[key]
            pending = [f for f in fov_ids if f not in placed]

            def place(fov_id: int, tile: np.ndarray) -> None:
                nonlocal unsaved_tiles
                unsaved_tiles = True
                pixels, shared = self.render_tile(tile, color_nm, ffc_field, vmin_vmax)
                self.place_tile(round_id, color_nm, fov_id, pixels)
                if not shared:
                    provisional.add(fov_id)

            still_pending = []
            for fov_id in pending:
                cpath = self.tile_cache_path(round_id, color_nm, fov_id)
                if cpath.exists():
                    place(fov_id, np.load(cpath))
                else:
                    still_pending.append(fov_id)
            if len(still_pending) < len(pending):
                maybe_redraw(force=True)   # show the bulk-loaded state immediately

            for fov_id in still_pending:
                image_path = first_existing_path(series, fov_id, self.config.image_suffix)
                if image_path is None:
                    continue

                if not is_path_stable(image_path):
                    print(f"  round {round_id}, {color_nm:.0f} nm, FOV {fov_id}: "
                          f"file still being written -- will retry next poll.")
                    continue

                thumb_path = self.thumbnail_path_for(image_path, frame_idx)

                # A store can look "stable" between two frame writes and still
                # lack frame_idx (zarr: out-of-bounds; dax: truncated read).
                # Leave the FOV pending and retry next poll instead of crashing.
                try:
                    frame = read_image_frames(
                        image_path, [frame_idx],
                        frame_width=self.config.frame_width, frame_height=self.config.frame_height,
                    )[0]
                except Exception as exc:
                    print(f"  round {round_id}, {color_nm:.0f} nm, FOV {fov_id}: "
                          f"read failed ({exc!r}) -- still being written? will retry next poll.")
                    continue
                time.sleep(self.catchup_read_delay_sec)
                frame = apply_microscope_orientation(frame, **self.microscope_orientation)

                # Plain (non-FFC, per-frame-percentile) thumbnail is always
                # written as the "this FOV is processed" marker --
                # fov_is_processed checks THIS file, kept independent of
                # enable_ffc/contrast range.
                if not thumb_path.exists():
                    create_thumbnail(frame, thumb_path, target_size=self.config.thumbnail_size,
                                     percentile_clip=self.config.thumbnail_percentile_clip)

                tile = resize_tile(frame, self.config.thumbnail_size)
                # Saved under a temporary name and renamed, so a killed run
                # never leaves a partial tile that a later load would trust.
                cpath = self.tile_cache_path(round_id, color_nm, fov_id)
                tmp = cpath.with_name(cpath.stem + ".tmp.npy")
                np.save(tmp, tile)
                os.replace(tmp, cpath)
                place(fov_id, tile)
                maybe_redraw()

        maybe_redraw(force=True)   # always show this cycle's final state, even if throttled
        return {c: self.get_canvas(round_id, c) for c in color_frames}
