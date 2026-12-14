# Changelog

All notable changes to MERci. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow
[Semantic Versioning](https://semver.org/).

What counts as MERci's public API (a change to it is breaking): signatures of
`src/MERci/` functions/classes that notebooks call, the `pipeline.yaml`
schema, files MERci reads or writes (`round_info.csv`, `positions_*.txt`,
`experiment_info.yaml`, ...), and notebook names/locations plus the
`SAMPLE_DIR` layout they assume. While on `0.x`, a breaking change bumps
MINOR; from `1.0.0` on, it bumps MAJOR.

Each feature/fix branch adds a line under `[Unreleased]`. A release moves
those lines under a new version heading, bumps `version` in
`pyproject.toml`, and tags the merge commit `vX.Y.Z`.

## [Unreleased]

### Added

- `acquisition_qc` MERlin atom (`AcquisitionQC`, MERlin f3fb319): per-frame
  intensity stats and focus-lock record from the raw data, for MakeFigures'
  acquisition figures. Its own first task group. On in `tumor_epi`,
  `tumor_epi_2_color` and `lineage_tracing_merfish`; off in the disk
  pipelines. Resources: MERlin's own estimate (2 GB, 30 min per fov).

- `tumor_epi_2_color` pipeline (MF4): `tumor_epi` with a 2-color
  (750/650) scheme. Its `round_bit_color_map/tumor_epi_2_color.csv` is
  `tumor_mf_disk`'s 13 rounds with 750 in place of 560. Bits 1-16 have
  the colors of BC522's data organization; bits 17-26 are sequential.

- MF4 mosaic-helper configs in `data/configs/hal/mosaic_helper/`
  (`hal-config-mf4-{10x,60x}-mosaic-405.xml`, `shutter-config-mf4-405.xml`),
  modelled on the MF3 ones from MF4's HAL settings. Pixel sizes are MF3's
  (60x 0.1074, 10x 0.6442; same optics), not 0.109/0.645.

- MF4 Kilroy config `kilroy-config-mf4-syringe-direct-and-adaptors-261202.xml`:
  the ST2 261201 protocols (same names and steps) on MF4 valves and pump.
  Every pull is followed by Empty; no pull is over 3 mL. ST2 med/fast run
  at MF4 fast (2 mL/min). Strip uses the Strip line, Nuclear Stain Hyb 22;
  Hyb 23/24 protocols and test protocols are left out. MERci now picks it
  for MF4 instead of the 261201 one.

- MF4 laser-power entry in `power_by_microscope.yaml` (same values as MF3),
  so pipelines with `microscope: MF4` load.

- MF4 Kilroy config `kilroy-config-mf4-syringe-adaptors-261201.xml`, from
  a colleague's working MERFISH4 protocol (2026-11-23). Its per-hyb readout
  hyb and image buffer are split into one `Hybridize Readouts` protocol, so
  Dave recipes resolve as before. MF4 has 22 hyb ports (was 24, with
  undefined valves for 23/24). The 260617 config also referenced undefined
  valves and is no longer picked.
  It also adds `Flow N mL slow` pump commands (0.5 mL/min, beside the
  normal 1.0 and `fast` 2.0). The adaptor round now follows ST2's
  timing, with 2 washes instead of 3: hyb and readout hyb 3 mL slow / 1200 s,
  washes 2x 2 mL / 300 s, image buffer 3 mL slow / 720 s (an `Empty` after
  each pull), then `Set Hyb 1` for pressure release, as on ST2. This
  departs from the colleague's tested protocol.

- ST2 Kilroy config `...-261124.xml`, as run for LT081 lineage (plain
  adaptor and readout hybs now 3 mL slow / 1200 s, washes 3x 2 mL / 300 s).
  ST2 Kilroy config `...-261201.xml`: 261124 with the readout round's image
  buffer as one 3 mL slow / 720 s pull (was 2x 2 mL / 360 s). MERci now
  picks it for ST2.

- 02b `TISSUE_PATH_MODE` parameter (`"legacy"` default, or `"union"`: one
  shared grid and snake over all of a tissue's boundaries). Its plots now
  draw a union boundary (MultiPolygon) instead of failing on `.exterior`.

- ST2 Kilroy config `...-261112.xml` (adds "HC" adaptor-hyb/readout
  protocols and `Cleave Adaptors Test`). Dave protocol resolution now picks
  the plain name when a step has suffixed variants; pipeline.yaml
  `fluidics.kilroy_variant: HC` opts into the HC ones.

- `tumor_mf_disk` pipeline (ST2): tumor MERFISH only, no antibody rounds.
  C3 library on lineage_tracing_merfish's 13-round 650/560 layout (bits
  17-26 sequential). Cells round 405 at z 0.25-25 um (0.25 um step), hyb
  rounds z 1-25 um (1 um step), beads 488 at z 0, focus test 2 frames at
  z 10 um.

- `day` column (Day 1, Day 2, ...: calendar day each block starts on) in
  the Dave timing tables of 04_create_dave_config and dave_timing_accuracy,
  via `dave.experiment_day`, to plan which buffers to prepare each day.

- Beads at several z: `bead_z` in a pipeline.yaml round recipe (and
  `get_frame_table`) may be a list with one z per `bead_seq` entry, e.g.
  `bead_seq: [488, 488, 488]`, `bead_z: [-0.5, 0, 0.5]`, for ST2's focal
  plane tilted against the coverslip. A scalar (default 0) behaves as
  before. MERlin still reads one fiducial frame (the 488 one at z = 0).
- `end_z` in a pipeline.yaml round recipe (and `get_frame_table`): the z of
  the `end_seq` frames, one value or one per entry, so several bead z no
  longer move the end sequence. Default: `bead_z` (its first value for a
  list). Shipped pipelines set `end_z: 0`.
- Frame tables get a `segment` column (`bead`/`data`/`return`/`end`). HAL
  `<z_offsets>` uses it: bead, z-return and end frames one per line, data
  frames one line per z. Older frame tables keep the old layout.
- Colour (z-stack) frames are found from `segment` (`data_frame_mask`), not
  by `z` not in `bead_z`, so data frames may sit at a bead z. Used by
  `get_color_frame_indices`, `get_all_color_frame_indices`, the
  view_intensity_stats plots, `bead_frame_indices` (now also works with
  several bead z) and MERlin's `fiducialFrame` (middle 488 bead frame).
  Older frame tables keep the z rule.

- `load_microscope_orientation(..., objective=None)`: selects the
  objective's microscope-parameters YAML (e.g. ST2 `"40X"`). Omitted, it
  uses the scope's default objective as before.

### Changed

- MF4 60X pixel size 0.109 -> 0.1074 um/px (MERlin `MERFISH4.yaml`):
  same optics as MF3, so MF3's ruler-slide value. Neighbouring-tile steps
  of an MF4 sample measured 0.1075-0.1077.
- **Breaking**: the `plot_performance` atom is removed (MERlin removed
  `PlotPerformance` in f3fb319; its `MakeFigures` task, added by MERlin
  itself, draws those plots). Removed from both recipes, every pipeline's
  task menu, `_TASK_GROUPS` and `_CROSS_REFS`. A `pipeline.yaml` or recipe
  that still lists it builds with a warning, and the atom is dropped.
- Cluster-resource template: `PlotPerformance` and
  `CellPoseSegmentSAMFigures` removed (no such rules any more).
  `MakeFigures` 8 GB / 6 h added (LT066, 1138 fovs, all figures: 4 h 03
  min, 3.3 GB; 2 GB requests ran out of memory).
- ST2 40X pixel size 0.1463 -> 0.1488 um/px (MERlin `STORM2_40X.yaml`,
  both ST2 HAL configs' 40x objective): rescaled from the current 60X
  value, 0.0893 x 5/3. Still a placeholder until measured.
- `during_imaging/round_mosaics`: `MAX_RUNTIME_MIN` (minutes, 7 days) is
  now `MAX_RUNTIME_DAYS`, default `None` (no time limit). New
  `MAX_KERNEL_MEMORY_GB` (8): the loop stops when the kernel's memory
  (`live_round_mosaic.kernel_memory_gb`) is above it. Idle polls draw the
  mosaic once and then only update the status text. `psutil` is now a
  declared dependency.
- MF4 HAL template `hal-config-mf4.xml` is now a full MF4 HAL save (the
  colleague's 3-colour settings, `<mirao>` AO section removed): focus-lock
  `buffer_length` 5, camera `flip_vertical`/`transpose` on, mosaic and
  focus-scan sections.

- MERlin template: `optimize_iteration.yaml` now writes `area_threshold: 3`
  (was 4), matching `decode.yaml`'s `minimum_area: 3`. Since MERlin 6ed6f4e
  both mean "spots of N px or more".

- `before_imaging/regular/` notebooks renamed
  `02_create_boundary_from_mosaic` -> `02a_...` and
  `02_create_positions_from_boundaries` -> `02b_...`. Their cache and figures
  folder names are unchanged.
- Breaking: the progressive z return no longer adds a blank frame at the
  end z; it stops one `return_step` above it. Rounds have one frame fewer
  (e.g. `blkf6_...` becomes `blkf5_...`). For the old settling frame, put a
  blank first in `end_seq` (`end_seq: [.nan, 488]`, `end_z: [0, 0]`).
- fishtank microscope file for MFX 60X (`mfx_60x.yaml`: transpose +
  flip_horizontal, 0.0893 µm/px), checked on LT056_sample_04 overlaps.
  fishtank flips .tif movies before transposing, so these flags are not
  MERlin's MFX flags but give the same pixels.
- fishtank scripts: detect-spots takes `on_the_fly` and `max_drift`;
  detect-spots, cellpose and mosaic take `microscope` (a settings YAML that
  overrides the image XML; `--scale_factor` is then left out). ST2 60X YAML
  shipped in `data/configs/fishtank/microscope/`. `create_fishtank_files`
  sets them (on-the-fly, max_drift 300, 64gb first pass). Default output
  unchanged.

### Fixed

- Live round mosaic (`during_imaging/round_mosaics`): memory leak that
  took down an acquisition on 2026-12-06 (kernel at 105 GB after 6.85
  days). `show_round_mosaic` created a figure per redraw, which left 4-5 MB
  behind per call in a Jupyter kernel. It now keeps one figure per number
  of colors and updates it.
- `LiveRoundMosaicBuilder.build_round_mosaic` rewrote the full-size PNGs on
  every call, also when no tile was placed (every poll while a movie is
  being written). They are now rewritten only after a new tile.
- Tissue-quality mask (`tissue_quality.norm_features.normalize`, notebook
  02d): empty FOVs of an acquisition with a dark frame-edge strip
  (BC562_sample_04) read ~97% tissue, so the haze came out 0. Otsu's
  threshold and the background median now use interior pixels only
  (`EDGE` = 25 binned px), and a FOV whose two Otsu classes differ by less
  than `MIN_CLASS_RATIO` = 1.5 gets no tissue. Damaged % changes for some
  FOVs (BC562: 149 of 1338 by more than 10 points); the model is not
  retrained.
- MF4 frames are oriented with transpose + flip_vertical (was transpose +
  flip_horizontal, 180 deg off); round mosaic tiles now line up.
- MF4 frames are oriented with transpose + flip_horizontal again
  (2026-12-09, after the acquisition PC was replaced on 2026-12-07): the
  overlap correlation of neighbouring FOVs was 0.47 against 0.18 for
  transpose + flip_vertical. Why it changed is not known (possibly the
  stage direction). MF4 data taken before 2026-12-07 may need the old
  setting (transpose + flip_vertical). Confirmed 2026-12-13 by template
  matching of neighbouring DAPI tiles (6 X + 6 Y pairs) of a sample
  acquired after the PC replacement.
- Focus-test HAL config (notebook 01, regular and multi_z) had one frame
  too few after the z return stopped adding a blank at the end z: tumor_disk
  got a 1-frame movie for its 2-frame focus test. The blanks are now
  explicit: one 405 frame plus blanks up to `focus_test_frames`.
- create_positions_from_boundaries (regular 02, multi_z 03): the FOV-over-
  mosaic check runs whenever a `.msc` mosaic is in `data/mosaic10x/`, for
  manual boundaries too, not only for `from_mosaic` ones.
- ST2 HAL templates (main and 10x/40x/60x mosaic helpers):
  `bright_field_bypass` is `False` (confocal); `True` sent light around the
  spinning disk.
- fishtank cellpose scripts default to `--model cpsam` instead of `nuclei`,
  which cellpose 4 does not have (it fell back to `cpsam`, so results don't
  change; the script now says what runs).
- fishtank cellpose scripts pass `--anisotropy` (full-resolution z step /
  pixel size, from each acquisition's DAPI frame table; new
  `cellpose_anisotropy`). Without it 3D cellpose treated z like xy (LT066:
  5.6 at full resolution, 1.4 after fishtank's /4 downsample).
- Cluster-resource template: `CellPoseEvalSAM` asks for 2 CPUs (`cpus: 2`,
  needs MERlin fc012d8), so reading the next fov overlaps the GPU eval.
- Cluster-resource template: `Decode`, `SmfishSignal`, `SumSignal`,
  `CleanCellBoundaries`, `RefineCellDatabases`, `AdaptiveFilterBarcodes`,
  `GenerateMosaicTile` and every `OptimizeNN` rule no longer pin `mem`/`time`
  (commented out), so MERlin's data-based estimates (MERlin 207196a) apply.
- Cluster-resource template: `CellPoseSegmentSAMFigures` 32 GB / 6 h ->
  4 GB with the default 3 h, `CombineCleanedBoundaries` 32 GB -> 8 GB
  (measured max 2.2 GB / 100 min and 2.6 GB on LT066/BC553 runs).
- ST2 40X pixel size 0.1317 -> 0.1463 um/px (MERlin `STORM2_40X.yaml`,
  both ST2 HAL configs). 0.1317 assumed a 60/40 ratio; the Olympus 60X and
  Nikon 40X (f = 3.0 / 5.0 mm) give 5/3. Still a placeholder until measured.
- Cluster-resource template: `CellPoseSegmentSAMDone` renamed to
  `CellPoseSegmentSAMFigures` (32 GB, 6 h), for MERlin's per-task
  `<Task>Figures` rule (since replaced by one `MakeFigures` rule; the
  entry is removed, see above).
- Cluster-resource template: `ExportBarcodes` 100 GB -> 32 GB with a 4 h
  limit, `CombineCleanedBoundaries` 100 GB -> 32 GB (MERlin now streams
  ExportBarcodes per fov and fixed CombineCleanedBoundaries' quadratic loops).
- `build_merlin_analysis_parameters` raises if `generate_mosaic` uses FFC
  (`use_ffc`, on by default) but `create_ffc` is not in the task list. That
  config used to fail only at MERlin run time.
- `notebooks/monitor/merlin_progress.py` is executable, so it runs
  directly via its shebang (was `Permission denied`).

### Added

- `MERci.analysis.tissue_quality` (BC561's tissue-quality model):
  P(damaged) of 103 µm DAPI windows, a FOV's damaged %, a 51 µm removal map
  and per-nucleus flags; image-only or v2 + nuclei. Fit at first use from
  `data/tissue_quality/training_windows.parquet` and cached. New
  dependencies: scikit-learn, joblib.
- `before_imaging/regular/02d_filter_positions_by_tissue_quality`: drops
  FOVs with damaged tissue (focus-test DAPI) before the full acquisition;
  the original positions are kept as `positions_<tag>_all.txt`.
- create_merlin_files sets `create_ffc`'s `dark_frame_indices` to the
  blank frames of the movie MERlin's CreateFfc reads its dark frame from
  (`merlin_config.ffc_dark_frame_indices`). Left out when there are none.
- Two-task CellPose (MERlin 3323ebc): new `cellpose_eval_sam` atom
  (`CellPoseEvalSAM`, batched on `gpu_requeue`, full GPU cards only) whose
  cellpose parameters come from `cellpose_segment_sam` (`parameters_from`);
  with it, `CellPoseSegmentSAM` gets `eval_task` and runs on a CPU. On in
  `default_with_segmentation` and the tumor_epi/tumor_disk/
  lineage_tracing_merfish menus. Set `cellpose_eval_sam: false` for the
  one-task form; `create_cluster_resource_allocation(cellpose_eval=False)`
  then puts the GPU back on `CellPoseSegmentSAM`.
- Dave recipes wrap every loop in `<log><loop> start</log>` /
  `<log><loop> end</log>` (a patched Dave writes each as a small file in the
  current folder; an unpatched one ignores the tag). Each round's
  `<change_directory>` now comes before the fluidics that precedes it, so
  those logs land in that round's folder. The round-info comments of
  `annotate_dave_with_round_info` head that whole block.
- `CHANGELOG.md` and versioning via git tags (`vX.Y.Z`).

### Changed

- The focus-lock test recipe moved from notebook 04 to a new
  `02c_create_focus_test_dave_config`, so it can run before 02d filters
  the positions; its movie length comes from pipeline.yaml's
  `focus_test_frames` (tumor_disk: 2, a 405 + blank movie). 04 builds the
  cells and hybs recipes only.
- **Breaking:** `LiveRoundMosaicBuilder` caches tiles as float32 `.npy`
  (oriented and resized, before FFC and the contrast stretch) instead of
  stretched `.png`, so a round re-renders with another contrast range or FFC
  setting without raw reads (LT066: 9 s vs 88 s for 30 FOVs). Old `.png`
  tiles are ignored and rebuilt. The contrast-range cache name now includes
  the percentiles and FFC setting. New `set_contrast_range` for a hand-set
  range; `stretch_to_uint8` now resizes before stretching (split into
  `resize_tile` + `stretch_tile`).
- `export_barcodes` atom sets `format: parquet` explicitly (MERlin's new
  default since af9e800: `ExportBarcodes/barcodes.parquet` instead of
  `barcodes.csv`). Override with `format: csv` for the old file.
- CLAUDE.md: when updating an experiment's clone, a task menu is not a
  carried-over parameter (keep the current default, list differences).
- **Breaking:** `create_snakemake_parameters` writes MERlin's `-k` file as
  `parameters_{SHORT_NAME}.yaml` (was `.json`), with a comment above `nodes`
  recording the Slurm launch-delay measurement behind its value. Needs a
  MERlin with YAML `-k` support (MERlin commit 43986a9).
- `create_snakemake_parameters` default `nodes` lowered 1000 -> 150, to cap
  per-run concurrent jobs (Slurm step-launch delays timed out short jobs).

## [0.1.0] - 2026-10-02

First tagged version: a baseline snapshot of `master`, not a curated
release. Earlier history is in `git log`.
