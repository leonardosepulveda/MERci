# before_imaging / regular

Pre-experiment notebooks shared by every pipeline **except** `multi_z`
(variable-z-per-FOV, its own sequence -- see `../multi_z/README.md`):
`tumor_epi`, `tumor_epi_2_color`, `tumor_disk`, `tumor_mf_disk`, `lineage_tracing_merfish`,
`lineage_tracing_lineage`.
One notebook set instead of one copy per pipeline -- what used to differ
between them (microscope, imaging recipe, fluidics, codebook/task menu or
fishtank targets) now lives entirely in each pipeline's own
`MERci/data/pipelines/<id>_pipeline.yaml`
(`MERci.acquisition.pipeline_config.load_pipeline_config`).

These notebooks live **three** levels under the repo root
(`MERci/notebooks/before_imaging/regular/`), so they resolve
`MERCI_DIR = Path(os.getcwd()).parent.parent.parent`.

## Choosing a pipeline

Every notebook's second cell sets `PIPELINE_ID` (one of the ids in
`MERci.acquisition.pipeline_export.PIPELINES`) and loads that pipeline's
`pipeline.yaml` into `PIPELINE_CONFIG` -- everything else in the notebook
reads from there. Set the same `PIPELINE_ID` in every notebook for one run.

## Notebook sequence (7 notebooks here + 2 in `after_imaging/`)

| # | Notebook | Backend |
|---|----------|---------|
| 01 | `01_create_hal_config_and_shutters.ipynb` | either |
| 02a | `02a_create_boundary_from_mosaic.ipynb` (optional) | either |
| 02b | `02b_create_positions_from_boundaries.ipynb` | either |
| 02c | `02c_create_focus_test_dave_config.ipynb` | either |
| 02d | `02d_filter_positions_by_tissue_quality.ipynb` (`tumor_disk`) | either |
| 03 | `03_create_round_info.ipynb` | either |
| 04 | `04_create_dave_config.ipynb` | either |
| -- | `after_imaging/create_submit_files/create_experiment_info.ipynb` | either |
| -- | `after_imaging/create_submit_files/create_merlin_files.ipynb` | `analysis_backend: merlin` |
| -- | `after_imaging/create_submit_files/create_fishtank_files.ipynb` | `analysis_backend: fishtank` |

Steps 01-04 are all that's needed before imaging. 02c's focus-test recipe
runs on the microscope before the cells/hybs recipes. In `tumor_disk` it
takes a 405 + blank movie per FOV (`focus_test_frames` in pipeline.yaml),
and 02d then drops FOVs with damaged tissue: it keeps the original list as
`positions_<tag>_all.txt` and writes the kept FOVs to `positions_<tag>.txt`,
so 03, 04 and everything after use them unchanged. The analysis inputs
(`experiment_info.yaml`, then the MERlin data organization + run files, or
fishtank's color usage/decoding strategy + run scripts) live in
`after_imaging/`. They use the same `PIPELINE_ID`/`PIPELINE_CONFIG`. For 14,
run the file matching your pipeline's `analysis_backend`
(`00_select_pipeline.ipynb` exports only the right one once you pick a
pipeline).

## What still isn't pipeline.yaml-driven

`02a_create_boundary_from_mosaic.ipynb`/`02b_create_positions_from_boundaries.ipynb`
are genuinely per-experiment (tissue-segmentation thresholds, boundary/grid
choices) -- they don't read `PIPELINE_CONFIG` and aren't expected to; set
`MICROSCOPE` there to match `PIPELINE_CONFIG.microscope` by hand (see each
notebook's own "Experiment parameters" cell). If `positions/` is empty, they
fall back to a bundled example dataset so the notebook chain can still be
run/tested before any real scan exists.

## History

Consolidated from `tumor/{epi,disk}/` and `lineage_tracing/{merfish,lineage}/`
(4 near-duplicate 7-8-notebook copies), reconciling the real differences that
had grown between them rather than just picking one copy. The most
significant: the old `tumor_epi/07_create_merlin_scripts.ipynb` re-added
`smfish_signal`/`sum_signal`/`export_sum_signals` to the generated MERlin
recipe on top of `pipeline.yaml` already enabling them statically -- a real
duplicate-task bug (MERlin's task-name list has no deduplication), fixed
here by only adding a task dynamically when pipeline.yaml hasn't already
enabled it, while still supplying the per-experiment channel-name override
`pipeline.yaml` can't know ahead of time.
