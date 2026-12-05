# Stages

What each stage does, what it writes, how long it takes, and what to do when it fails. The code is
`scripts/run_stage.py`; what a parameter means is in the SSAF-T documentation, whose pages are listed
in `scripts/platform_defaults.json` under `docs`.

Which stages a run has is decided once, by `make_config.py`, and recorded as `run.json` "stages". It
depends on the platform and the dimension, on whether the user turned tiling or segmentation off, and
on where the nuclei come from.

| stage | platforms | reads | writes, in the unit's directory | typical time |
|---|---|---|---|---|
| `load` | all | the raw dataset, via `spatialdata_io` | `ssaft_sdata.zarr` | minutes (CosMx: one store per FOV) |
| `zstack` | transcript, 3D | the z-stack files | `images['ssaft_zstack']` in the store | minutes, and the disk the run estimate allows for |
| `tile` | Xenium 3D, or wherever the user asked | `ssaft_sdata.zarr` | `crops/r*_c*.zarr` | minutes |
| `panel_vf` | Visium HD, Stereo-seq | the store's bins and image, plus the knowledge graph's markers | `panel.txt`, `ssaft_store/vf_normalized`, `ssaft_store/vf_norm` | 10-60 min |
| `downsample` | all | `ssaft_sdata.zarr` or `crops/`, plus the stored field on a count platform | `ssaft_store/`, `anchors.h5ad`, `plots/anchors.png` | minutes to an hour in 3D |
| `cluster` | all | `anchors.h5ad` | `<species>_<organ>_cls.h5ad` | minutes |
| `annotate` | all | the cls h5ad | `annotation_out/` -- written by the CeLLMan caller, not by this stage | 30 min to hours |
| `map` | all | the store, the annotated h5ad, `celltype_markers.yaml` | `ssaft_store/celltype_maps` and its score volume | 10 min to hours in 3D |
| `filter` | all | the store | `ssaft_store/filtered_celltype_maps`, `labels['ssaft_celltype_map']`, `images['ssaft_celltype_map_rgb']` | seconds to minutes |
| `nuclei` | where `segment.nuclei_source` names a segmenter | the morphology image | `points['ssaft_nuclei']` -- one centroid per nucleus | minutes, plus a one-off install |
| `segment` | all, where chosen | the store and the nuclei | `shapes['ssaft_cell_boundaries_2d']` (and the 3D pair), `tables['ssaft_cells']`, `ssaft_cells.h5ad` | minutes |

## Where a unit's files are

A **unit** is one section. Almost every run has exactly one, so **the unit's directory is the run
directory itself** -- `RUN/ssaft_sdata.zarr`, `RUN/plots/`, `RUN/annotation_out/`.

CosMx is the exception: `load` makes one unit per FOV, named by the data, so those go in
`RUN/units/<fov>/` to keep FOV names away from `run.json`, `state.json` and `cellman/`.

Which of the two a run uses is settled once, by `make_config.py`, and recorded as `run.json`
`units_dir`. Nothing infers it, and `make_config.udir(cfg, unit)` is the only code that reads it --
a run started before this layout existed keeps `units/sample/`, and resuming it still works.

The run directory's own bookkeeping sits beside the unit's files:

| | |
|---|---|
| `inspect.json` | what `inspect_dataset.py` measured about the dataset |
| `answers.json` | only what the user chose; everything else keeps its platform default |
| `run.json` | the answers merged over the defaults -- what every script reads |
| `state.json` | per unit and stage: running / done / failed, timings, log path |
| `cellman/` | the annotation caller: `prompt.md`, `caller.jsonl`, `caller.pid` while it runs, and `questions/` + `answers/`, the relay |
| `.state.lock` | `state.json` is written by several processes at once |

One more lock sits **outside** the run directory, in its parent: `.heavy_stage.lock` keeps two runs
of a batch off the GPU at the same time.

## One store, named as the notebooks name it

Everything a run produces lives in **one** SpatialData store per unit, `ssaft_sdata.zarr`, beside one
SSAF-T store directory, `ssaft_store/`. These are the names the published notebooks use, so a
tutorial applies to a run's output unchanged.

Two consequences for `run_stage.py`:

- `spatialdata` will not overwrite an element inside the store it was read from. Writing one back is
  `delete_element_from_disk` and then `write_element`, in that order, and only for the elements the
  stage actually added.
- `map_celltypes` puts its anchor table in the SpatialData in memory. **It is not written to disk.**
  The anchors already exist as `anchors.h5ad` and inside `ssaft_store/`, and a second copy in the
  store is only something to keep consistent.

`map.column` names which annotation is mapped, and `filter`, `nuclei` and `segment` all follow the
map, so changing it re-runs that leg and nothing earlier.

`run_stage.py` asserts `run.json` "ssaft_requires" against the installed `ssaft` version before the
first stage. A version that moved under the skill is found here, at startup, rather than by the user
somewhere in the middle of a six-hour map.

## The 3D z-stack is written, not read lazily

`zstack` materialises the morphology planes into `images['ssaft_zstack']`. It has to, because the two
stages after it read the **store**: `tile` slices the store's image elements, and a tiled 3D
downsample reads its image out of the crops. A lazy element over the ome.tif reaches neither.

`downsample` is then given **`image_key='ssaft_zstack'`**. The parameter is `image_key`, not `images`
-- `downsample_vector` in ssaft 0.1.0 has no `images` parameter and translates nothing to it, whatever
the 3D example in its own documentation shows. The verified 3D notebook passes `image_key`, and so
does this.

## Platform notes

- **Count platforms** (Visium HD, Stereo-seq): the `spatialdata_io` SpatialData is used as read.
  SSAF-T converts it to a micrometre lattice in memory and writes its results back into the reader's
  own coordinate system (`<dataset_id>` for Visium HD, `global` for Stereo-seq).
- **MERSCOPE 3D**: `load` multiplies the transcripts' plane index by `load.z_plane_um` (1.5 um).
  `global_z` is a plane number, not a depth.
- **CosMx**: `load` splits the slide into one unit per FOV (`units/fov<N>/`) -- transcripts converted
  to micrometres with `load.px_um`, the composite image, and the vendor cell centroids as
  segmentation seeds. Every later stage runs per FOV, and one caller session annotates all of them in
  parallel.
- **`image.channel` set**: `load` adds `images['ssaft_mask_image']`, that channel alone, and the
  tissue mask is built from it.
- **3D segmentation** seeds on `segment.seed_rule`. On a single-plane map all three rules cut
  identically, which is why the question is only asked for a 3D run.
- **Where the nuclei come from** is one answer, `segment.nuclei_source`, and `segment.enabled`,
  `segment.nuclei` and the presence of the `nuclei` stage all follow from it: `vendor` (Xenium,
  Stereo-seq, CosMx ship them), `cellpose` / `stardist` / `mesmer` (segment them -- Visium HD and
  MERSCOPE ship none), `file` (the user has polygons), `none` (stop at the map).
- **A segmenter gets its own environment**, `<prefix>/env-<model>`, on the interpreter that model can
  live on -- Mesmer's `deepcell` declares `requires_python <3.11` and so cannot share the pipeline's.
  They exchange a .npy image for a .npy label array and cannot reach the pipeline's own interpreter.
  The pins, the parameters and the failure modes are in [nuclei.md](nuclei.md); read that rather than
  guessing at an install.
- **Only centroids are used.** `segment_cells` reads polygon centroids from a shapes element, or
  x / y from a points element, and never the outlines, so the `nuclei` stage writes centroids only.
- **`segment.exclude_celltypes`** leaves a type whole rather than cutting it: the watershed assumes
  one nucleus to one cell, which a syncytium breaks. An excluded type is labelled by connected
  component instead, so each contiguous body is one object, `obs['segmented']` is False for it and
  `obs['n_nuclei']` says how many nuclei fell inside. Excluding one type cannot move a voxel of
  another, because each type floods only within its own mask.

## Figures

`make_plots.py` writes them into the unit's `plots/`, and `downsample` and `filter` call it
themselves, with the revision and column the run is currently on. **A figure is a report on a stage, never part of it**: if one fails the stage is still
done, and the log says so.

Everything that depends on the annotation lives under a revision directory --
`plots/default_annotation/` for the autonomous run, and `plots/revision_NN/` for each refinement that
actually changed the labels (`cellman_interactive.py --finish` allocates them, and allocates nothing
for a refinement that changed nothing). `map.revision` in `run.json` says which one the pipeline is
drawing into, and travels with `map.column`.

- `anchors.png` -- at the TOP of `plots/`, not inside a revision: it reports on the sampling, which
  no annotation can change. The staining image with the anchors on it, in red. Read this one first on any
  result that looks wrong: anchors in the background, from a reversed stain polarity or a mask
  threshold that was too high, waste the whole run and are obvious here and nowhere else.
- `annotation.png` -- the annotated anchors by cell type. The skill asks for it once the annotation
  finishes, since `annotate` is not run by `run_stage.py`.

A cell type's markers come from `annotation_out/celltype_markers.yaml`, which is a **tree**: an
entry holds its marker tiers (`defining` / `required` / `supporting`, list-valued) and its child cell
types (dict-valued) side by side. A type's markers are its own tiers plus **every ancestor's**,
deduplicated -- `T cell` inherits `Ptprc` from `leukocyte` through a `lymphocyte` node that declares
none of its own. An entry may be empty, which is a leaf with no markers that still inherits.

Panel 2 is not the same quantity on both regimes, and its caption says which it is: on count
platforms it is the stored `vf_normalized` summed over the marker columns, the field itself; on
transcript platforms, which keep no field, it is the marker transcripts' own smoothed density.

## After segment

The run is finished and its result is one store. What to hand the user:

- the store's full path, `RUN/ssaft_sdata.zarr` (CosMx: `RUN/units/<fov>/`), and what is in it;
- `plots/`, with the newest revision named;
- the viewer, <https://ssaf.pnucolab.com/T/viewer> -- stating that the public instance is a
  **catalog**: it serves the published datasets by id and takes no path from the browser, so it
  shows what finished results look like but cannot open this store. Opening a local store needs the
  viewer backend run against it, which is not part of this skill.

## Failures

Read `status.py` -> `failed[].error` and `log_tail` first.

| symptom | cause | what to do |
|---|---|---|
| `FileExistsError ... ssaft_sdata.zarr exists`, or `crops/ ... has tiles` | an earlier attempt of this stage left output behind | if this run wrote it -- `state.json` shows the stage failed or died -- tell the user and remove it, then re-run the stage. If it predates the run, ask. |
| `no anchors were sampled`, or `no anchor survived on any of the N planes` | the stain polarity is wrong, the mask threshold is too high, or (3D) the z-stack planes sit outside the transcripts' z range | ask about `image.revert_image` and `downsample.otsu_mult`, which already defaults to 0.6, a mask wider than Otsu computes; for 3D check `zstack.z_step`, and on MERSCOPE `load.z_plane_um`. Widening it further is not free: it admits background, and the anchors it adds there dilute the real ones. |
| `CUDA out of memory` | the GPU is too small for the chunk, or another lane holds it | re-run on another device if one is free. Clustering already falls back to a chunked covariance PCA and then to the CPU; say which happened. |
| the stage `died` with no traceback | killed -- the host ran out of memory, or the session was closed | tell the user, re-run the stage. If it dies again, ask whether to tile (transcript platforms). |
| `rapids_singlecell unavailable` in the cluster log | the GPU stack is absent | not an error: clustering ran on the CPU. Mention it. |
| `markers from ... do not land on the cell-type map` (segment) | the nuclei file is in a different frame than declared | ask for the right frame (`segment.nuclei_frame`: `image` or `um`) or an offset (`segment.nuclei_offset_px` -- an ENACT crop origin, for instance) |
| `no nuclei for <platform>` | `segment.nuclei_source` is `vendor` on a platform that ships none | re-answer it: a segmenter, a polygon file, or `none` |
| the nucleus segmentation found nothing, or implausibly many | the diameter or the model is wrong for this image | re-run the `nuclei` stage alone with `segment.nuclei_diameter_um` or `segment.nuclei_model` corrected; nothing before it is invalidated |
| installing a segmenter failed | no `uv`, or no wheel for this platform | the log is the unit's `logs/nuclei_install.log`; offer a polygon file instead |
| `no annotated h5ad` (map) | the annotation has not finished, or it failed | check `status.py` -> `annotation` |
| the caller ended with no outputs (`fix annotate`) | the CeLLMan run stopped: a hard-stop input check, no module for the tissue, a tool permission | show `caller_result` and the end of `cellman/caller.jsonl`. Relaunch only once the cause is fixed. |
| `ssaft X does not satisfy run.json ssaft_requires` | the environment moved under the skill | `bootstrap.py` to update it, then re-run the stage |
| `ModuleNotFoundError` for `ssaft` or `spatialdata_io` | the wrong interpreter | `bootstrap.py --check --json`; fix `python` in `run.json` |
| `AttributeError` / `TypeError` raised **inside** scanpy, scipy, sklearn, numpy or numba -- e.g. `'csr_array' object has no attribute 'getnnz'` in `sc.pp.neighbors` | the environment drifted from the verified lock. A CPU-only install resolves freely, so it can land on versions nobody has run together | **repair it and re-run the stage, without asking**: `python3 $BOOTSTRAP --repair`, then re-run. It puts only the drifted packages back to the lock and takes seconds. Tell the user which packages moved and that you fixed it. |

### When a stage dies inside a library, suspect the environment first

This is the one failure class where the obvious reading is wrong, and it has misled two separate
sessions already. The traceback names the package that *raised* -- scanpy -- and the versions of
scanpy and scipy in such a report will match `requirements-lock.txt`, because most packages do. It
is tempting to conclude that the lock itself is broken. It is not: the packages that matter are the
ones that **differ**, and a traceback cannot show you those.

Do not diagnose by checking two packages by hand. `bootstrap.py --check` compares every CPU-able
lock pin against what is installed and prints the ones that drifted; that list is the diagnosis.
`--repair` then fixes exactly those. Neither is "installing packages by hand" -- both are the
installer doing its job, which is what the rule in SKILL.md exists to route you to.

## What a change invalidates

Changing a value re-runs its stage and everything after it; the stages before it are kept.

| changed | re-run from |
|---|---|
| species, organ | `panel_vf` on a count platform, `annotate` on a transcript platform |
| dimension, z-stack, z spacing, tiling | `load` (MERSCOPE z, CosMx), else `zstack` / `tile` |
| image, stain polarity, anchors, mask threshold, bandwidth | `panel_vf` on a count platform (bandwidth, panel), else `downsample` |
| clustering | `cluster`, and then the annotation again |
| reference, disease, replicates | `annotate` |
| **the annotation refined in the interactive phase** | `map`, with `map.column` set to `cellman_free_annotation`. The refinement writes a second column and leaves `cellman_annotation` intact, so nothing before `map` is invalidated and both annotations stay in the h5ad. |
| `map.column`, `map.revision` | `map` |
| `norm_f`, `show_unknown`, `min_p`, `hsm_f` | `filter` -- seconds |
| `nuclei_source`, `nuclei_file` | `nuclei` when it names a segmenter, else `segment` |
| `nuclei_model`, `nuclei_diameter_um` | `nuclei` |
| `seed_rule`, `exclude_celltypes`, `max_area_um2`, `max_volume_um3`, `min_area_um2`, `simplify`, `nuclei_frame` | `segment` |

Before re-running `downsample` or anything earlier on a unit that is already annotated, the
annotation and everything after it no longer match the anchors. Tell the user the annotation will be
run again, and what that costs, before starting.
