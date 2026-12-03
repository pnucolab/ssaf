# Nuclei

`segment` is a watershed **seeded by nuclei**, so a run cannot cut cells without them. Where they
come from is one answer, `segment.nuclei_source`, and `segment.enabled`, `segment.nuclei` and whether
the `nuclei` stage exists all follow from it.

| `nuclei_source` | what happens | platforms it is the default for |
|---|---|---|
| `vendor` | the nuclei the platform already ships are used | Xenium (`nucleus_boundaries`), Stereo-seq (`cells_polygons`), CosMx (`cell_centroids`) |
| `cellpose` / `stardist` / `mesmer` | `segment_nuclei.py` installs that segmenter and runs it on the morphology image | Visium HD, MERSCOPE -- neither ships nuclei |
| `file` | polygons the user segmented elsewhere | -- |
| `none` | stop at the cell-type map | -- |

**All three segmenters are supported, on every platform.** `vendor` being the default on Xenium does
not mean the Xenium nuclei have to be used -- a user who wants Cellpose on a Xenium morphology image
gets it. Equally, a user on Visium HD may prefer StarDist to the default Cellpose. Take whichever
they name.

**Baysor is not one of them, and cannot be made into one.** It segments cells directly from
transcripts and produces no nuclei, so there is nothing for the watershed to seed on. If a user asks
for it, say that plainly rather than substituting something.

## Running one

The `nuclei` stage appears in `run.json` "stages", before `segment`, and `run_stage.py` runs it like
any other -- its own log, its own state, re-runnable on its own. Underneath it is:

```bash
segment_nuclei.py --config RUN/run.json --unit U [--model M] [--labels-npy FILE]
```

It writes `points['ssaft_nuclei']`: one centroid per nucleus, in the morphology image's pixel frame
with that image's transformation attached. **Centroids, not outlines** -- `segment_cells` reads
polygon centroids from a shapes element or x / y from a points element and never the outlines, so
polygonising a label image of 100k nuclei would be work thrown away.

### Each segmenter gets its own environment

At `<prefix>/env-<model>`, on the interpreter that model can live on, exchanging a `.npy` image for a
`.npy` label array. Nothing they install can reach the environment the pipeline runs in -- which is
not tidiness: StarDist and Mesmer are TensorFlow, and the pipeline's own stack is a pinned CUDA 13
torch.

| model | interpreter | installed | resolves to | notes |
|---|---|---|---|---|
| `cellpose` | 3.11 | `cellpose>=3.0,<4` | cellpose 3.0.9, torch | **The pin is load-bearing.** Cellpose 4 rewrote the API -- no `model_type`, no `channels` -- and the driver is the 3.x call. Unpinned, `pip install cellpose` gives 4.2.1.1 and the driver breaks. |
| `stardist` | 3.11 | `stardist>=0.9,<0.10`, `tensorflow>=2.16,<2.21`, `csbdeep` | stardist 0.9.2, TF 2.20 | star-convex nuclei; strong on round, well-separated ones |
| `mesmer` | **3.10** | `deepcell>=0.12,<0.13` | deepcell 0.12.3, TF **2.8.4** | `deepcell` declares `requires_python <3.11`, so it cannot live in the pipeline's 3.11 environment -- hence the per-model interpreter. TF 2.8 is old enough that it will most likely run on CPU; say so before starting. It also downloads model weights on first use. |

All three resolve; that much is verified. Running them is not -- say so if a user asks whether this
path has been exercised.

### What to tell the user before it starts

- **The first run downloads gigabytes** and takes minutes. Say it is installing, not that it is
  working, or it looks hung.
- Mesmer fetches model weights on first use as well, and will probably use the CPU.
- Afterwards the environment is reused, so a second run of the stage is fast.

### Parameters

| `run.json` | which model uses it | meaning |
|---|---|---|
| `segment.nuclei_model` | cellpose, stardist | the pretrained model inside the package. Cellpose: `nuclei` (the default here), `cyto`, `cyto2`, `cyto3`. StarDist: `2D_versatile_fluo` (the default here), `2D_versatile_he`, `2D_paper_dsb2018`. Passed straight through, so anything that package accepts works. |
| `segment.nuclei_diameter_um` | cellpose, mesmer | the expected nucleus diameter in micrometres. Cellpose is given it in pixels, converted using the image's own scale; Mesmer is given the scale itself as `image_mpp`. StarDist does not take one. |

Ask for either through "Other" on the nuclei question -- they are refinements, not first choices, and
a user who needs them usually says so unprompted ("the nuclei are about 8 microns").

## When it goes wrong

The stage is cheap to re-run and nothing before it is invalidated, so a second attempt with a
corrected diameter or model costs only the stage.

| what you see | what it means | what to do |
|---|---|---|
| `could not build a Python 3.10 environment for mesmer` | `uv` cannot fetch that interpreter, usually no network | another segmenter, or a polygon file |
| `installing <model> failed` | no wheel for this platform, or no network. The log is `units/<unit>/logs/nuclei_install.log` | read the log; offer another segmenter or a file |
| `the nucleus segmentation found nothing` | the diameter or the model is wrong for this image, or the image is the wrong one | re-run the stage with `nuclei_diameter_um` or `nuclei_model` set |
| implausibly many nuclei | the same, usually a diameter far too small | the same |
| `markers from ... do not land on the cell-type map` (in `segment`, not here) | the nuclei are in a different frame than declared | `segment.nuclei_file_frame` for a supplied file, or `segment.nuclei_frame` (`intrinsic` / `global`) to force how ssaft reads them |

## Checking the result before segmenting

The nuclei must fall on the map. An offset of a few tens of micrometres -- a crop origin not added
back, a transposed axis -- assigns every nucleus to a neighbouring cell type, and the segmentation
will finish and be wrong. The count the stage reports is the first check: a number far from what the
tissue could hold means the diameter was wrong. The second is the overlay, which `plots/anchors.png`
already shows for the anchors on the same image.

## Two names that are not the same thing

- **`segment.nuclei_file_frame`** (`image` / `um`) is this skill's: which element's transformation to
  copy onto a polygon file the user supplied.
- **`segment.nuclei_frame`** (`intrinsic` / `global` / null) is ssaft's, passed through to
  `segment_cells` to force the frame the nuclei are read in. Null lets it pick the one that lands on
  the map, which is right almost always; one of the project's own runs needed `intrinsic`.

They were one key once, which made the second unreachable.
