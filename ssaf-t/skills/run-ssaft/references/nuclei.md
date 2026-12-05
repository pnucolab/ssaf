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

It writes `points['ssaft_nuclei']`: one centroid per nucleus. **Centroids, not outlines** --
`segment_cells` reads polygon centroids from a shapes element or x / y from a points element and
never the outlines, so polygonising a label image of 100k nuclei would be work thrown away.

**They are written in the frame of whatever gave the pixel scale, not of the image.** The segmenter
returns pixels, and attaching the morphology image's own transformation is wrong wherever that
transformation is not the one that reaches the cell-type map. On a Xenium store `spatialdata_io`
gives `morphology_focus` Identity while the transcripts carry `Scale(1/0.2125)`, so pixels went in
as though they were micrometres: 7059 px of tissue declared to be 7059 um, of which a 1500 um map
covered the first 3.6%, and `segment` then stopped with `markers from 'ssaft_nuclei' do not land on
the cell-type map in either frame`. So when a points element gives the scale, the centroids are
multiplied by it and carry THAT element's transformations; with no such element the image is the
lattice and its own transformation is right. The stage logs which frame it chose and reports it as
`frame` in its JSON. Xenium, 2026-12-05: 3.6% of nuclei on the map before, 100.0% after.

### Each segmenter gets its own environment

At `<prefix>/env-<model>`, on the interpreter that model can live on, exchanging a `.npy` image for a
`.npy` label array. Nothing they install can reach the environment the pipeline runs in -- which is
not tidiness: StarDist and Mesmer are TensorFlow, and the pipeline's own stack is a pinned CUDA 13
torch.

| model | interpreter | installed | resolves to | notes |
|---|---|---|---|---|
| `cellpose` | 3.11 | `cellpose>=3.0,<4` | cellpose 3.0.9, torch | **The pin is load-bearing.** Cellpose 4 rewrote the API -- no `model_type`, no `channels` -- and the driver is the 3.x call. Unpinned, `pip install cellpose` gives 4.2.1.1 and the driver breaks. |
| `stardist` | 3.11 | `stardist>=0.9,<0.10`, `tensorflow>=2.16,<2.21`, `csbdeep` | stardist 0.9.2, TF 2.20 | star-convex nuclei; built for CROWDED ones -- the star-convex outline plus NMS separates touching nuclei a box-based detector merges into one |
| `mesmer` | **3.10** | `deepcell>=0.12,<0.13`, `numpy<2` | deepcell 0.12.10, TF **2.8.4** | `deepcell` declares `requires_python <3.11`, so it cannot live in the pipeline's 3.11 environment -- hence the per-model interpreter. **`numpy<2` is load-bearing**: TF 2.8.4 declares only `numpy>=1.20` but its extensions are bound to the numpy 1 ABI, so an unpinned install resolves to numpy 2 and `import deepcell` dies. **Its weights no longer download**, and are taken from the project's own Docker image instead -- see below. |

**Cellpose's size is torch's, not cellpose's.** The PyPI torch wheel for linux x86_64 bundles the
CUDA runtime -- 3.0 GB of `nvidia/` and 995 MB of `triton` out of 5.8 GB -- and `pip install
cellpose` takes it whatever the machine is. A run with no GPU therefore installs torch from
`download.pytorch.org/whl/cpu` instead, into `env-cellpose-cpu`: the same torch 2.15.0, 1.4 GB
instead of 5.8 GB, verified running (2026-12-05). The CPU build gets its own directory so that a
machine which later gains a GPU does not go on quietly using it. StarDist and Mesmer need nothing
equivalent -- the plain `tensorflow` wheel carries no CUDA either way.

**Measure these with `du -sh --apparent-size`, one directory per call.** Plain `du` reports
allocated blocks, and on a compressing filesystem that is about half the real figure -- it is where
an earlier version of this table got 3.8 / 1.1 / 1.3 GB, which is what the directories occupy here
and not what a fresh machine has to find. And `du` de-duplicates hardlinks across everything in one
invocation, so measuring all four at once charges the shared wheels to whichever it walked first
and reports the rest as a fraction of their size.

Measured on one 1024x1024 uint16 Xenium DAPI crop, CPU only, 2026-12-04; sizes re-measured
2026-12-05:

| model | environment | run | nuclei found | median nucleus |
|---|---|---|---|---|
| `cellpose` | 5.8 GB, numpy 2.4.6 + torch 2.15.0; **1.4 GB** on a CPU-only run, torch 2.15.0+cpu | 19 s | 526 | 21.0 um2 |
| `stardist` | 2.4 GB, numpy 2.4.6 + TF 2.20.0, built in 43 s | 39 s | 581 | 22.4 um2 |
| `mesmer` | 2.0 GB, numpy 1 + TF 2.8.4, plus the weights | 19 s | 534 | -- |

Cellpose and StarDist are exercised end to end: both installed, ran, and returned nuclei of a
plausible size for this tissue. **Both fetch their own weights on first use and neither needs an
account** -- Cellpose its 26 MB `nucleitorch_0` into `~/.cellpose/models`, StarDist its 33 MB
`2D_versatile_fluo` into `~/.keras/models`. Neither is "the one that needs no weights"; what
separates them from Mesmer is that Mesmer's download is gone, not that Mesmer has weights and they
do not.

Mesmer also runs, but only because this script works around a broken download. **`pip install
deepcell` alone cannot run Mesmer**, and that is worth knowing before anyone "simplifies" this
code. Neither route the library has to its own weights is open (measured 2026-12-04):

| deepcell | how it fetches `MultiplexSegmentation-9.tar.gz` | result |
|---|---|---|
| <= 0.12.6 | `deepcell-data.s3-us-west-1` directly, no credential | 301 PermanentRedirect to us-west-2, then **403 AccessDenied** -- the bucket went private |
| >= 0.12.7 | POST to `users.deepcell.org/api/getData/` with `DEEPCELL_ACCESS_TOKEN` | **405 Not Allowed** (404 on GET), while the site's homepage serves 200 -- that API is gone |

A DeepCell account does not get past either. What does is the project's OWN way of running Mesmer,
which was never pip: the [deepcell-applications](https://github.com/vanvalenlab/deepcell-applications)
README documents a Docker image, and its Dockerfile caches the weights at build time --

```dockerfile
# Download and cache the model weights
RUN python -c "import deepcell_applications as dca; [v['class']() for v in dca.settings.VALID_APPLICATIONS.values()]"
```

-- so the published image, built while the download still worked, contains them. The archive in it
is **byte-identical** to the one deepcell asks for (md5 `a1dfbce2594f927b9112f23a0a1739e0`,
verified). `segment_nuclei.py` therefore pulls `vanvalenlab/deepcell-applications:latest`, creates
a stopped container, copies that one file into `~/.deepcell/models/`, and removes it. **The image
is never run.** From then on `fetch_data` finds the cache, checks its md5 before it looks for any
credential, and Mesmer runs offline with no token.

Two things follow. **It needs docker**, which Cellpose and StarDist do not, and without docker the
stage stops with that reason. And **the first Mesmer run pulls about 5.5 GB** to obtain a 97 MB
file, because there is no smaller official source; say so before starting it. The weights remain
under DeepCell's non-commercial licence -- nothing is redistributed here, the machine pulls the
vendor's own image.

### What to tell the user before it starts

- **The first run downloads gigabytes** and takes minutes. Say it is installing, not that it is
  working, or it looks hung.
- Mesmer's first run also pulls a 5.5 GB Docker image to get its weights, and needs docker to do
  it. Say both before starting it. Do not suggest a DeepCell account as the fix for anything --
  the token endpoint is dead and an account changes nothing.
- Afterwards the environment is reused, so a second run of the stage is fast.

### Parameters

| `run.json` | which model uses it | meaning |
|---|---|---|
| `segment.nuclei_model` | cellpose, stardist | the pretrained model inside the package. Cellpose: `nuclei` (the default here), `cyto`, `cyto2`, `cyto3`. StarDist: `2D_versatile_fluo` (the default here), `2D_versatile_he`, `2D_paper_dsb2018`. Passed straight through, so anything that package accepts works. |
| `segment.nuclei_diameter_um` | cellpose | the expected nucleus diameter in micrometres, converted to pixels for Cellpose. StarDist does not take one, and Mesmer does not either -- what Mesmer needs is the scale, which it now always gets. |

The pixel scale comes from the **transcripts** element, not the image. On a Xenium store
`spatialdata_io` gives the morphology image an Identity transformation, so reading the scale
off the image yields 1.0 where the truth is 0.2125 um/pixel -- a 4.7x error in everything
derived from it. `nuclei_diameter_um: 8` became `diameter=8` pixels instead of 38, which is
Cellpose looking for nuclei a fifth of their real size. Measured and fixed 2026-12-04.


Ask for either through "Other" on the nuclei question -- they are refinements, not first choices, and
a user who needs them usually says so unprompted ("the nuclei are about 8 microns").

## When it goes wrong

The stage is cheap to re-run and nothing before it is invalidated, so a second attempt with a
corrected diameter or model costs only the stage.

| what you see | what it means | what to do |
|---|---|---|
| `mesmer's model weights are not on this machine and could not be obtained` | the weights come from the official Docker image and that failed -- usually no docker, no network, or no disk. See the Mesmer section above; it is not a setting the user got wrong | install docker and re-run, or drop the archive into `~/.deepcell/models/` by hand. Cellpose or StarDist need neither, and nothing before this stage repeats |
| `<model> installed but cannot be imported` | the packages resolved to a combination whose compiled extensions disagree | report it with the OS and architecture; another segmenter gets the run moving now |
| `could not build a Python 3.10 environment for mesmer` | `uv` cannot fetch that interpreter, usually no network | another segmenter, or a polygon file |
| `installing <model> failed` | no wheel for this platform, or no network. The log is the unit's `logs/nuclei_install.log` | read the log; offer another segmenter or a file |
| `the nucleus segmentation found nothing` | the diameter or the model is wrong for this image, or the image is the wrong one | re-run the stage with `nuclei_diameter_um` or `nuclei_model` set |
| implausibly many nuclei | the same, usually a diameter far too small | the same |
| `markers from ... do not land on the cell-type map` (in `segment`, not here) | the nuclei are in a different frame than declared. Check this stage's `frame` line first: a percentage in the low single digits with a map far smaller than the image means pixels were taken for micrometres | for a supplied file, `segment.nuclei_file_frame`; otherwise `segment.nuclei_frame` (`intrinsic` / `global`) forces how ssaft reads them, but neither helps when the UNITS are wrong rather than the frame |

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
