#!/usr/bin/env python
"""Write a run's quality-control figures, as PNGs under the unit's plots/.

Run it with the Python of the SSAF-T environment (run.json "python"):

    make_plots.py --config RUN_DIR/run.json --unit sample [--what anchors,annotation]
                  [--revision default_annotation] [--column cellman_annotation]

Two figures, each at the point in the run where its inputs first exist:

  anchors.png                      after downsample -- the staining image with the sampled anchors on
                                   it, in red. This is the one figure that catches the mistake that
                                   wastes a whole run: a stain polarity or a mask threshold that put
                                   the anchors in the background. It sits at the top of plots/,
                                   because it is a report on the sampling and has nothing to do with
                                   any annotation -- copying it into every revision would only pile
                                   up the same picture.
  <revision>/annotation.png        after the annotation -- the annotated anchors by cell type.

Every annotation keeps its own directory. ``--revision`` is `run.json` "map.revision", which travels
with "map.column": `default_annotation` for the autonomous run, and one directory per refinement that
actually changed something (`revision_01`, `revision_02`, ...), allocated by
``cellman_interactive.py --finish``. A refinement that changed nothing gets no directory, because
there is nothing new to draw.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout, defined once

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

WHAT = ("anchors", "annotation")


def log(*a):
    print(*a, flush=True)




# --------------------------------------------------------------------------------------- setup
def open_run(cfg, unit, revision):
    import spatialdata as sd
    import ssaft
    udir = mc.udir(cfg, unit)
    an = ssaft.Analysis(ssaft.Dataset(str(udir / "ssaft_store")), ncores=cfg["ncores"])
    sdata = sd.read_zarr(str(udir / "ssaft_sdata.zarr"))
    top = udir / "plots"
    rev = top / revision
    rev.mkdir(parents=True, exist_ok=True)
    return an, sdata, udir, top, rev


def image_key(cfg, sdata):
    img = cfg["image"]
    if img.get("channel") is not None and "ssaft_mask_image" in sdata.images:
        return "ssaft_mask_image"
    key = img.get("key", "auto")
    if key not in (None, "auto") and key in sdata.images:
        return key
    cand = [k for k in sdata.images if not k.startswith("ssaft_")] or list(sdata.images)
    return cand[0] if cand else None


def to_plane(el, intensity: str):
    """A single 2D float plane from an image element, multiscale or not, however many channels or z
    planes. A z-stack is reduced to its maximum over z, which is what a tissue mask reads from.
    (The same helper is in segment_nuclei.py: a tool directory has to stand alone, so within it a
    short helper is copied rather than shared through a module neither script would own.)"""
    import numpy as np
    if hasattr(el, "children") or not hasattr(el, "shape"):          # multiscale DataTree
        node = el["scale0"] if "scale0" in el else el[list(el.keys())[0]]
        names = list(node.data_vars) if hasattr(node, "data_vars") else list(node.keys())
        el = node["image"] if "image" in names else node[names[0]]
    arr = np.asarray(el.data if hasattr(el, "data") else el)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr.max(axis=0) if intensity == "max" else arr.mean(axis=0)
    return np.asarray(arr, dtype="float32")


def annotated_h5ad(udir: Path):
    hits = sorted((udir / "annotation_out").glob("*_annotated.h5ad"))
    return hits[0] if hits else None


# --------------------------------------------------------------------------------------- plots
def fig_anchors(cfg, an, sdata, udir: Path, out: Path):
    """The staining image with the sampled anchors on it.

    Drawn here rather than with plot_image + plot_downsampled_vector. Those are documented to overlay,
    and they do not on a Xenium store: spatialdata_io gives the morphology image an IDENTITY
    transform, so it sits in PIXELS while the anchors are in micrometres, and every anchor piles into
    the top-left corner of the image -- 420k of them inside the first 1500 px of a 7059 px section,
    which looks exactly like a mask that went wrong. The anchors are converted into the image's own
    frame with ssaft's own converter instead.

    The count comes from anchors.h5ad. ``dataset.downsampled_vectors`` is a 3-tuple, so len() of it
    reports 3 anchors however many were sampled.
    """
    import matplotlib
    matplotlib.use("Agg")
    import anndata as ad
    import matplotlib.pyplot as plt
    import numpy as np
    key = image_key(cfg, sdata)
    h5 = udir / "anchors.h5ad"
    if key is None or not h5.exists():
        log(f"no {'image element' if key is None else 'anchors.h5ad'}: skipping anchors.png")
        return None
    adata = ad.read_h5ad(h5, backed="r")
    xy = np.asarray(adata.obsm["spatial"])[:, :2]
    plane = to_plane(sdata.images[key], cfg["image"].get("intensity", "luminance"))
    # frame units per micrometre, from the element the anchors were sampled against
    try:
        sx, sy = an.dataset.extract_spatialdata_scale(sdata)
    except Exception:                                             # noqa: BLE001
        sx = sy = 1.0
        log("could not read the frame scale: drawing the anchors unscaled")

    fig, ax = plt.subplots(figsize=(11, 9.4), dpi=200)
    ax.imshow(plane, cmap="gray", interpolation="nearest",
              vmax=np.percentile(plane, 99.5) if plane.size else None)
    ax.scatter(xy[:, 0] * float(sx), xy[:, 1] * float(sy), s=0.25, c="red", alpha=0.35,
               linewidths=0, rasterized=True)
    ax.set_title(f"{adata.n_obs:,} anchors on {key}", fontsize=11, loc="left")
    ax.set_xlabel(f"{key} pixels   ({float(sx):.4g} px per um)", fontsize=8)
    p = out / "anchors.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    log(f"-> {p}  ({adata.n_obs:,} anchors)")
    return p


def fig_annotation(udir: Path, out: Path, column: str):
    """The annotated anchors by cell type."""
    import anndata as ad
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc
    h5 = annotated_h5ad(udir)
    if h5 is None:
        log("no annotated h5ad yet: skipping annotation.png")
        return None
    adata = ad.read_h5ad(h5)
    col = column if column in adata.obs else (
        "cellman_annotation" if "cellman_annotation" in adata.obs else adata.obs.columns[0])
    if col != column:
        log(f"column {column!r} is not in the h5ad; drawing {col!r}")
    # The anchors are points in micrometres, not spots on a slide, so sc.pl.spatial needs an explicit
    # spot size; one anchor stands for roughly one sampling block.
    sc.pl.spatial(adata, color=col, spot_size=10, show=False,
                  title=f"{col}  ({adata.n_obs:,} anchors, {adata.obs[col].nunique()} labels)")
    p = out / "annotation.png"
    plt.savefig(p, bbox_inches="tight", dpi=200)
    plt.close("all")
    log(f"-> {p}")
    return p



def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unit", default="sample")
    ap.add_argument("--what", default=",".join(WHAT))
    ap.add_argument("--revision", default=None,
                    help="the figure directory under plots/ (default: run.json map.revision)")
    ap.add_argument("--column", default=None,
                    help="the annotation column to draw (default: run.json map.column)")
    a = ap.parse_args()
    want = [w.strip() for w in a.what.split(",") if w.strip()]
    bad = [w for w in want if w not in WHAT]
    if bad:
        raise SystemExit(f"unknown figure(s) {bad}; choose from {', '.join(WHAT)}")

    cfg = json.loads(a.config.read_text())
    revision = a.revision or cfg["map"].get("revision") or "default_annotation"
    column = a.column or cfg["map"].get("column") or "cellman_annotation"
    an, sdata, udir, top, rev = open_run(cfg, a.unit, revision)
    made = {}
    if "anchors" in want:
        # Not an annotation product: it stays at the top of plots/, one copy for the whole run.
        made["anchors"] = str(fig_anchors(cfg, an, sdata, udir, top) or "")
    if "annotation" in want:
        made["annotation"] = str(fig_annotation(udir, rev, column) or "")
    print(json.dumps({"ok": True, "plots_dir": str(top), "revision": revision, "column": column,
                      "revision_dir": str(rev), "made": made}, indent=1))


if __name__ == "__main__":
    main()
