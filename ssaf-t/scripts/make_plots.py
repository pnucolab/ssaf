#!/usr/bin/env python
"""Write a run's quality-control figures, as PNGs under units/<unit>/plots/.

Run it with the Python of the SSAF-T environment (run.json "python"):

    make_plots.py --config RUN_DIR/run.json --unit sample [--what anchors,annotation,celltypes]
                  [--revision default_annotation] [--column cellman_annotation]
    make_plots.py --config RUN_DIR/run.json --unit sample --what celltypes --only "hepatoblast"

Three figures, each at the point in the run where its inputs first exist:

  anchors.png                      after downsample -- the staining image with the sampled anchors on
                                   it, in red. This is the one figure that catches the mistake that
                                   wastes a whole run: a stain polarity or a mask threshold that put
                                   the anchors in the background. It sits at the top of plots/,
                                   because it is a report on the sampling and has nothing to do with
                                   any annotation -- copying it into every revision would only pile
                                   up the same picture.
  <revision>/annotation.png        after the annotation -- the annotated anchors by cell type.
  <revision>/celltype/*.png        after filter -- one wide figure per cell type, three panels:
                    1. that cell type alone on the map, in its own colour
                    2. the vector field of its marker genes
                    3. those markers' expression across every cell type

Every annotation keeps its own directory. ``--revision`` is `run.json` "map.revision", which travels
with "map.column": `default_annotation` for the autonomous run, and one directory per refinement that
actually changed something (`revision_01`, `revision_02`, ...), allocated by
``cellman_interactive.py --finish``. A refinement that changed nothing gets no directory, because
there is nothing new to draw.

Markers come from the annotation's own `celltype_markers.yaml`, which is a TREE: a cell type's entry
holds its marker tiers (defining / required / supporting) and its child cell types side by side, told
apart by the value being a list or a dict. A cell type's markers are therefore its own tiers UNION
every ancestor's, deduplicated -- `embryonic hepatocyte` is scored on its own markers plus
`hepatoblast`'s plus `epithelial cell`'s. A cell type may also have no body at all, which is a leaf
with no markers of its own; it still inherits.

Panel 2 differs by platform, and the caption says which was drawn:
  count platforms      the stored vf_normalized, summed over the marker columns -- the field itself
  transcript platforms the marker transcripts' own smoothed density, because those platforms never
                       store a field: it is computed chunk by chunk inside map and consumed as it
                       goes. The two are not the same quantity and should not be read as one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

TIERS = ("defining", "required", "supporting")
WHAT = ("anchors", "annotation", "celltypes")


def log(*a):
    print(*a, flush=True)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") or "unnamed"


# ------------------------------------------------------------------------------------- markers
def collect_markers(node, inherited=()) -> dict[str, list[str]]:
    """Every cell type in the tree -> its markers, its ancestors' included, in order and unique.

    `node` maps cell-type name -> body. A body's list-valued keys are that cell type's own marker
    tiers; every other key is a child cell type. A body may be None (a leaf that declares no markers
    of its own), which still inherits everything above it.
    """
    out: dict[str, list[str]] = {}
    for name, body in (node or {}).items():
        if name in TIERS:
            continue                               # a tier of the parent, already taken by the caller
        body = body or {}
        own = [g for t in TIERS for g in (body.get(t) or [])]
        chain = tuple(inherited) + tuple(own)
        out[name] = list(dict.fromkeys(chain))     # dedup, ancestors first
        out.update(collect_markers({k: v for k, v in body.items() if k not in TIERS}, chain))
    return out


# --------------------------------------------------------------------------------------- setup
def open_run(cfg, unit, revision):
    import spatialdata as sd
    import ssaft
    udir = Path(cfg["run_dir"]) / "units" / unit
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


def annotated_h5ad(udir: Path):
    hits = sorted((udir / "annotation_out").glob("*_annotated.h5ad"))
    return hits[0] if hits else None


# --------------------------------------------------------------------------------------- plots
def fig_anchors(cfg, an, sdata, out: Path):
    """The staining image with the sampled anchors on it. plot_image then plot_downsampled_vector in
    the same axes is the documented idiom: both draw in micrometre coordinates with the same inverted
    y extent, so they overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    key = image_key(cfg, sdata)
    if key is None:
        log("no image element: skipping anchors.png")
        return None
    fig, ax = plt.subplots(figsize=(11, 9), dpi=200)
    an.dataset.plot_image(sdata, image_key=key, cmap="gray")
    an.dataset.plot_downsampled_vector(c="red", s=0.3, alpha=0.45)
    n = len(an.dataset.downsampled_vectors)
    ax.set_title(f"{n:,} anchors on {key}", fontsize=11, loc="left")
    p = out / "anchors.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    log(f"-> {p}  ({n:,} anchors)")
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


def marker_field(cfg, an, sdata, genes):
    """Panel 2's raster, and a caption saying what it actually is."""
    import numpy as np
    store_genes = [str(g) for g in (an.dataset.zarr_group["genes"][:] if "genes" in
                                    an.dataset.zarr_group else [])]
    hit = [g for g in genes if g in store_genes]
    if cfg["regime"] == "count" and hit:
        idx = [store_genes.index(g) for g in hit]
        vf = an.dataset.vf_normalized
        arr = np.asarray(vf[..., idx]).sum(axis=-1)
        while arr.ndim > 2:
            arr = arr.max(axis=0)
        return arr, f"stored vector field, {len(hit)} of {len(genes)} markers on the panel"

    # Transcript platforms store no field -- it is built chunk by chunk inside map and consumed as it
    # is produced -- so the honest stand-in is the markers' own smoothed transcript density.
    from scipy import ndimage
    pts = None
    for k in sdata.points:
        cols = list(sdata.points[k].columns)
        if "feature_name" in cols and "x" in cols:
            pts = sdata.points[k]
            break
    if pts is None:
        return None, "no transcripts and no stored field"
    df = pts[["x", "y", "feature_name"]]
    df = df[df["feature_name"].astype(str).isin(list(genes))].compute()
    if len(df) == 0:
        return None, f"none of the {len(genes)} markers is in the panel"
    sd_um = float(cfg["downsample"].get("sampling_distance") or 1.0)
    bw = float(cfg["downsample"].get("bandwidth") or 2.5)
    x0, y0 = df["x"].min(), df["y"].min()
    w = max(int((df["x"].max() - x0) / sd_um) + 1, 2)
    h = max(int((df["y"].max() - y0) / sd_um) + 1, 2)
    grid = np.zeros((h, w), dtype="float32")
    np.add.at(grid, (((df["y"] - y0) / sd_um).astype(int).to_numpy(),
                     ((df["x"] - x0) / sd_um).astype(int).to_numpy()), 1.0)
    grid = ndimage.gaussian_filter(grid, bw / sd_um)
    return grid, (f"marker transcript density ({len(df):,} transcripts, gaussian {bw:g} um) -- "
                  f"not the stored field, which transcript platforms do not keep")


def fig_celltypes(cfg, an, sdata, udir: Path, out: Path, column: str, only=None):
    import matplotlib
    matplotlib.use("Agg")
    import anndata as ad
    import matplotlib.pyplot as plt
    import numpy as np
    import scanpy as sc
    import yaml

    ymlp = udir / "annotation_out" / "celltype_markers.yaml"
    if not ymlp.exists():
        log(f"no {ymlp}: skipping the per-cell-type figures")
        return []
    markers = collect_markers(yaml.safe_load(ymlp.read_text()))
    names, colors = an.dataset.celltype_names_colors()
    if not names:
        log("the store carries no cell-type names yet (run map and filter first)")
        return []
    h5 = annotated_h5ad(udir)
    adata = ad.read_h5ad(h5) if h5 else None
    col = column if (adata is not None and column in adata.obs) else "cellman_annotation"

    (out / "celltype").mkdir(parents=True, exist_ok=True)
    written = []
    for i, name in enumerate(names):
        if only and str(name) != only:
            continue
        genes = markers.get(str(name), [])
        fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), dpi=180)
        colour = colors[i] if colors is not None and i < len(colors) else "#d62728"

        # 1. this cell type alone, in its own colour
        plt.sca(axes[0])
        try:
            an.dataset.plot_celltypes_map(centroid_indices=[i], colors=[colour],
                                          background="white", save_to_spatialdata=False)
        except Exception as e:                                   # noqa: BLE001
            axes[0].text(0.5, 0.5, f"map unavailable\n{type(e).__name__}", ha="center")
        axes[0].set_title(f"{name}", fontsize=12, loc="left", color=colour)

        # 2. the marker genes' field
        grid, caption = marker_field(cfg, an, sdata, genes)
        if grid is None:
            axes[1].text(0.5, 0.5, caption, ha="center", va="center", wrap=True)
        else:
            axes[1].imshow(grid, cmap="magma", origin="upper",
                           vmax=np.percentile(grid[grid > 0], 99) if (grid > 0).any() else None)
        axes[1].set_title(f"marker field -- {len(genes)} markers", fontsize=12, loc="left")
        axes[1].set_xlabel(caption, fontsize=8)

        # 3. those markers across every cell type
        plt.sca(axes[2])
        present = [g for g in genes if adata is not None and g in adata.var_names]
        if adata is None or not present:
            axes[2].text(0.5, 0.5, "no annotated anchors carry these markers",
                         ha="center", va="center")
        else:
            axes[2].remove()                   # matrixplot draws its own axes grid
            sc.pl.matrixplot(adata, present, groupby=col, standard_scale="var",
                             cmap="viridis", show=False, swap_axes=True,
                             title=f"{name}: markers across cell types")
        for ax in fig.axes:
            ax.tick_params(labelsize=8)
        fig.suptitle(" | ".join(genes[:14]) + (" ..." if len(genes) > 14 else ""),
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p = out / "celltype" / f"{slug(name)}.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close("all")
        written.append(str(p))
        log(f"-> {p}  ({len(genes)} markers)")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unit", default="sample")
    ap.add_argument("--what", default=",".join(WHAT))
    ap.add_argument("--only", default=None, help="one cell type, for --what celltypes")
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
        made["anchors"] = str(fig_anchors(cfg, an, sdata, top) or "")
    if "annotation" in want:
        made["annotation"] = str(fig_annotation(udir, rev, column) or "")
    if "celltypes" in want:
        made["celltypes"] = fig_celltypes(cfg, an, sdata, udir, rev, column, a.only)
    print(json.dumps({"ok": True, "plots_dir": str(top), "revision": revision, "column": column,
                      "revision_dir": str(rev), "made": made}, indent=1))


if __name__ == "__main__":
    main()
