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

        # 1. this cell type alone, in its own colour.
        # colors= is a colour PER CELL TYPE, indexed by the type's id -- not a list matching
        # centroid_indices. Passing the one colour gives IndexError on colors[i] for every type but
        # the first. Left unset it uses the store's own palette, which is this type's own colour
        # anyway, so there is nothing to pass.
        plt.sca(axes[0])
        try:
            an.dataset.plot_celltypes_map(centroid_indices=[i], background="white",
                                          save_to_spatialdata=False)
        except Exception as e:                                   # noqa: BLE001
            axes[0].text(0.5, 0.5, f"map unavailable\n{type(e).__name__}: {e}"[:200],
                         ha="center", va="center", wrap=True)
        axes[0].set_title(f"{name}", fontsize=12, loc="left", color=colour)

        # 2. the marker genes' field
        grid, caption = marker_field(cfg, an, sdata, genes)
        if grid is None:
            axes[1].text(0.5, 0.5, caption, ha="center", va="center", wrap=True)
        else:
            axes[1].imshow(grid, cmap="magma", origin="upper",
                           vmax=np.percentile(grid[grid > 0], 99) if (grid > 0).any() else None)
        axes[1].set_title(f"marker field -- {len(genes)} marker{'' if len(genes) == 1 else 's'}",
                          fontsize=12, loc="left")
        axes[1].set_xlabel(caption, fontsize=8)

        # 3. those markers across every cell type, drawn here rather than with sc.pl.matrixplot:
        # matrixplot builds its OWN figure, so with show=False it never lands in this panel -- the
        # third panel simply came out missing. Mean per (marker, cell type), z-scored along each
        # marker so a row says where that marker is high, not how abundant it is.
        present = [g for g in genes if adata is not None and g in adata.var_names]
        if adata is None or not present:
            axes[2].text(0.5, 0.5, "no annotated anchors carry these markers",
                         ha="center", va="center")
        else:
            import scipy.sparse as _sp
            lab = adata.obs[col].astype(str).to_numpy()
            types = sorted(set(lab))
            sub = adata[:, present].X
            sub = sub.toarray() if _sp.issparse(sub) else np.asarray(sub)
            M = np.vstack([sub[lab == t].mean(axis=0) for t in types]).T     # markers x types
            Z = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
            im = axes[2].imshow(Z, cmap="viridis", aspect="auto")
            axes[2].set_xticks(range(len(types)))
            axes[2].set_xticklabels(types, rotation=45, ha="right", fontsize=7)
            axes[2].set_yticks(range(len(present)))
            axes[2].set_yticklabels(present, fontsize=7)
            for k, t in enumerate(types):                      # mark this cell type's own column
                if t == str(name):
                    axes[2].add_patch(plt.Rectangle((k - .5, -.5), 1, len(present),
                                                    fill=False, ec=colour, lw=2.5))
            fig.colorbar(im, ax=axes[2], fraction=0.035, pad=0.02).set_label(
                "z across cell types", fontsize=7)
        axes[2].set_title("markers across every cell type", fontsize=12, loc="left")
        for ax in fig.axes:
            ax.tick_params(labelsize=8)
        # Centred, not pinned to x=0.01: on a 21-inch-wide figure a left-pinned suptitle lands in
        # the far corner, visually detached from the panels it describes.
        fig.suptitle(f"{name} -- " + " | ".join(genes[:14]) + (" ..." if len(genes) > 14 else ""),
                     fontsize=10)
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
        made["anchors"] = str(fig_anchors(cfg, an, sdata, udir, top) or "")
    if "annotation" in want:
        made["annotation"] = str(fig_annotation(udir, rev, column) or "")
    if "celltypes" in want:
        made["celltypes"] = fig_celltypes(cfg, an, sdata, udir, rev, column, a.only)
    print(json.dumps({"ok": True, "plots_dir": str(top), "revision": revision, "column": column,
                      "revision_dir": str(rev), "made": made}, indent=1))


if __name__ == "__main__":
    main()
