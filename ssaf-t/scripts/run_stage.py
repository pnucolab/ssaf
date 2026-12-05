#!/usr/bin/env python
"""Run SSAF-T pipeline stages from a run.json, one stage after another.

Run it with the Python of the SSAF-T environment (run.json "python"):

    run_stage.py --config RUN_DIR/run.json --stages load,downsample,cluster [--units sample]
    run_stage.py --config RUN_DIR/run.json --next            # every stage up to the next boundary
    run_stage.py --config RUN_DIR/run.json --plan            # print the ordered stage list and status

Stages: load zstack tile panel_vf downsample cluster | annotate (not run here: launch_cellman.py) |
map filter nuclei segment.  'nuclei' is present only when segment.nuclei_source names a nucleus
segmenter, which is the case where the platform ships no nuclei of its own.

Every stage of every unit writes:
  RUN_DIR/state.json              status per unit and stage (running / done / failed), timings,
                                  a short summary, the log path
  <unit dir>/logs/<stage>.log     the stage's stdout/stderr (this process tees into it)

A unit is one independent analysis. Every platform but CosMx has exactly one, 'sample', and its
files sit in RUN_DIR itself; CosMx has one unit per field of view and puts each in
RUN_DIR/units/fov<N>/. make_config.udir() decides which, from run.json "units_dir". Per unit:
  ssaft_sdata.zarr   the SpatialData (inputs + every SSAF-T element written back)
  crops/             tiles (when tiling)
  ssaft_store/       the SSAF-T zarr store
  anchors.h5ad       downsampled anchors
  <species>_<organ>_cls.h5ad   clustered anchors = the CeLLMan input
  annotation_out/    CeLLMan output
  ssaft_cells.h5ad   segmented cells

Exit code: 0 all requested stages done, 1 a stage failed (state.json + log say which and why).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout is defined there, once

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")   # large numpy allocations can stall for minutes otherwise

ORDER = ["load", "zstack", "tile", "panel_vf", "downsample", "cluster", "annotate", "map", "filter",
         "nuclei", "segment"]
BOUNDARY = "annotate"


# ----------------------------------------------------------------------------------------------- state
class Run:
    def __init__(self, cfg_path: Path):
        self.cfg_path = cfg_path.resolve()
        self.cfg = json.loads(self.cfg_path.read_text())
        self.dir = Path(self.cfg["run_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"

    # state.json is shared with status.py and launch_cellman.py; lock around every read-modify-write
    @contextlib.contextmanager
    def _locked_state(self):
        lock = open(self.dir / ".state.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"units": {}}
            yield st
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st, indent=1))
            tmp.replace(self.state_path)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def state(self) -> dict:
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {"units": {}}

    def units(self) -> list[str]:
        st = self.state()
        if st.get("unit_list"):
            return st["unit_list"]
        return ["sample"] if self.cfg["platform"] != "cosmx" else []

    def set_units(self, units):
        with self._locked_state() as st:
            st["unit_list"] = list(units)

    def mark(self, unit, stage, **kw):
        with self._locked_state() as st:
            rec = st["units"].setdefault(unit, {}).setdefault(stage, {})
            rec.update(kw)

    def stage_units(self, stage) -> list[str]:
        """CosMx loads once for the whole slide and creates one unit per FOV; that load is unit '*'."""
        if self.cfg["platform"] == "cosmx" and stage == "load":
            return ["*"]
        return self.units()

    def udir(self, unit) -> Path:
        d = self.dir if unit == "*" else mc.udir(self.cfg, unit)
        (d / "logs").mkdir(parents=True, exist_ok=True)
        return d

    # One SpatialData store per unit, and one SSAF-T store beside it, named as the published
    # notebooks name them so that a tutorial applies to a run's output unchanged. The names appear
    # here and nowhere else.
    def sdata(self, unit) -> Path:
        return self.udir(unit) / "ssaft_sdata.zarr"

    def store(self, unit) -> Path:
        return self.udir(unit) / "ssaft_store"

    def cls_path(self, unit) -> Path:
        self.udir(unit)                     # the directory and its logs/ exist from here on
        return mc.cls_h5ad(self.cfg, unit)


class Tee:
    def __init__(self, path):
        self.fh = open(path, "a", buffering=1)
        self.out = sys.__stdout__

    def write(self, s):
        self.fh.write(s)
        self.out.write(s)

    def flush(self):
        self.fh.flush()
        self.out.flush()


def log(*a):
    print(f"[{_dt.datetime.now():%H:%M:%S}]", *a, flush=True)


# ------------------------------------------------------------------------------------------- helpers
def scale0(el):
    """Full-resolution DataArray of an image/labels element (single-scale DataArray or multiscale DataTree)."""
    if hasattr(el, "children") or not hasattr(el, "shape"):
        keys = list(el.keys())
        node = el["scale0"] if "scale0" in keys else el[keys[0]]
        names = list(node.data_vars) if hasattr(node, "data_vars") else list(node.keys())
        return node["image"] if "image" in names else node[names[0]]
    return el


def read_sdata(path):
    import spatialdata as sd
    return sd.read_zarr(str(path))


def persist(sdata, keys):
    """Write elements the analysis added to the in-memory SpatialData back into its zarr."""
    on_disk = set()
    try:
        on_disk = set(sdata.elements_paths_on_disk())
    except Exception:  # noqa: BLE001
        pass
    for k in keys:
        present = any(k in getattr(sdata, kind) for kind in ("images", "labels", "points", "shapes", "tables"))
        if not present:
            continue
        with contextlib.suppress(Exception):
            if any(p.endswith("/" + k) for p in on_disk) or k in on_disk:
                sdata.delete_element_from_disk(k)
        try:
            sdata.write_element(k, overwrite=True)
        except TypeError:
            sdata.write_element(k)
        log(f"wrote element {k!r} to {sdata.path}")


def analysis(run, unit):
    import ssaft
    return ssaft.Analysis(ssaft.Dataset(str(run.store(unit))), ncores=run.cfg["ncores"], verbose=True)


def device(run):
    # a batch lane can pin its own GPU without rewriting run.json
    return os.environ.get("SSAFT_GPU_DEVICE") or run.cfg.get("gpu_device") or None


def transcripts_key(sdata, platform):
    pts = list(sdata.points)
    if "transcripts" in pts:
        return "transcripts"
    cand = [k for k in pts if k.endswith("_transcripts")] or pts
    if not cand:
        raise ValueError("no transcripts points element in the SpatialData")
    return cand[0]


def image_key_2d(run, sdata):
    img = run.cfg["image"]
    key = img.get("key", "auto")
    if img.get("channel") is not None:
        return "ssaft_mask_image"
    if key and key != "auto":
        if key not in sdata.images:
            raise KeyError(f"image {key!r} not in {sorted(sdata.images)}")
        return key
    plat = run.cfg["platform"]
    if plat == "merscope":
        z = run.cfg["load"].get("z_layers", 3)
        z = z[0] if isinstance(z, list) else z
        hit = [k for k in sdata.images if k.endswith(f"_z{z}")]
        if hit:
            return hit[0]
    cands = [k for k in sdata.images if not k.startswith("ssaft_")]
    if not cands:
        raise KeyError("no image element")
    return cands[0]


# ---------------------------------------------------------------------------------------------- stages
def st_load(run, unit):
    import spatialdata_io
    cfg, p = run.cfg, Path(run.cfg["dataset_path"])
    plat, L = cfg["platform"], cfg["load"]
    out = run.sdata(unit)
    if plat == "cosmx":
        # whole slide as one sample (default); load.per_fov=true keeps the old one-unit-per-FOV layout
        return load_cosmx(run) if L.get("per_fov") else load_cosmx_slide(run)
    if out.exists():
        # load is not recorded as done (or it would not run): this zarr is the partial output of an
        # interrupted attempt of this same run, so it is rebuilt
        import shutil
        log(f"removing partial output of an interrupted load: {out}")
        shutil.rmtree(out)
    if plat == "xenium":
        # only what the pipeline reads: transcripts, morphology_focus, nucleus boundaries (segmentation
        # seeds) and the cell table; the label rasters, the MIP, cell outlines and aligned images
        # would roughly double the zarr copy
        sdata = spatialdata_io.xenium(str(p), cells_boundaries=False, cells_labels=False, nucleus_labels=False,
                                      cells_as_circles=False, morphology_mip=False, aligned_images=False)
    elif plat == "merscope":
        sdata = merscope_load(p, L, z_um=float(L.get("z_plane_um", 1.5)) if cfg["dimension"] == 3 else None)
    elif plat == "visiumhd":
        kw = {}
        if L.get("fullres_image_file"):
            kw["fullres_image_file"] = L["fullres_image_file"]
        sdata = spatialdata_io.visium_hd(str(p), bin_size=int(L.get("bin_size", 2)), load_all_images=True,
                                         load_segmentations_only=False, **kw)
    elif plat == "stereoseq":
        sdata = spatialdata_io.stereoseq(str(p), dataset_id=L.get("dataset_id"), read_square_bin=True)
    else:
        raise ValueError(plat)
    log("elements", {k: sorted(getattr(sdata, k)) for k in ("images", "labels", "points", "shapes", "tables")})
    sdata.write(str(out))
    sdata = read_sdata(out)
    add_mask_image(run, sdata)
    return {"zarr": str(out), "images": sorted(sdata.images), "points": sorted(sdata.points),
            "shapes": sorted(sdata.shapes), "tables": sorted(sdata.tables)}


def merscope_load(p: Path, L: dict, z_um: float | None = None):
    """spatialdata_io.merscope without its mosaic images, plus only the stain(s) in load.stains at
    load.z_layers. The reader otherwise stacks every stain of the plane (each ~21 GB on a full
    section) into one element, which the zarr copy would duplicate.

    The transcripts are read here, not by the reader: its dask read_csv of detected_transcripts.csv
    (tens of GB) with every column, and the full compute that the z conversion needs, took ~35 min and
    >200 GB. A multithreaded pyarrow read of the columns the pipeline uses (x, y, z, gene) is minutes.
    z_um: um per z plane (3D); global_z is a plane index. None keeps the plane index."""
    import spatialdata_io
    from spatialdata_io.readers.merscope import _get_channel_names, _get_reader
    z = L.get("z_layers", 3)
    z = z[0] if isinstance(z, list) else int(z)
    sdata = spatialdata_io.merscope(str(p), z_layers=z, mosaic_images=False, cells_boundaries=False,
                                    transcripts=False)
    have = _get_channel_names(p / "images")
    want = [s for s in (L.get("stains") or ["DAPI"]) if s in have]
    if not want:
        raise ValueError(f"none of the stains {L.get('stains') or ['DAPI']} in {p / 'images'}; available: {sorted(have)}")
    dsid = f"{p.parent.name}_{p.name}"                    # the reader's dataset_id
    sdata.points[f"{dsid}_transcripts"] = merscope_points(p, z_um)
    sdata.images[f"{dsid}_z{z}"] = _get_reader(None)(p / "images", want, z,
                                                     {"chunks": (1, 4096, 4096), "scale_factors": [2, 2, 2, 2]})
    log(f"mosaic image: stains {want} at z{z} (of {sorted(have)})")
    return sdata


def merscope_points(p: Path, z_um: float | None):
    import dask.dataframe as dd
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.csv as pacsv
    from spatialdata.models import PointsModel
    from spatialdata.transformations import Affine
    t0 = time.time()
    tbl = pacsv.read_csv(p / "detected_transcripts.csv",
                         read_options=pacsv.ReadOptions(use_threads=True, block_size=1 << 26),
                         convert_options=pacsv.ConvertOptions(
                             include_columns=["global_x", "global_y", "global_z", "gene"],
                             column_types={"global_x": pa.float64(), "global_y": pa.float64(),
                                           "global_z": pa.float64(), "gene": pa.dictionary(pa.int32(), pa.string())}))
    df = pd.DataFrame({"x": tbl.column("global_x").to_numpy(), "y": tbl.column("global_y").to_numpy(),
                       "z": tbl.column("global_z").to_numpy(),
                       "gene": tbl.column("gene").combine_chunks().to_pandas()})
    del tbl
    if z_um is not None:
        df["z"] *= z_um
    df["gene"] = df["gene"].cat.remove_unused_categories()
    m2p = Affine(np.genfromtxt(p / "images" / "micron_to_mosaic_pixel_transform.csv"),
                 input_axes=("x", "y"), output_axes=("x", "y"))
    ddf = dd.from_pandas(df, npartitions=max(1, len(df) // 5_000_000))
    pts = PointsModel.parse(ddf, coordinates={"x": "x", "y": "y", "z": "z"}, feature_key="gene",
                            transformations={"global": m2p})
    log(f"transcripts: {len(df):,} read with pyarrow in {time.time() - t0:.0f}s"
        + (f"; z plane index x {z_um} -> um" if z_um is not None else ""))
    return pts


def merscope_z_to_um(sdata, z_plane_um):
    from spatialdata.models import PointsModel
    from spatialdata.transformations import get_transformation
    key = transcripts_key(sdata, "merscope")
    pts = sdata.points[key]
    df = pts.compute().reset_index(drop=True)
    df["z"] = df["z"].astype("float64") * z_plane_um
    fk = pts.attrs.get("spatialdata_attrs", {}).get("feature_key", "gene")
    sdata.points[key] = PointsModel.parse(df, coordinates={"x": "x", "y": "y", "z": "z"}, feature_key=fk,
                                          transformations=dict(get_transformation(pts, get_all=True)))
    log(f"points[{key!r}].z: plane index x {z_plane_um} -> um")


def add_mask_image(run, sdata):
    """image.channel set: a single-channel copy of that channel becomes the tissue-mask image."""
    ch = run.cfg["image"].get("channel")
    if ch is None:
        return
    from spatialdata.models import Image2DModel
    from spatialdata.transformations import get_transformation
    src_key = run.cfg["image"].get("key")
    if not src_key or src_key == "auto":
        src_key = [k for k in sdata.images if not k.startswith("ssaft_")][0]
    el = sdata.images[src_key]
    node = scale0(el)
    names = [str(c) for c in node.coords["c"].values] if "c" in node.coords else []
    idx = names.index(ch) if isinstance(ch, str) and ch in names else int(ch)
    sdata.images["ssaft_mask_image"] = Image2DModel.parse(
        node.data[idx:idx + 1], dims=("c", "y", "x"), transformations=dict(get_transformation(el, get_all=True)),
        scale_factors=[2, 2, 2])
    persist(sdata, ["ssaft_mask_image"])


def cosmx_px_um(path: Path, L: dict) -> float:
    """um per CosMx image pixel, from the FOV image size unless load.px_um_override is set: the
    5472 x 3648 camera (the public NSCLC, breast, colon ... flat files) is 0.18 um/px, the newer
    4256 x 4256 one 0.12028 um/px."""
    if L.get("px_um_override"):
        return float(L["px_um_override"])
    from PIL import Image
    f = next(iter(sorted((path / "CellComposite").glob("*"))), None)
    if f is None:
        return float(L.get("px_um", 0.18))
    w, h = Image.open(f).size
    return 0.18 if (w, h) == (5472, 3648) else 0.12028 if (w, h) == (4256, 4256) else float(L.get("px_um", 0.18))


def y_global_sign(path):
    """+1 if a cell's global y rises with its local y in this export, -1 if it falls. From the
    metadata file's CenterY_local_px / CenterY_global_px; +1 when there is nothing to measure."""
    import numpy as np
    import pandas as pd

    meta = next(path.glob("*metadata_file*"), None)
    if meta is None:
        return 1
    try:
        t = pd.read_csv(meta, usecols=lambda c: c.strip('"') in ("fov", "CenterY_local_px",
                                                                 "CenterY_global_px"))
        t.columns = [c.strip('"') for c in t.columns]
        q = t[t["fov"] == t["fov"].iloc[len(t) // 2]]
        if len(q) < 10:
            return 1
        return 1 if np.corrcoef(q["CenterY_local_px"], q["CenterY_global_px"])[0, 1] > 0 else -1
    except Exception as e:  # noqa: BLE001
        log(f"cosmx: could not read the global-y sign ({e}); assuming it rises with local y")
        return 1


def local_y_is_image_row(path):
    """+1 if a FOV's y_local_px IS the image row, -1 if it is measured from the bottom (row h-1-y).

    The two CosMx exports in this batch disagree, and getting it wrong pastes every FOV image upside
    down. The vendor's own CellLabels mask settles it: a label's row in the mask vs its
    CenterY_local_px in the metadata correlate +1 in one convention and -1 in the other. With no mask
    to ask, assume the bottom-origin convention, which is what the pixel-column exports use.
    """
    import numpy as np
    import pandas as pd
    from scipy import ndimage

    labs = sorted((path / "CellLabels").glob("*.tif*"))
    meta = next(path.glob("*metadata_file*"), None)
    if not labs or meta is None:
        return -1
    try:
        import tifffile
        f = labs[len(labs) // 2]
        fov = int("".join(c for c in f.stem.split("_F")[-1] if c.isdigit()))
        m = tifffile.imread(f)
        t = pd.read_csv(meta, usecols=lambda c: c.strip('"') in ("fov", "cell_ID", "CenterY_local_px"))
        t.columns = [c.strip('"') for c in t.columns]
        t = t[t["fov"] == fov]
        ids = np.unique(m)
        ids = ids[ids > 0]
        rows = np.asarray(ndimage.center_of_mass(m > 0, m, ids))[:, 0]
        q = pd.DataFrame({"cell_ID": ids, "row": rows}).merge(t, on="cell_ID")
        if len(q) < 10:
            return -1
        return 1 if np.corrcoef(q["row"], q["CenterY_local_px"])[0, 1] > 0 else -1
    except Exception as e:  # noqa: BLE001
        log(f"cosmx: could not read the CellLabels convention ({e}); assuming a bottom-origin y_local")
        return -1


def fov_corners_from_transcripts(tx, h, path):
    """Global-pixel top corner of every FOV plus whether its image must be flipped, read off the
    transcripts (fov, x/y_local_px, x/y_global_px).

    Used when the vendor's fov_positions file gives stage millimetres rather than pixels. Two signs
    decide the geometry: s = +1 if y_global rises with y_local (median-absolute-deviation picks it),
    and k = +1 if y_local is the image row (local_y_is_image_row). The image is pasted flipped when
    the two disagree, and the tile's top is median(y_global - s*y_local), less h-1 when s = -1.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.csv as pacsv

    t = pacsv.read_csv(tx, convert_options=pacsv.ConvertOptions(
        include_columns=["fov", "x_local_px", "y_local_px", "x_global_px", "y_global_px"]))
    d = pd.DataFrame({c: t.column(c).to_numpy().astype("float64") for c in
                      ("fov", "x_local_px", "y_local_px", "x_global_px", "y_global_px")})
    del t
    d["dx"] = d["x_global_px"] - d["x_local_px"]
    d["dy_same"] = d["y_global_px"] - d["y_local_px"]
    d["dy_inv"] = d["y_global_px"] + d["y_local_px"]
    g = d.groupby("fov")
    mad = lambda col: float((g[col].transform("median") - d[col]).abs().median())  # noqa: E731
    inverted = mad("dy_inv") < mad("dy_same")
    out = pd.DataFrame({"fov": g["dx"].median().index.astype(int),
                        "x_global_px": g["dx"].median().to_numpy(),
                        "y_global_px": (g["dy_inv"].median().to_numpy() - (h - 1)) if inverted
                        else g["dy_same"].median().to_numpy()})
    k = local_y_is_image_row(Path(tx).parent)
    flip = k != (-1 if inverted else 1)
    log(f"cosmx slide: y_global {'falls' if inverted else 'rises'} with y_local, y_local is "
        f"{'the image row' if k > 0 else 'bottom-origin'} -> image {'flipped' if flip else 'as-is'}")
    return out.reset_index(drop=True), flip


def load_cosmx_slide(run):
    """The whole slide as ONE sample: every FOV's transcripts at their slide (global) position, the
    FOV composite images pasted into one mosaic at their fov_positions, the gaps between FOVs empty
    (no transcripts, a black image -- the KDE is exactly zero there and the map skips it). One
    annotation per dataset instead of one per FOV, and a map that is already the whole slide.

    Reads the flat files directly (tx_file, fov_positions_file, metadata_file, CellComposite/), not
    spatialdata_io.cosmx: that reader also parses exprMat_file, which is malformed in some datasets
    (an object column in COS057, a duplicated cell_ID in COS058) and is not needed here.
    Global pixel = FOV-local pixel + the FOV's fov_positions offset; the composite image rows run
    opposite to local y, so each FOV image is flipped vertically before it is pasted."""
    import numpy as np
    import pandas as pd
    import pyarrow.csv as pacsv
    import spatialdata as sd
    from PIL import Image
    from spatialdata.models import Image2DModel, PointsModel, ShapesModel
    from spatialdata.transformations import Affine, Scale

    cfg, L = run.cfg, run.cfg["load"]
    path = Path(cfg["dataset_path"])
    px_um = cosmx_px_um(path, L)
    # full resolution: downsample_vector sizes its sampling blocks in the transcripts' pixel units and
    # counts mask pixels of the image, so the image pixel must be the global pixel (as on Xenium);
    # a 1/4-resolution mosaic gave 16x too few anchors
    f = int(L.get("mosaic_downsample", 1))
    tx = next(path.glob("*tx_file*"))
    t0 = time.time()
    tbl = pacsv.read_csv(tx, convert_options=pacsv.ConvertOptions(
        include_columns=["fov", "x_global_px", "y_global_px", "z", "target"]))
    df = pd.DataFrame({"x": tbl.column("x_global_px").to_numpy() * px_um,
                       "y": tbl.column("y_global_px").to_numpy() * px_um,
                       "target": tbl.column("target").to_pandas().astype("category")})
    if cfg["dimension"] == 3:
        df["z"] = tbl.column("z").to_numpy().astype("float64") * float(L.get("z_plane_um", 0.8))
    del tbl
    to_px = {"global": Scale([1 / px_um, 1 / px_um], axes=("x", "y"))}
    coords = {"x": "x", "y": "y"} | ({"z": "z"} if "z" in df else {})
    log(f"cosmx slide: {len(df):,} transcripts read in {time.time() - t0:.0f}s, {px_um} um/px")

    imgs = {int("".join(ch for ch in p.stem.split("_F")[-1] if ch.isdigit())): p
            for p in (path / "CellComposite").glob("*")}
    w, h = Image.open(next(iter(imgs.values()))).size
    pos = pd.read_csv(next(path.glob("*fov_positions*")))
    pos.columns = [c.strip().strip('"') for c in pos.columns]
    pos = pos.rename(columns={"FOV": "fov"})
    # whether the FOV image is upside down relative to the global frame is a property of the export,
    # not of CosMx: measure it (COS047-054 flip, COS066/072 do not)
    flip = local_y_is_image_row(path) != y_global_sign(path)
    log(f"cosmx slide: FOV image {'flipped' if flip else 'as-is'} (from CellLabels / metadata)")
    if "x_global_px" not in pos.columns:
        # older exports give the stage position in mm (X_mm / Y_mm) instead of the FOV's global pixel
        # corner. The transcripts carry BOTH coordinate systems, so take the corner from them.
        pos, flip = fov_corners_from_transcripts(tx, h, path)
        log("cosmx slide: fov_positions has no pixel columns; corners taken from the transcripts")
    x0, y0 = float(pos["x_global_px"].min()), float(pos["y_global_px"].min())
    W = int(np.ceil((pos["x_global_px"].max() - x0 + w) / f)) + 1
    H = int(np.ceil((pos["y_global_px"].max() - y0 + h) / f)) + 1
    mosaic = np.zeros((3, H, W), dtype=np.uint8)
    for _, r in pos.iterrows():
        p = imgs.get(int(r["fov"]))
        if p is None:
            continue
        # most exports store the FOV image upside down relative to the transcripts' local y (the
        # transcript density correlates with the image only after a vertical flip: r 0.18-0.49 vs ~0
        # as-is); the mm-position exports do not, so `flip` is decided per slide above
        a = np.asarray(Image.open(p).convert("RGB"))
        a = (a[::-1] if flip else a)[::f, ::f]
        oy, ox = int(round((r["y_global_px"] - y0) / f)), int(round((r["x_global_px"] - x0) / f))
        hh, ww = min(a.shape[0], H - oy), min(a.shape[1], W - ox)
        mosaic[:, oy:oy + hh, ox:ox + ww] = np.moveaxis(a[:hh, :ww], -1, 0)
    img_tf = {"global": Affine(np.array([[f, 0, x0], [0, f, y0], [0, 0, 1]], dtype=float),
                               input_axes=("x", "y"), output_axes=("x", "y"))}
    # chunk the mosaic before it is parsed: a 10-gigapixel slide (COS057) written as one chunk
    # copies the whole array for every pyramid level and peaks at 376 GiB, which the batch watchdog
    # kills. Tiles keep the peak near one copy.
    import dask.array as da
    mosaic_da = da.from_array(mosaic, chunks=(3, 4096, 4096))
    log(f"cosmx slide: {len(pos)} FOVs pasted into a {W} x {H} mosaic (1/{f} resolution)")

    elements = dict(points={"transcripts": PointsModel.parse(df, coordinates=coords, feature_key="target",
                                                              transformations=to_px)},
                    images={"composite": Image2DModel.parse(mosaic_da, dims=("c", "y", "x"),
                                                            transformations=img_tf, scale_factors=[2, 2, 2])})
    meta = next(path.glob("*metadata_file*"), None)
    if meta is not None:
        m = pd.read_csv(meta, usecols=lambda c: c.strip('"') in ("fov", "cell_ID", "CenterX_global_px",
                                                                  "CenterY_global_px"))
        m.columns = [c.strip('"') for c in m.columns]
        m = m.loc[:, ~m.columns.duplicated()]
        xy = np.c_[m["CenterX_global_px"].to_numpy() * px_um, m["CenterY_global_px"].to_numpy() * px_um]
        idx = pd.Index([f"{a}_{b}" for a, b in zip(m["fov"], m["cell_ID"])], name="cell_label")
        elements["shapes"] = {"cell_centroids": ShapesModel.parse(xy, geometry=0, radius=np.ones(len(xy)),
                                                                  index=idx, transformations=to_px)}
    out = run.sdata("sample")
    if out.exists():
        import shutil
        shutil.rmtree(out)
    sd.SpatialData(**elements).write(str(out))
    run.set_units(["sample"])
    add_mask_image(run, read_sdata(out))
    return {"zarr": str(out), "transcripts": int(len(df)), "fovs": int(len(pos)), "px_um": px_um,
            "mosaic": [W, H], "cells": int(len(elements.get("shapes", {}).get("cell_centroids", [])))}


def load_cosmx(run):
    """One SpatialData per FOV: transcripts in um (Scale back to pixels in 'global'), the composite
    image in pixels, and the vendor cell-label centroids as segmentation seeds."""
    import numpy as np
    import pandas as pd
    import spatialdata as sd
    import spatialdata_io
    from scipy import ndimage
    from spatialdata.models import Image2DModel, PointsModel, ShapesModel
    from spatialdata.transformations import Identity, Scale

    cfg, L = run.cfg, run.cfg["load"]
    px_um = float(L["px_um"])
    raw = spatialdata_io.cosmx(cfg["dataset_path"], dataset_id=L.get("dataset_id"), transcripts=True)
    fovs = sorted({k.split("_")[0] for k in raw.points})
    if L.get("fovs") not in (None, "all"):
        want = {str(int(f)) for f in L["fovs"]}
        fovs = [f for f in fovs if f in want]
    units, done = [], []
    to_px = {"global": Scale([1 / px_um, 1 / px_um], axes=("x", "y"))}
    for fov in fovs:
        unit = f"fov{fov}"
        out = run.sdata(unit)
        units.append(unit)
        if out.exists():
            # the slide-level load is not done, so an existing FOV zarr may be half-written: rebuild it
            import shutil
            shutil.rmtree(out)
        df = raw.points[f"{fov}_points"].compute().reset_index(drop=True)
        df["x"] = df["x"].astype("float64") * px_um
        df["y"] = df["y"].astype("float64") * px_um
        coords = {"x": "x", "y": "y"}
        if cfg["dimension"] == 3:
            df["z"] = df["z_raw"].astype("float64") * float(L["z_plane_um"])
            coords["z"] = "z"
        fk = "target" if "target" in df.columns else raw.points[f"{fov}_points"].attrs["spatialdata_attrs"]["feature_key"]
        img = raw.images[f"{fov}_image"]
        node = scale0(img)
        elements = dict(
            points={"transcripts": PointsModel.parse(df, coordinates=coords, feature_key=fk, transformations=to_px)},
            images={"composite": Image2DModel.parse(node.data, dims=("c", "y", "x"),
                                                    transformations={"global": Identity()})})
        if f"{fov}_labels" in raw.labels:
            lab = raw.labels[f"{fov}_labels"]
            lab = np.asarray(scale0(lab).data)
            ids = np.unique(lab); ids = ids[ids > 0]
            if len(ids):
                cen = np.asarray(ndimage.center_of_mass(lab > 0, lab, ids))          # (row, col) px
                # shapes, not points: a second points element would compete with the transcripts
                elements["shapes"] = {"cell_centroids": ShapesModel.parse(
                    np.c_[cen[:, 1] * px_um, cen[:, 0] * px_um], geometry=0, radius=np.ones(len(ids)),
                    index=pd.Index([str(i) for i in ids], name="cell_label"), transformations=to_px)}
        sd.SpatialData(**elements).write(str(out))
        done.append(unit)
        log(f"{unit}: {len(df):,} transcripts -> {out}")
    run.set_units(units)
    for unit in units:
        add_mask_image(run, read_sdata(run.sdata(unit)))
    return {"units": units, "written": done, "px_um": px_um}


# The key the morphology z-stack is stored under. It is named here and nowhere else, because three
# stages have to agree on it: zstack writes it, tile slices it, and downsample reads it.
ZSTACK_KEY = "ssaft_zstack"


def zstack_element(run, sdata):
    """Build the z-stack element over the source file(s), placed by the 2D image's transformations."""
    import ssaft
    cfg = run.cfg
    src = cfg["zstack"]["source"]
    source = sorted(glob.glob(str(src))) if "*" in str(src) else src
    kw = {}
    if cfg["zstack"].get("z_step"):
        kw["z_step"] = float(cfg["zstack"]["z_step"])
    return ssaft.Analysis.zstack_image(source, like=sdata.images[image_key_2d(run, sdata)], **kw), src


def st_zstack(run, unit):
    """Stack the morphology planes into the store, under ZSTACK_KEY.

    It has to BE in the store rather than stay a lazy element over the ome.tif, because the two
    stages after it read the STORE: `tile` slices the store's image elements, and a tiled 3D
    downsample reads its image out of the crops. A lazy element reaches neither -- which is exactly
    how a tiled 3D run failed, first in tile (slicing a key that was not there) and then in
    downsample (an in-memory element the crops never saw). Writing it is also what the run
    directory's size estimate has always assumed.
    """
    sdata = read_sdata(run.sdata(unit))
    el, src = zstack_element(run, sdata)
    sdata.images[ZSTACK_KEY] = el
    # write=False above, then persist(): persist deletes an element already on disk before writing
    # it, which is the only way re-running this stage can work.
    persist(sdata, [ZSTACK_KEY])
    shape = tuple(scale0(el).shape)
    return {"source": str(src), "key": ZSTACK_KEY, "shape_czyx": list(shape)}


def st_tile(run, unit):
    import ssaft
    cfg = run.cfg
    zarr = run.sdata(unit)
    sdata = read_sdata(zarr)
    keys = [image_key_2d(run, sdata)] + ([ZSTACK_KEY] if cfg["dimension"] == 3 else [])
    crops = run.udir(unit) / "crops"
    if crops.exists() and any(crops.glob("*.zarr")):
        # this stage never finished for this run (state says so), so the tiles are its own partial
        # output from an interrupted attempt: start the tiling over
        import shutil
        log(f"removing partial tiles from an interrupted attempt: {crops}")
        shutil.rmtree(crops)
    script = Path(ssaft.__file__).parent / "scripts" / "slice_spatialdata.py"
    cmd = [sys.executable, str(script), "--sdata-path", str(zarr), "--tile-size", str(cfg["tile"]["tile_size"]),
           "--output-dir", str(crops), "--image-key", *keys, "--keep-points", transcripts_key(sdata, cfg["platform"]),
           "--drop-labels", "--drop-shapes", "--drop-tables"]
    log(" ".join(cmd))
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-20000:])
    if r.returncode != 0:
        raise RuntimeError(f"slice_spatialdata.py exited {r.returncode}")
    return {"tiles": len(list(crops.glob("*.zarr"))), "dir": str(crops)}


def st_panel_vf(run, unit):
    import ssaft
    cfg = run.cfg
    sdata = read_sdata(run.sdata(unit))
    grid = ssaft.GridDataset.from_sdata(sdata)
    P, V = cfg["panel"], cfg["vf"]
    hvg_input = grid.raw
    if P.get("hvg_bin_um"):
        hvg_input = ssaft.aggregate_to_grid(grid.raw, bin_um=float(P["hvg_bin_um"]), origin=grid.origin)
    panel, onto = ssaft.select_gene_panel(hvg_input, cfg["species"], cfg["organ"], hvg_n=int(P["hvg_n"]),
                                          server_url=cfg.get("cellman_server"))
    (run.udir(unit) / "panel.txt").write_text("\n".join(panel))
    del hvg_input
    an = analysis(run, unit)
    an.compute_vf(sdata, bin_um=float(V["bin_um"]), panel=panel, sampling_distance=float(V["sampling_distance"]),
                  bandwidth_um=float(V["bandwidth_um"]), kernel=V["kernel"], device=device(run) or "cpu")
    return {"panel_genes": len(panel), "ontology_markers": len(onto), "bins": int(grid.raw.n_obs)}


def st_downsample(run, unit):
    cfg = run.cfg
    D = dict(cfg["downsample"])
    an = analysis(run, unit)
    zarr = run.sdata(unit)
    gpu = device(run)
    common = dict(gpu_device=gpu or "cuda", auto_gpu=gpu is not None)
    if cfg["regime"] == "count":
        sdata = read_sdata(zarr)
        adata = an.downsample_vector(sdata, z=2, n_samples_per_block=int(D["n_samples_per_block"]),
                                     block_um=float(D["block_um"]), vf_norm_percentile=D.get("vf_norm_percentile"),
                                     **common)
    else:
        img = cfg["image"]
        kw = dict(n_samples=int(D["n_samples"]), block_um=float(D["block_um"]), bandwidth=float(D["bandwidth"]),
                  sampling_distance=float(D["sampling_distance"]), kernel=D["kernel"],
                  revert_image=bool(img["revert_image"]), intensity=img.get("intensity", "luminance"), **common)
        if D.get("otsu_mult") is not None:
            kw["otsu_mult"] = float(D["otsu_mult"])
        chunked = "tile" in cfg["stages"]
        sdata = read_sdata(zarr)
        # name the molecules explicitly: CosMx units also carry the vendor cell centroids as points
        kw["element_name"] = transcripts_key(sdata, cfg["platform"])
        if cfg["dimension"] == 3:
            # The z-stack the zstack stage wrote into the store, so that it is in the crops too.
            # The parameter is image_key, not images: ssaft 0.1.0's downsample_vector has no
            # 'images' and translates nothing to it, whatever the 3D example in its own docs says --
            # the verified 3D notebook passes image_key.
            if ZSTACK_KEY not in sdata.images:
                raise RuntimeError(f"images[{ZSTACK_KEY!r}] is missing from the store; run the "
                                   f"zstack stage before downsample")
            kw["image_key"] = ZSTACK_KEY
        else:
            kw["image_key"] = image_key_2d(run, sdata)
        if chunked:
            # element_name is deliberately dropped here. In the chunked 3D path ssaft reads each tile
            # with selection=('images',) and then asks _transcripts_z_mid for a POINTS element of that
            # images-only object: naming one raises "points element 'transcripts' not found.
            # Available: []", while leaving it unset makes _pick_element return None and the stack
            # place its own planes. The verified 3D notebook omits it for the same reason. Tiles carry
            # exactly the points the tiler kept, so nothing is ambiguous for the chunked reader.
            adata = an.downsample_vector(z=cfg["dimension"], chunked=True,
                                         sdata_dir=str(run.udir(unit) / "crops"),
                                         **{k: v for k, v in kw.items() if k != "element_name"})
        else:
            adata = an.downsample_vector(sdata, z=cfg["dimension"], **kw)
    if adata.n_obs == 0:
        raise RuntimeError("no anchors were sampled: check revert_image (stain polarity), otsu_mult and "
                           "whether the image overlays the molecules")
    adata.write_h5ad(run.udir(unit) / "anchors.h5ad")
    # The one figure that catches the mistake which wastes a whole run: anchors in the background
    # because the stain polarity or the mask threshold was wrong.
    fig = plots(run, unit, "anchors")
    return {"anchors": int(adata.n_obs), "genes": int(adata.n_vars), **fig}


def chunked_pca(adata, n_comps, chunk=500_000, gpu=True):
    """Exact PCA (covariance eigendecomposition) that never holds more than one chunk on the device.

    rsc's chunked=True is cuML IncrementalPCA, whose fit() copies the whole dense matrix to the GPU
    first, so it fails exactly when it is needed. With a few hundred genes the covariance is tiny:
    accumulate X^T X and the column sums chunk by chunk, eigendecompose, then project each chunk.
    On the GPU an out-of-memory halves the chunk; below 50k rows (the GPU is shared with other lanes)
    the same computation runs on the CPU, where it takes about a minute.
    """
    import numpy as np
    import scipy.sparse as sp
    if gpu:
        import cupy as cp
        try:
            return _covariance_pca(adata, n_comps, chunk, cp)
        except (MemoryError, RuntimeError) as e:
            if "memory" not in str(e).lower():
                raise
            cp.get_default_memory_pool().free_all_blocks()
            if chunk // 2 >= 50_000:
                log(f"GPU out of memory in chunked PCA at {chunk:,} rows; {chunk // 2:,}")
                return chunked_pca(adata, n_comps, chunk // 2, gpu=True)
            log("GPU still short: covariance PCA on the CPU")
    return _covariance_pca(adata, n_comps, chunk, np)


def _covariance_pca(adata, n_comps, chunk, xp):
    import numpy as np
    import scipy.sparse as sp
    X = adata.X
    n, g = X.shape
    on_gpu = xp is not np

    def block(i):
        b = X[i:i + chunk]
        b = b.toarray() if sp.issparse(b) else np.asarray(b)
        return xp.asarray(b, dtype=xp.float64)

    s = xp.zeros(g, xp.float64)
    xtx = xp.zeros((g, g), xp.float64)
    for i in range(0, n, chunk):
        b = block(i)
        s += b.sum(0)
        xtx += b.T @ b
        del b
    mu = s / n
    cov = (xtx - n * xp.outer(mu, mu)) / (n - 1)
    host = (lambda x: x.get()) if on_gpu else (lambda x: x)
    w, v = np.linalg.eigh(host(cov))                     # genes x genes: trivial on the CPU
    order = np.argsort(w)[::-1][:n_comps]
    w, v = w[order], v[:, order]
    # deterministic sign: the largest-magnitude loading of each component is positive
    v = v * np.sign(v[np.abs(v).argmax(0), np.arange(v.shape[1])])
    total = float(np.trace(host(cov)))
    v_h, v = v, xp.asarray(v)
    out = np.empty((n, n_comps), np.float32)
    for i in range(0, n, chunk):
        b = block(i)
        r = (b - mu) @ v
        out[i:i + chunk] = (r.get() if on_gpu else r).astype(np.float32)
        del b, r
    adata.obsm["X_pca"] = out
    adata.varm["PCs"] = v_h.astype(np.float32)
    adata.uns["pca"] = {"variance": w.astype(np.float32),
                        "variance_ratio": (w / total).astype(np.float32),
                        "params": {"zero_center": True, "method": "chunked_covariance"}}
    if on_gpu:
        xp.get_default_memory_pool().free_all_blocks()
    return "gpu-chunked" if on_gpu else "cpu-covariance"


def st_cluster(run, unit):
    import anndata as ad
    import scanpy as sc
    C = run.cfg["cluster"]
    adata = ad.read_h5ad(run.udir(unit) / "anchors.h5ad")
    rsc = None
    if device(run) is not None:
        try:
            import cupy as cp
            import rapids_singlecell as rsc  # noqa: F811
            dev = int(str(device(run)).split(":")[-1]) if ":" in str(device(run)) else 0
            cp.cuda.Device(dev).use()
        except Exception as e:  # noqa: BLE001
            log(f"rapids_singlecell unavailable ({e}); clustering on the CPU")
            rsc = None
    n_comps = int(min(C["n_comps"], adata.n_vars - 1, adata.n_obs - 1))
    pca_mode = "cpu"
    if rsc is not None:
        import cupy as cp
        free = cp.cuda.runtime.memGetInfo()[0]
        need = adata.n_obs * adata.n_vars * 4 * 3          # X, its centred copy and workspace (float32)
        try:
            if need > 0.6 * free:
                raise MemoryError(f"PCA needs ~{need / 2**30:.0f} GiB, {free / 2**30:.0f} GiB free on the GPU")
            rsc.pp.pca(adata, n_comps=n_comps)
            pca_mode = "gpu"
        except Exception as e:  # noqa: BLE001 -- GPU memory taken by another lane
            if not isinstance(e, MemoryError) and "memory" not in str(e).lower():
                raise
            cp.get_default_memory_pool().free_all_blocks()
            log(f"full GPU PCA does not fit ({str(e)[:120]}); chunked covariance PCA")
            pca_mode = chunked_pca(adata, n_comps)
        # the GPU may be shared with another lane: on out-of-memory free the pool and wait for the
        # other job to release memory, then retry; the CPU is the last resort
        graph_done = False
        for attempt in range(10):
            try:
                rsc.pp.neighbors(adata, n_neighbors=int(C["n_neighbors"]))
                rsc.tl.leiden(adata, resolution=float(C["resolution"]))
                graph_done = True
                break
            except (MemoryError, RuntimeError) as e:
                if "memory" not in str(e).lower():
                    raise
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                log(f"GPU out of memory in neighbors/leiden (attempt {attempt + 1}/10); waiting 120 s")
                time.sleep(120)
        if not graph_done:
            log("GPU still short after 10 attempts: neighbors/leiden on the CPU")
            sc.pp.neighbors(adata, n_neighbors=int(C["n_neighbors"]), random_state=0)
            sc.tl.leiden(adata, resolution=float(C["resolution"]), random_state=0, flavor="igraph", n_iterations=2)
            rsc = None
    else:
        sc.pp.pca(adata, n_comps=n_comps, svd_solver="randomized", random_state=0)
        sc.pp.neighbors(adata, n_neighbors=int(C["n_neighbors"]), random_state=0)
        sc.tl.leiden(adata, resolution=float(C["resolution"]), random_state=0, flavor="igraph", n_iterations=2)
    out = run.cls_path(unit)
    adata.write_h5ad(out)
    return {"clusters": int(adata.obs["leiden"].nunique()), "anchors": int(adata.n_obs), "h5ad": str(out),
            "pca": pca_mode, "graph": "gpu" if rsc is not None else "cpu"}


def annotation_outputs(run, unit):
    out = run.udir(unit) / "annotation_out"
    anno = sorted(out.glob("*_annotated.h5ad"))
    markers = out / "celltype_markers.yaml"
    return (anno[0] if anno else None), (markers if markers.exists() else None)


def st_map(run, unit):
    cfg = run.cfg
    anno, markers = annotation_outputs(run, unit)
    if anno is None:
        raise FileNotFoundError(f"no annotated h5ad in {run.udir(unit) / 'annotation_out'}; run the annotation first")
    sdata = read_sdata(run.sdata(unit))
    an = analysis(run, unit)
    # Which annotation is mapped. The autonomous run writes cellman_annotation; CeLLMan's
    # interactive phase finalizes to cellman_free_annotation and leaves the first intact, so mapping
    # a refined annotation is a column change here and a re-run from this stage.
    kw = dict(method=cfg["map"]["method"], h5ad=str(anno), column=cfg["map"]["column"],
              gpu_device=device(run) or "cuda", force_cpu=device(run) is None)
    if markers is not None:
        kw["marker_genes_path"] = str(markers)
    if cfg["regime"] == "transcript":
        D = cfg["downsample"]
        kw.update(kernel=D["kernel"], bandwidth=float(D["bandwidth"]), sampling_distance=float(D["sampling_distance"]),
                  element_name=transcripts_key(sdata, cfg["platform"]))
    sdata = an.map_celltypes(sdata, **kw)
    # map_celltypes puts its anchor table in the SpatialData in memory; it is deliberately NOT
    # written to disk. The anchors already exist as anchors.h5ad and inside ssaft_store/, and a
    # third copy in the store would only be something more to keep consistent.
    names, _ = an.dataset.celltype_names_colors()
    return {"celltypes": len(names or []), "annotated_h5ad": str(anno), "markers": str(markers) if markers else None}


def st_filter(run, unit):
    F = run.cfg["filter"]
    sdata = read_sdata(run.sdata(unit))
    an = analysis(run, unit)
    kw = dict(norm_f=F.get("norm_f"), show_unknown=bool(F.get("show_unknown", True)))
    if F.get("min_p") is not None:
        kw["min_p"] = float(F["min_p"])
    if F.get("hsm_f") is not None:
        kw["hsm_f"] = float(F["hsm_f"])
    sdata = an.filter_celltypemaps(sdata, **kw)
    persist(sdata, ["ssaft_celltype_map", "ssaft_celltype_map_rgb"])
    import numpy as np
    fm = np.asarray(an.dataset.zarr_group["filtered_celltype_maps"][:])
    kept = round(float((fm >= 0).mean()), 4)
    return {"kept_voxel_fraction": kept}


def nuclei_element(run, unit, sdata):
    S, plat = run.cfg["segment"], run.cfg["platform"]
    key = S.get("nuclei", "auto")
    if key not in ("auto", "file"):
        return key
    if key == "auto":
        default = {"xenium": "nucleus_boundaries", "stereoseq": "cells_polygons", "cosmx": "cell_centroids"}.get(plat)
        if default and (default in sdata.shapes or default in sdata.points):
            return default
    f = S.get("nuclei_file")
    if not f:
        raise ValueError(f"no nuclei for {plat}: set segment.nuclei_file (polygons as parquet / geojson / "
                         f"csv with a WKT 'geometry' column)")
    import geopandas as gpd
    import pandas as pd
    from shapely import from_wkt
    from spatialdata.models import ShapesModel
    from spatialdata.transformations import get_transformation
    f = Path(f)
    if f.suffix == ".parquet":
        gdf = gpd.read_parquet(f)
    elif f.suffix in (".geojson", ".json", ".gpkg", ".shp"):
        gdf = gpd.read_file(f)
    else:
        df = pd.read_csv(f)
        gdf = gpd.GeoDataFrame(geometry=gpd.GeoSeries(from_wkt(df["geometry"].to_numpy())).to_numpy())
    gdf = gpd.GeoDataFrame(geometry=gdf.geometry.to_numpy())
    off = S.get("nuclei_offset_px")
    if off:
        gdf = gpd.GeoDataFrame(geometry=gdf.geometry.translate(float(off[0]), float(off[1])).to_numpy())
    if S.get("nuclei_file_frame", "image") == "image":
        ref = sdata.images[image_key_2d(run, sdata)] if run.cfg["regime"] == "transcript" else \
            sdata.images[[k for k in sdata.images if k.endswith("_full_image") or k.endswith("_regist")][0]]
    else:                                       # 'um': the transcripts' own frame
        ref = sdata.points[transcripts_key(sdata, plat)]
    sdata.shapes["ssaft_nuclei"] = ShapesModel.parse(gdf, transformations=dict(get_transformation(ref, get_all=True)))
    persist(sdata, ["ssaft_nuclei"])
    return "ssaft_nuclei"


def nuclei_z_from_transcripts(sdata, nuc, tx_key):
    """Each nucleus's z: the median z of the transcripts inside it (Xenium: overlaps_nucleus, matched
    by cell_id), else of all its cell's transcripts; NaN when neither exists. None when the
    transcripts carry no per-cell assignment (the segmentation then seeds on the tissue midline)."""
    import numpy as np
    if tx_key is None or tx_key not in sdata.points:
        return None
    pts = sdata.points[tx_key]
    if "cell_id" not in pts.columns or "z" not in pts.columns:
        return None
    cols = ["z", "cell_id"] + (["overlaps_nucleus"] if "overlaps_nucleus" in pts.columns else [])
    df = pts[cols].compute()
    df["cell_id"] = df["cell_id"].astype(str)
    ids = sdata.shapes[nuc].index.astype(str)
    z = df.groupby("cell_id", observed=True)["z"].median().reindex(ids).to_numpy(dtype=np.float64)
    if "overlaps_nucleus" in cols:
        inn = df[df["overlaps_nucleus"].astype(int) == 1]
        zn = inn.groupby("cell_id", observed=True)["z"].median().reindex(ids).to_numpy(dtype=np.float64)
        z = np.where(np.isfinite(zn), zn, z)
    log(f"nucleus z from transcripts: {int(np.isfinite(z).sum()):,} of {len(ids):,} nuclei")
    return z if np.isfinite(z).any() else None


def plots(run, unit, what):
    """Quality-control PNGs, at the stage where their inputs first exist. A figure is a report on the
    stage, never part of it: a failure here is logged and the stage still counts as done.

    Returns what to put in the stage's summary, so the figure reaches `status.py` and from there the
    user. Printing the path to stdout is not enough -- stdout scrolls past, and a figure nobody is
    told about is a figure nobody looks at, which defeats the one check that catches a wasted run."""
    script = Path(__file__).resolve().parent / "make_plots.py"
    cmd = [sys.executable, str(script), "--config", str(run.cfg_path), "--unit", str(unit),
           "--what", what, "--revision", str(run.cfg["map"]["revision"]),
           "--column", str(run.cfg["map"]["column"])]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           timeout=3600)
        print(r.stdout[-8000:])
        if r.returncode != 0:
            log(f"figures ({what}) failed with {r.returncode}; the stage itself is unaffected")
            return {"figures_error": f"make_plots.py exited {r.returncode}; see the stage log"}
        # make_plots.py ends with one JSON object; its "made" maps each figure to its path.
        try:
            made = json.loads(r.stdout[r.stdout.rindex("\n{"):]).get("made", {})
        except Exception:                                         # noqa: BLE001
            return {}
        flat = []
        for v in made.values():
            flat.extend(v if isinstance(v, list) else ([v] if v else []))
        return {"figures": flat}
    except Exception as e:                                        # noqa: BLE001
        log(f"figures ({what}) could not run: {type(e).__name__}: {e}")
        return {"figures_error": f"{type(e).__name__}: {e}"}


def st_nuclei(run, unit):
    """Nuclei to seed the segmentation, where the platform ships none. Its own stage, so that it has
    its own log and can be re-run -- a diameter or a model is the kind of thing that takes two
    attempts, and nothing before it has to run again."""
    script = Path(__file__).resolve().parent / "segment_nuclei.py"
    cmd = [sys.executable, str(script), "--config", str(run.cfg_path), "--unit", str(unit)]
    log(" ".join(cmd))
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-20000:])
    if r.returncode != 0:
        raise RuntimeError(f"segment_nuclei.py exited {r.returncode}")
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": True}


def st_segment(run, unit):
    sdata = read_sdata(run.sdata(unit))
    an = analysis(run, unit)
    nuc = nuclei_element(run, unit, sdata)
    kw = {}
    if run.cfg["regime"] == "transcript":
        kw["transcripts"] = transcripts_key(sdata, run.cfg["platform"])
    if run.cfg["dimension"] == 3 and nuc in sdata.shapes:
        z = nuclei_z_from_transcripts(sdata, nuc, kw.get("transcripts"))
        if z is not None:
            kw["nuclei_z"] = z
    seg = run.cfg.get("segment") or {}
    # seed_rule picks which of a nucleus's planes decides its cell type. On a single-plane map all
    # three rules cut identically, which is why run-ssaft only asks for it on a 3D run.
    # exclude_celltypes leaves a type whole instead of cutting it: the watershed assumes one nucleus
    # to one cell, which a syncytium breaks. An excluded type is labelled by connected component, so
    # each contiguous body stays one object with obs['n_nuclei'] counting the nuclei inside it.
    # Only the cap that matches the dimension is passed. run.json carries both, because the question
    # setting them is asked per dimension and the other one is never asked -- but segment_cells
    # REJECTS the wrong one outright ("max_area_um2 is the 2D bound; a 3D run caps the volume"), so
    # handing it both fails every 3D run.
    cap = "max_volume_um3" if run.cfg["dimension"] == 3 else "max_area_um2"
    for k in ("min_area_um2", cap, "simplify", "seed_rule",
              "exclude_celltypes", "nuclei_frame"):            # run.json may override these
        if seg.get(k) is not None:
            kw[k] = seg[k]
    kw["column"] = run.cfg["map"]["column"]      # the cells carry the labels the map was built from
    sdata = an.segment_cells(sdata, nuclei=nuc, **kw)
    keys = ["ssaft_cell_boundaries_2d", "ssaft_cells"]
    if run.cfg["dimension"] == 3:
        keys += ["ssaft_cell_boundaries_3d", "ssaft_cell_labels_3d"]
    persist(sdata, keys)
    cells = sdata.tables["ssaft_cells"]
    cells.write_h5ad(run.udir(unit) / "ssaft_cells.h5ad")
    col = run.cfg["map"]["column"]
    return {"cells": int(cells.n_obs), "nuclei": nuc, "column": col,
            "top_celltypes": cells.obs[col].astype(str).value_counts().head(8).to_dict()}


STAGES = dict(load=st_load, zstack=st_zstack, tile=st_tile, panel_vf=st_panel_vf,
              downsample=st_downsample, cluster=st_cluster, map=st_map, filter=st_filter,
              nuclei=st_nuclei, segment=st_segment)


# ------------------------------------------------------------------------------------------------ main
# bytes of host memory per map voxel a stage needs at its peak (measured on 3D Xenium maps: filter holds
# the celltype, score, density and mask volumes at once, ~55 B/voxel; segment's 3D watershed across its
# worker processes took ~200 GiB on 3.3 G voxels (XEN036), ~60 B/voxel)
# measured on the 8-10 G-voxel Xenium runs: filter peaked at ~34 B/voxel (XEN001: 300 GiB on 8.69 G)
# and segment at ~30 B/voxel (XEN002: 260 GiB on 8.0 G). 40 keeps a margin without stalling a stage
# behind a reservation twice the size of what it uses.
MEM_PER_VOXEL = {"filter": 40, "segment": 40, "map": 30}   # map: 57-126 GiB on 2-8 G-voxel 3D maps
MEM_RESERVE_GIB = 80           # kept free for everything else on a big SHARED host
MEM_RESERVE_FRACTION = 0.15    # ... but never more than this share of a small machine's RAM
# stages whose peak does not follow the map size: a MERSCOPE downsample holds the whole z-stack plane
# pipeline and ~0.5 billion transcripts (~220 GiB measured)
# a MERSCOPE map holds the transcripts on the host plus ~10 M anchor vectors (MER073: 143 GiB)
# a CosMx whole-slide load holds the mosaic plus its pyramid: 180-220 GiB on the 45-FOV slides
MEM_PLATFORM_GIB = {("merscope", "downsample"): 230, ("merscope", "map"): 160, ("cosmx", "load"): 200, ("cosmx", "downsample"): 150}


def _psutil_mem():
    """(available, total) in GiB from psutil, or (None, None). psutil is an SSAF-T dependency and
    this script runs in that environment, so it is normally there -- and it is the right answer on
    every platform, because it knows what each OS means by "available". Measured together on one
    Linux host: psutil 572 GiB, /proc/meminfo 573 GiB, sysconf 23 GiB. The sysconf figure counts
    only free pages, so it undercounts by 25x wherever the page cache is warm."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.available / 2**30, vm.total / 2**30
    except Exception:                                             # noqa: BLE001
        return None, None


def _total_mem_gib():
    total = _psutil_mem()[1]
    if total:
        return total
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def _meminfo_exact():
    """Is the available-memory figure trustworthy? psutil and /proc/meminfo both are; they count
    reclaimable page cache. The sysconf fallback does not, and a gate driven by it can refuse a
    stage the machine has ample room for."""
    if _psutil_mem()[0] is not None:
        return True
    try:
        return "MemAvailable:" in Path("/proc/meminfo").read_text()
    except OSError:
        return False


def _mem_available_gib():
    """Host memory available right now, in GiB, or inf when it cannot be measured.

    /proc/meminfo is Linux-only, and reading it on macOS raised FileNotFoundError out of this
    function -- the `return float("inf")` below never ran, so the map stage died before it started
    rather than falling back. sysconf is the portable measure; on macOS it undercounts, because the
    OS compresses and caches aggressively, so it errs toward waiting rather than overcommitting."""
    avail = _psutil_mem()[0]
    if avail is not None:
        return avail
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (ValueError, OSError, AttributeError):
        pass
    return float("inf")


def _mem_reserve_gib():
    """How much to keep free for everything else.

    80 GiB is calibrated for the shared host where several batch lanes run at once. On a 24 GiB
    laptop it is more memory than the machine has, so a map needing 1.6 GiB waited for a condition
    that could never become true. Scale it to the machine, with 80 as the cap."""
    total = _total_mem_gib()
    if not total:
        return MEM_RESERVE_GIB
    return min(MEM_RESERVE_GIB, max(1.0, total * MEM_RESERVE_FRACTION))


_HELD = {}   # lock path -> open handle this process still holds after its stage started
_HELD_BY_STAGE = []   # gate locks the running stage owns; freed as soon as it finishes


def _hold(lockp, fh, seconds):
    """Keep a gate lock for `seconds` after a stage starts, so the next lane measures after it allocated."""
    import threading
    _HELD[str(lockp)] = fh
    t = threading.Timer(seconds, _drop, args=(lockp, fh))
    t.daemon = True
    t.start()


def _drop(lockp, only=None):
    """Release a gate lock this process holds. The next stage of the same process calls this first:
    otherwise it would queue behind its own lock until the timer fires."""
    if only is not None and _HELD.get(str(lockp)) is not only:
        return                                  # a later stage already re-took the lock: its own timer frees it
    fh = _HELD.pop(str(lockp), None)
    if fh is not None:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
        except (OSError, ValueError):
            pass


def wait_for_memory(run, unit, stage):
    """Before a memory-heavy stage, wait until the host has room for it. Several batch lanes share one
    host; without this, two 3D filters starting together take 450+ GiB and the watchdog kills one.
    The check-and-start is serialised by a lock under the batch-wide runs directory, held for a few
    minutes after the start so the stage has allocated before the next lane measures."""
    need = MEM_PLATFORM_GIB.get((run.cfg.get("platform"), stage))
    per = MEM_PER_VOXEL.get(stage)
    if need is None and not per:
        return None
    import numpy as np
    if need is None:
        shape = None
        try:
            import zarr
            g = zarr.open_group(str(run.store(unit)), mode="r")
            if "celltype_maps" in g:
                shape = g["celltype_maps"].shape
            elif "vf_norm" in g:
                shape = g["vf_norm"].shape
        except Exception:  # noqa: BLE001
            pass
        if shape is None:          # before the first map: the lattice downsample reported
            import re
            logp = run.udir(unit) / "logs" / "downsample.log"
            m = re.findall(r"vf grid \((\d+), (\d+), (\d+)\)", logp.read_text(errors="ignore")) \
                if logp.exists() else []
            if m:
                shape = tuple(int(v) for v in m[-1])
        if shape is None:
            return None
        need = float(np.prod(shape)) * per / 2**30
    reserve = _mem_reserve_gib()
    total = _total_mem_gib()
    # Waiting only helps when the condition can become true. If the stage plus the reserve does not
    # fit in the machine's whole RAM, no amount of waiting will free enough, and the loop below
    # would sit there every 60 s forever -- which is what a fixed 80 GiB reserve did on a 24 GiB
    # laptop. Say so and start it: the stage may well still fit in what is actually free.
    if total and need + reserve > total:
        log(f"{stage} needs ~{need:.1f} GiB and this host has {total:.0f} GiB in total, so the "
            f"{reserve:.1f} GiB reservation cannot be met by waiting; starting it now")
        return need
    # Unbounded waiting is right only when the measurement is right. On the shared Linux host a
    # lane may legitimately wait half an hour for a 3D filter to finish, and giving up early would
    # put two 450 GiB stages on the host at once. Where the figure is the undercounting fallback,
    # waiting forever on it would strand a run that actually had room, so cap it there.
    deadline = None if _meminfo_exact() else time.time() + 15 * 60
    lockp = Path(run.cfg["run_dir"]).parent / ".heavy_stage.lock"
    _drop(lockp)
    t0, noted = time.time(), False
    while True:
        fh = open(lockp, "a")
        fcntl.flock(fh, fcntl.LOCK_EX)
        if _mem_available_gib() - reserve >= need:
            break
        if deadline and time.time() > deadline:
            log(f"{stage} still reports too little memory after 15 min, but this platform has no "
                f"reliable available-memory figure; starting it rather than waiting on a number "
                f"that may be wrong")
            break
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        if not noted:
            log(f"{stage} needs ~{need:.0f} GiB; {_mem_available_gib():.0f} GiB available "
                f"({reserve:.0f} GiB reserved): waiting")
            noted = True
        time.sleep(60)
    if noted:
        log(f"memory free after {(time.time() - t0) / 60:.0f} min; starting {stage}")

    _hold(lockp, fh, 600)                     # a 3D segment takes ~7 min to reach its peak
    return need


# GPU-heavy stages start only when their card has this much free (GiB): several lanes share two cards,
# and a map started on a nearly full card dies with a CUDA out-of-memory an hour in
GPU_FREE_GIB = {"panel_vf": 10, "downsample": 10, "map": 12}


# MERSCOPE carries ~0.5 billion transcripts: downsample uploads them whole and needs most of the 32 GB
# card; map keeps them on the host and uploads one x-slab at a time
GPU_FREE_GIB_PLATFORM = {("merscope", "map"): 16, ("merscope", "downsample"): 26,
                          ("cosmx", "map"): 18}


def wait_for_gpu(run, stage):
    need = GPU_FREE_GIB_PLATFORM.get((run.cfg.get("platform"), stage), GPU_FREE_GIB.get(stage))
    dev = device(run)
    if not need or not dev or not str(dev).startswith("cuda"):
        return
    import threading
    try:
        import torch
        idx = int(str(dev).split(":")[-1]) if ":" in str(dev) else 0
        free_gib = lambda: torch.cuda.mem_get_info(idx)[0] / 2**30  # noqa: E731
        total_gib = torch.cuda.mem_get_info(idx)[1] / 2**30
    except Exception:  # noqa: BLE001
        return
    need = min(need, 0.9 * total_gib)          # a need above the card's size would wait forever
    lockp = Path(run.cfg["run_dir"]).parent / f".gpu{idx}_stage.lock"
    _drop(lockp)
    t0, noted = time.time(), False
    while True:
        # hold the lock only to check and start, never while waiting: a waiter must not block the lanes
        # whose stage fits
        fh = open(lockp, "a")
        fcntl.flock(fh, fcntl.LOCK_EX)
        if free_gib() >= need:
            break
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        if not noted:
            log(f"{stage} waits for {need:.0f} GiB free on {dev} ({free_gib():.1f} GiB now)")
            noted = True
        # a waiter must not sit on the memory reservation it took a moment ago: another lane's
        # stage may be the one that has to finish before this card frees up
        _drop(Path(run.cfg["run_dir"]).parent / ".heavy_stage.lock")
        time.sleep(60)
    if noted:
        log(f"{dev} has room after {(time.time() - t0) / 60:.0f} min; starting {stage}")

    # heavy GPU stages keep the card until they end (the handle closes when the process exits, or the
    # process's next GPU stage drops it); light ones only need the allocation window
    # heavy GPU stages keep the card for as long as they run; run_one frees it when the stage ends
    _HELD_BY_STAGE.append(lockp)
    _hold(lockp, fh, 24 * 3600 if stage in ("map", "downsample") else 180)


def run_one(run, unit, stage):
    logf = run.udir(unit) / "logs" / f"{stage}.log"
    wait_for_memory(run, unit, stage)
    wait_for_gpu(run, stage)
    t0 = time.time()
    run.mark(unit, stage, status="running", started=_dt.datetime.now().isoformat(timespec="seconds"),
             log=str(logf), pid=os.getpid(), error=None)
    tee = Tee(logf)
    ok = True
    with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
        log(f"== {stage} [{unit}] ==")
        try:
            summary = STAGES[stage](run, unit)
            log(f"== {stage} [{unit}] done in {time.time() - t0:.0f}s: {summary}")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            summary, ok = None, False
            run.mark(unit, stage, status="failed", error=f"{type(e).__name__}: {e}"[:2000],
                     finished=_dt.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t0))
    while _HELD_BY_STAGE:                       # the stage is over: another lane may take the card now
        _drop(_HELD_BY_STAGE.pop())
    if ok:
        run.mark(unit, stage, status="done", summary=summary, seconds=round(time.time() - t0),
                 finished=_dt.datetime.now().isoformat(timespec="seconds"))
    return ok


def assert_ssaft(run):
    """run.json records the ssaft the skill was written against. Checking it before the first stage
    means a package that moved under the skill is found at startup, rather than by the user six hours
    into a map."""
    req = run.cfg.get("ssaft_requires")
    if not req:
        return
    import ssaft
    from packaging.requirements import Requirement
    from packaging.version import Version
    if Version(ssaft.__version__) not in Requirement("ssaft" + req).specifier:
        raise SystemExit(json.dumps(
            {"ok": False, "error": f"ssaft {ssaft.__version__} does not satisfy run.json "
                                   f"ssaft_requires {req!r}; run bootstrap.py to update the "
                                   f"environment, then re-run this stage."}))
    log(f"ssaft {ssaft.__version__} satisfies {req}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--stages", help="comma-separated, run in the order given")
    ap.add_argument("--next", action="store_true", help="all pending stages up to the annotation boundary")
    ap.add_argument("--units", help="comma-separated units (default: all)")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    run = Run(a.config)
    plan = [s for s in ORDER if s in run.cfg["stages"]]
    if a.plan:
        st = run.state()
        print(json.dumps({"stages": plan, "units": run.units(),
                          "status": {u: {s: r.get("status") for s, r in d.items()} for u, d in st["units"].items()}},
                         indent=1))
        return
    assert_ssaft(run)
    if a.next:
        # the annotation is written by the CeLLMan caller, not by this script: it is done once every
        # unit has its annotated h5ad and celltype_markers.yaml
        if BOUNDARY in plan and run.units() and all(all(annotation_outputs(run, u)) for u in run.units()):
            for u in run.units():
                if run.state()["units"].get(u, {}).get(BOUNDARY, {}).get("status") != "done":
                    run.mark(u, BOUNDARY, status="done", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        st = run.state()

        def done(s):
            us = run.stage_units(s)
            return bool(us) and all(st["units"].get(u, {}).get(s, {}).get("status") == "done" for u in us)
        pending = [s for s in plan if not done(s)]
        if pending and pending[0] == BOUNDARY:
            print(json.dumps({"next": "annotate", "hint": "run launch_cellman.py"}))
            return
        stages = []
        for s in pending:
            if s == BOUNDARY:
                break
            stages.append(s)
    else:
        stages = [s.strip() for s in (a.stages or "").split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown or non-runnable stage(s): {bad} (annotate runs via launch_cellman.py)")
    for stage in stages:
        units = a.units.split(",") if (a.units and stage != "load") else run.stage_units(stage)
        if not units:
            raise SystemExit("no units yet: run the load stage first")
        for unit in units:
            if not run_one(run, unit, stage):
                sys.exit(1)
    print(json.dumps({"ok": True, "ran": stages}))


if __name__ == "__main__":
    main()
