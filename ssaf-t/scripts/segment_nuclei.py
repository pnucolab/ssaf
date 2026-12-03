#!/usr/bin/env python
"""Segment nuclei on a unit's morphology image, to seed the cell segmentation.

Run it with the Python of the SSAF-T environment (run.json "python"):

    segment_nuclei.py --config RUN_DIR/run.json --unit sample
    segment_nuclei.py --config RUN_DIR/run.json --unit sample --labels-npy mine.npy

This is the `nuclei` stage. It exists because `segment_cells` is a watershed SEEDED BY NUCLEI, and
only some platforms ship any: Xenium, Stereo-seq and CosMx do, Visium HD and MERSCOPE do not.

What it writes is ``points['ssaft_nuclei']`` -- one row per nucleus, x / y in the morphology image's
own pixel frame with that image's transformation attached. Only centroids are written because only
centroids are read: ``segment_cells`` takes polygon centroids from a shapes element, or x / y from a
points element, and never the outlines. Polygonising a label image of 100k nuclei to then discard the
polygons would be work done for nothing.

**Each segmenter gets its own virtual environment**, at ``<prefix>/env-<model>``. StarDist pulls in
TensorFlow and Mesmer pulls in DeepCell, and neither belongs in an environment pinned to a verified
CUDA 13 + torch stack; even Cellpose, which uses torch, would be free to move the pinned version.
They are run as subprocesses and exchange a .npy image for a .npy label array, so nothing they
install can reach the environment the pipeline runs in.

    cellpose   the default, and what this project's own runs used (MOSTA ssDNA, MERFISH liver)
    stardist   star-convex nuclei; TensorFlow
    mesmer     DeepCell's nucleus model

Baysor is NOT among them: it segments cells from transcripts and produces no nuclei, so it cannot
seed this watershed.

``--labels-npy`` skips the segmenter and takes an existing label array (background 0), for nuclei
segmented elsewhere, and is how this stage is tested without a multi-gigabyte install.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

# Each entry: the interpreter the package can live on, the pinned packages, and the driver that turns
# image.npy into labels.npy. The drivers are written out at run time so that none of this is imported
# into the pipeline's own interpreter.
#
# The pins are not caution, they are the only thing that makes the drivers below correct:
#   cellpose  4.x rewrote the API -- CellposeModel no longer takes model_type, and eval() no longer
#             takes channels. The driver here is the 3.x call, so 3.x is what gets installed.
#   deepcell  declares requires_python <3.11, so Mesmer CANNOT live in the 3.11 environment the
#             pipeline uses. Its environment is built on 3.10, which is why 'python' is per model.
#   stardist  needs TensorFlow, which must not be anywhere near the pinned CUDA 13 torch stack.
# A model whose environment will not build is reported as that, not as "nuclei segmentation failed".
MODELS = {
    "cellpose": {
        "python": "3.11",
        "pip": ["cellpose>=3.0,<4"],
        "driver": '''
import numpy as np, sys, json
from cellpose import models
img = np.load(sys.argv[1])
opt = json.loads(sys.argv[3])
m = models.CellposeModel(gpu=opt.get("gpu", True), model_type=opt.get("model") or "nuclei")
out = m.eval(img, diameter=opt.get("diameter_px"), channels=[0, 0])
np.save(sys.argv[2], out[0].astype(np.int32))
''',
    },
    "stardist": {
        "python": "3.11",
        "pip": ["stardist>=0.9,<0.10", "tensorflow>=2.16,<2.21", "csbdeep>=0.8.2"],
        "driver": '''
import numpy as np, sys, json
from stardist.models import StarDist2D
from csbdeep.utils import normalize
img = np.load(sys.argv[1])
opt = json.loads(sys.argv[3])
m = StarDist2D.from_pretrained(opt.get("model") or "2D_versatile_fluo")
lab, _ = m.predict_instances(normalize(img), n_tiles=m._guess_n_tiles(img))
np.save(sys.argv[2], lab.astype(np.int32))
''',
    },
    "mesmer": {
        "python": "3.10",                       # deepcell: requires_python <3.11
        "pip": ["deepcell>=0.12,<0.13"],
        "driver": '''
import numpy as np, sys, json
from deepcell.applications import Mesmer
img = np.load(sys.argv[1])
opt = json.loads(sys.argv[3])
stack = np.stack([img, np.zeros_like(img)], axis=-1)[None, ...]
lab = Mesmer().predict(stack, image_mpp=opt.get("mpp"), compartment="nuclear")
np.save(sys.argv[2], lab[0, ..., 0].astype(np.int32))
''',
    },
}


def log(*a):
    print(*a, flush=True)


def mask_image(sdata, cfg):
    """The plane the nuclei are segmented on: the same image the tissue mask was built from, so the
    nuclei land in the frame the cell-type map lives in."""
    img = cfg["image"]
    key = "ssaft_mask_image" if img.get("channel") is not None else img.get("key", "auto")
    if key in (None, "auto") or key not in sdata.images:
        cand = [k for k in sdata.images if not k.startswith("ssaft_")] or list(sdata.images)
        if not cand:
            raise SystemExit(json.dumps({"ok": False, "error": "no image element to segment nuclei on"}))
        key = cand[0]
    return key


def to_plane(el, intensity: str):
    """A single 2D float plane from an image element, multiscale or not, however many channels."""
    import numpy as np
    if hasattr(el, "children") or not hasattr(el, "shape"):          # multiscale DataTree
        node = el["scale0"] if "scale0" in el else el[list(el.keys())[0]]
        names = list(node.data_vars) if hasattr(node, "data_vars") else list(node.keys())
        el = node["image"] if "image" in names else node[names[0]]
    arr = np.asarray(el.data if hasattr(el, "data") else el)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        # 'max' keeps a single bright channel (a blue DAPI in a fluorescence composite) that
        # luminance weighting would crush; this is the same choice downsampling makes.
        arr = arr.max(axis=0) if intensity == "max" else arr.mean(axis=0)
    return np.asarray(arr, dtype="float32")


IMPORT_NAME = {"cellpose": "cellpose", "stardist": "stardist", "mesmer": "deepcell"}


def segmenter_env(prefix: Path, model: str, log_path: Path) -> Path:
    """The model's own environment, on the interpreter that model can live on."""
    spec = MODELS[model]
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(json.dumps({"ok": False, "error": "uv is not on PATH; it is needed to build "
                                                           f"the {model} environment"}))
    venv = prefix / f"env-{model}"
    py = venv / "bin" / "python"
    if not py.exists():
        log(f"creating {venv} on Python {spec['python']}")
        r = subprocess.run([uv, "venv", str(venv), "--python", spec["python"]],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(json.dumps(
                {"ok": False, "error": f"could not build a Python {spec['python']} environment for "
                                       f"{model}", "detail": (r.stderr or r.stdout)[-500:],
                 "fix": f"uv needs to be able to fetch Python {spec['python']}; with no network for "
                        f"it, choose another segmenter or supply nuclei as a polygon file"}))
    probe = subprocess.run([str(py), "-c", f"import {IMPORT_NAME[model]}"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        log(f"installing {', '.join(spec['pip'])} into {venv} (gigabytes; several minutes)")
        with open(log_path, "a") as fh:
            r = subprocess.run([uv, "pip", "install", "--python", str(py), "numpy", *spec["pip"]],
                               stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise SystemExit(json.dumps(
                {"ok": False, "error": f"installing {model} failed", "log": str(log_path),
                 "fix": "read the log; the usual causes are no wheel for this platform and no "
                        "network. Another segmenter, or a polygon file, avoids it entirely"}))
    return py


def run_segmenter(py: Path, model: str, plane, opt: dict, log_path: Path):
    import numpy as np
    with tempfile.TemporaryDirectory() as td:
        img_p, lab_p, drv = Path(td) / "image.npy", Path(td) / "labels.npy", Path(td) / "driver.py"
        np.save(img_p, plane)
        drv.write_text(MODELS[model]["driver"])
        log(f"running {model} on a {plane.shape} plane")
        with open(log_path, "a") as fh:
            r = subprocess.run([str(py), str(drv), str(img_p), str(lab_p), json.dumps(opt)],
                               stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not lab_p.exists():
            raise SystemExit(json.dumps({"ok": False, "error": f"{model} did not produce labels",
                                         "log": str(log_path)}))
        return np.load(lab_p)


def centroids(labels):
    """One point per label. ``segment_cells`` reads centroids and nothing else."""
    import numpy as np
    from scipy import ndimage
    ids = np.unique(labels)
    ids = ids[ids != 0]
    if ids.size == 0:
        raise SystemExit(json.dumps({"ok": False, "error": "the nucleus segmentation found nothing; "
                                                           "check the image and the diameter"}))
    yx = ndimage.center_of_mass(np.ones_like(labels, dtype="uint8"), labels, ids)
    return np.asarray(yx, dtype="float64")[:, ::-1]          # (y, x) -> (x, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unit", default="sample")
    ap.add_argument("--prefix", type=Path, default=Path.home() / ".ssaf-t")
    ap.add_argument("--model", default=None, help="overrides run.json segment.nuclei_source")
    ap.add_argument("--labels-npy", type=Path, default=None,
                    help="an existing label array (background 0) instead of running a segmenter")
    ap.add_argument("--out-points", default="ssaft_nuclei")
    a = ap.parse_args()

    import spatialdata as sd
    from spatialdata.models import PointsModel
    from spatialdata.transformations import get_transformation
    import pandas as pd

    cfg = json.loads(a.config.read_text())
    udir = Path(cfg["run_dir"]) / "units" / a.unit
    zarr = udir / "ssaft_sdata.zarr"
    log_path = udir / "logs" / "nuclei_install.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    seg = cfg["segment"]
    model = a.model or seg.get("nuclei_source")
    if a.labels_npy is None and model not in MODELS:
        raise SystemExit(json.dumps({"ok": False, "error": f"segment.nuclei_source is {model!r}; this "
                                                           f"stage runs {', '.join(MODELS)}"}))

    sdata = sd.read_zarr(str(zarr))
    key = mask_image(sdata, cfg)
    plane = to_plane(sdata.images[key], cfg["image"].get("intensity", "luminance"))
    log(f"image {key!r} -> plane {plane.shape}")

    if a.labels_npy is not None:
        import numpy as np
        labels = np.load(a.labels_npy)
        log(f"labels from {a.labels_npy} ({labels.shape})")
    else:
        # A diameter given in micrometres has to reach the segmenter in pixels, which is what it
        # measures in. The scale comes from the image's own transformation.
        opt = {"model": seg.get("nuclei_model"), "gpu": bool(cfg.get("gpu_device"))}
        if seg.get("nuclei_diameter_um"):
            t = get_transformation(sdata.images[key], get_all=True)
            scale = 1.0
            for tr in (t.values() if isinstance(t, dict) else [t]):
                s = getattr(tr, "scale", None)
                if s is not None:
                    scale = float(abs(s[-1])) or 1.0
            opt["diameter_px"] = float(seg["nuclei_diameter_um"]) / scale
            opt["mpp"] = scale
        py = segmenter_env(a.prefix.expanduser(), model, log_path)
        labels = run_segmenter(py, model, plane, opt, log_path)

    xy = centroids(labels)
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    sdata.points[a.out_points] = PointsModel.parse(
        df, coordinates={"x": "x", "y": "y"},
        transformations=dict(get_transformation(sdata.images[key], get_all=True)))

    # spatialdata will not overwrite an element inside the store it was read from
    with_disk = set(sdata.elements_paths_on_disk())
    if any(p.endswith("/" + a.out_points) or p == a.out_points for p in with_disk):
        sdata.delete_element_from_disk(a.out_points)
    sdata.write_element(a.out_points, overwrite=True)

    print(json.dumps({"ok": True, "nuclei": int(xy.shape[0]), "image": key,
                      "model": "labels-npy" if a.labels_npy else model,
                      "points": a.out_points}, indent=1))


if __name__ == "__main__":
    main()
