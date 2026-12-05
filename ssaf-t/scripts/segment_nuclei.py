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

**Each segmenter gets its own virtual environment**, at ``<prefix>/env-<model>`` (``-cpu`` on a run
with no GPU, which installs a CPU torch). StarDist pulls in TensorFlow and Mesmer pulls in
DeepCell, and neither belongs in an environment pinned to a verified CUDA 13 + torch stack; even
Cellpose, which uses torch, would be free to move the pinned version.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout, defined once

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
#   numpy     is pinned per model, because the resolver cannot get it right on its own. deepcell
#             0.12 pulls TensorFlow 2.8.4, whose metadata says only numpy>=1.20 while its compiled
#             extensions are bound to the numpy 1 ABI: installed together, uv picks numpy 2 and
#             `import deepcell` dies in dtypes.py with "Unable to convert function return value to
#             a Python type". Nothing in the metadata could have predicted that, so it is pinned
#             here. Cellpose and StarDist both run on numpy 2.4.6 (measured, with torch 2.15.0
#             and TensorFlow 2.20.0 respectively), so only Mesmer is held back.
#   mesmer    cannot download its own weights any more. Measured 2026-12-04:
#               deepcell <=0.12.6  pulls MultiplexSegmentation-9.tar.gz from
#                                  deepcell-data.s3-us-west-1 -> 301 PermanentRedirect to
#                                  us-west-2 -> 403 AccessDenied. The bucket went private.
#               deepcell >=0.12.7  POSTs to users.deepcell.org/api/getData/ with
#                                  DEEPCELL_ACCESS_TOKEN -> 405 Not Allowed (404 on GET), while
#                                  the site's homepage still serves 200. That API is gone.
#             A DeepCell account does not get past either, so pip alone cannot run Mesmer.
#             It is still obtainable, because pip was never the project's own way of running
#             Mesmer: vanvalenlab/deepcell-applications, the image its README documents, CACHES
#             THE WEIGHTS AT BUILD TIME and was published while the download still worked. The
#             archive inside it is byte-identical to the one deepcell asks for (md5 verified), so
#             this script takes it from there and puts it in the cache. deepcell's fetch_data
#             compares the cached file's md5 BEFORE it looks for a credential, so from then on
#             Mesmer runs offline with no token. The weights stay under DeepCell's non-commercial
#             licence: nothing is redistributed here, the machine pulls the vendor's own image.
# A model whose environment will not build is reported as that, not as "nuclei segmentation failed".
MODELS = {
    "cellpose": {
        "python": "3.11",
        "pip": ["cellpose>=3.0,<4"],
        # `pip install cellpose` takes torch from PyPI, and the PyPI torch wheel for linux x86_64
        # carries the whole CUDA runtime: 3.0 GB of nvidia/ plus 995 MB of triton inside a 5.8 GB
        # environment (measured). On a run with no GPU that is 4 GB fetched to be ignored, and on a
        # small machine it is the difference between installing and filling the disk -- one report
        # had 3.5 GB free, which 5.8 GB does not fit in. torch's own CPU index gives the SAME
        # version without any of it: 1.4 GB total, torch 2.15.0+cpu, run end to end on a 7059x7059
        # Xenium plane (2026-12-05). Only cellpose needs this: the plain `tensorflow` wheel StarDist
        # and Mesmer install carries no CUDA either way.
        "cpu_index": "https://download.pytorch.org/whl/cpu",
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
        "numpy": "numpy<2",                     # see below
        "needs_env": "DEEPCELL_ACCESS_TOKEN",   # see below
        # ... unless the weights are already in the DeepCell cache: fetch_data checks the cache,
        # by md5, BEFORE it looks for a token, so the token is a one-time cost per machine.
        "cached_asset": (".deepcell/models/MultiplexSegmentation-9.tar.gz",
                         "a1dfbce2594f927b9112f23a0a1739e0"),
        "asset_from_image": ("vanvalenlab/deepcell-applications:latest",
                             "/root/.keras/models/MultiplexSegmentation.tgz"),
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


def asset_cached(spec: dict) -> bool:
    """Is this model's gated download already in its own cache, and intact? Checked the way the
    library checks it -- by md5 -- so that a machine which has the weights is never sent to go and
    get a credential it does not need."""
    ca = spec.get("cached_asset")
    if not ca:
        return False
    rel, want = ca
    path = Path.home() / rel
    if not path.is_file():
        return False
    from hashlib import md5
    h = md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == want


def fetch_asset_from_image(spec: dict, log_path: Path) -> bool:
    """Put a model's weights in its cache by taking them out of the project's own Docker image.

    The image is never RUN: pull, create a stopped container, copy one file, remove it. That is
    enough, because the weights were baked in at build time. Returns True when the cache now holds
    the right file."""
    img_spec = spec.get("asset_from_image")
    if not img_spec or shutil.which("docker") is None:
        return False
    image, inner = img_spec
    rel, want = spec["cached_asset"]
    dest = Path.home() / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = f"ssaft-weights-{os.getpid()}"
    log(f"taking the weights from {image} (several GB the first time; the image is not run)")
    with open(log_path, "a") as fh:
        if subprocess.run([ "docker", "pull", image], stdout=fh, stderr=subprocess.STDOUT).returncode:
            return False
        if subprocess.run(["docker", "create", "--name", name, image],
                          stdout=fh, stderr=subprocess.STDOUT).returncode:
            return False
        try:
            ok = subprocess.run(["docker", "cp", f"{name}:{inner}", str(dest)],
                                stdout=fh, stderr=subprocess.STDOUT).returncode == 0
        finally:
            subprocess.run(["docker", "rm", name], stdout=fh, stderr=subprocess.STDOUT)
    if not ok:
        return False
    if not asset_cached(spec):
        dest.unlink(missing_ok=True)       # wrong file is worse than none: deepcell would re-fetch
        return False
    log(f"weights cached at {dest}")
    return True


def um_per_pixel(sdata, cfg, image_key) -> tuple[float | None, str | None]:
    """How many micrometres one pixel of the morphology image covers, and what said so.

    Read off the TRANSCRIPTS element, not the image, because on a Xenium store spatialdata_io
    gives the morphology image an Identity transformation -- taking the scale from the image
    there silently yields 1.0 instead of 0.2125, which is a 4.7x error in everything derived from
    it. This is the same source `ssaft`'s own Dataset.extract_spatialdata_scale uses, and its
    value is pixels per micrometre, so this inverts it. Falls back to the image's own scale when
    there are no points (a count platform), and to None when nothing says.

    The second value is the NAME of the points element the scale came from, or None on that
    fallback, and it matters as much as the number. That element's intrinsic coordinates are
    micrometres -- that is exactly what makes its global transformation pixels per micrometre --
    so it is the frame a nucleus has to be written in. See `place`."""
    from spatialdata.transformations import get_transformation
    for name in (cfg.get("load", {}).get("element_name"), "transcripts", "points"):
        if not name or name not in getattr(sdata, "points", {}):
            continue
        try:
            m = get_transformation(sdata.points[name], get_all=True)["global"]
            sx = m.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))[0, 0]
            if sx:
                return abs(1.0 / sx), name
        except Exception:                                         # noqa: BLE001
            pass
    try:
        t = get_transformation(sdata.images[image_key], get_all=True)
        for tr in (t.values() if isinstance(t, dict) else [t]):
            sc = getattr(tr, "scale", None)
            if sc is not None and float(abs(sc[-1])):
                return float(abs(sc[-1])), None
    except Exception:                                             # noqa: BLE001
        pass
    return None, None


def ensure_assets(model: str, log_path: Path) -> None:
    """Make sure any weights this model cannot download for itself are in its cache.

    Idempotent and cheap once the file is there, so it is safe to call from both the CLI (early,
    before the store is read) and from segmenter_env (so nothing that uses this module can skip
    it). Raises SystemExit with the reason when the weights cannot be obtained."""
    spec = MODELS[model]
    if not spec.get("cached_asset") or asset_cached(spec):
        return
    if fetch_asset_from_image(spec, log_path):
        return
    raise SystemExit(json.dumps(
        {"ok": False,
         "error": f"{model}'s model weights are not on this machine and could not be obtained",
         "detail": "deepcell cannot download them any more -- <=0.12.6 reads a public S3 bucket "
                   "that now answers 403, >=0.12.7 posts to users.deepcell.org/api/getData/, "
                   "which answers 405 (measured 2026-12-04), and an access token gets past "
                   "neither. The remaining source is the project's own image, "
                   f"{spec['asset_from_image'][0]}, which needs docker. The install log says "
                   f"which step failed.",
         "fix": "install docker and re-run this stage, or copy MultiplexSegmentation-9.tar.gz "
                "(md5 a1dfbce2594f927b9112f23a0a1739e0) into ~/.deepcell/models/ by hand. "
                "Cellpose and StarDist need neither and can run now; switching repeats nothing "
                "before this stage."}))


def segmenter_env(prefix: Path, model: str, log_path: Path, gpu: bool = True) -> Path:
    """The model's own environment, on the interpreter that model can live on.

    A CPU-only run builds its own, at ``env-<model>-cpu``, rather than putting a CPU build under the
    shared name. The two differ by one torch wheel, and sharing the name would leave a machine that
    later gains a GPU running the CPU build for ever -- silently, because the environment exists and
    so is never rebuilt, and because cellpose asked for a GPU it cannot see just warns and carries
    on. Two directories cost disk only on a machine that has been both."""
    ensure_assets(model, log_path)
    spec = MODELS[model]
    cpu = bool(spec.get("cpu_index")) and not gpu
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(json.dumps({"ok": False, "error": "uv is not on PATH; it is needed to build "
                                                           f"the {model} environment"}))
    venv = prefix / (f"env-{model}-cpu" if cpu else f"env-{model}")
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
            def pip(*args) -> int:
                return subprocess.run([uv, "pip", "install", "--python", str(py), *args],
                                      stdout=fh, stderr=subprocess.STDOUT).returncode
            rc = 0
            if cpu:
                # torch first and from its own index; the package then finds it already installed
                # and never asks PyPI for the CUDA one.
                log("installing the CPU build of torch first -- this run has no GPU, and it saves "
                    "2.4 GB of CUDA libraries that would never be used")
                rc = pip("--index-url", spec["cpu_index"], "torch")
            if rc == 0:
                rc = pip(spec.get("numpy", "numpy"), *spec["pip"])
        if rc != 0:
            raise SystemExit(json.dumps(
                {"ok": False, "error": f"installing {model} failed", "log": str(log_path),
                 "fix": "read the log; the usual causes are no wheel for this platform and no "
                        "network. Another segmenter, or a polygon file, avoids it entirely"}))
        # An install that exits 0 can still be unusable -- a resolver is free to pick versions whose
        # compiled extensions do not match, and nothing in the metadata says so. Import it here, or
        # the failure reappears later as "the segmenter produced no labels", which sends whoever
        # reads it looking at the image instead of at the environment.
        after = subprocess.run([str(py), "-c", f"import {IMPORT_NAME[model]}"],
                               capture_output=True, text=True)
        if after.returncode != 0:
            with open(log_path, "a") as fh:
                fh.write(after.stderr)
            raise SystemExit(json.dumps(
                {"ok": False, "error": f"{model} installed but cannot be imported",
                 "detail": after.stderr.strip().splitlines()[-1] if after.stderr.strip() else "",
                 "log": str(log_path),
                 "fix": "the packages resolved to a combination that does not work together. Report "
                        "this with your OS and architecture; another segmenter, or a polygon file, "
                        "gets this run moving now"}))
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
    udir = mc.udir(cfg, a.unit)
    zarr = udir / "ssaft_sdata.zarr"
    log_path = udir / "logs" / "nuclei_install.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    seg = cfg["segment"]
    model = a.model or seg.get("nuclei_source")
    if a.labels_npy is None and model not in MODELS:
        raise SystemExit(json.dumps({"ok": False, "error": f"segment.nuclei_source is {model!r}; this "
                                                           f"stage runs {', '.join(MODELS)}"}))
    if a.labels_npy is None:
        # Before the store is read: a missing credential-free weight source is not worth
        # loading gigabytes of zarr to discover.
        ensure_assets(model, log_path)

    sdata = sd.read_zarr(str(zarr))
    key = mask_image(sdata, cfg)
    plane = to_plane(sdata.images[key], cfg["image"].get("intensity", "luminance"))
    log(f"image {key!r} -> plane {plane.shape}")

    if a.labels_npy is not None:
        import numpy as np
        labels = np.load(a.labels_npy)
        log(f"labels from {a.labels_npy} ({labels.shape})")
        scale, ref = um_per_pixel(sdata, cfg, key)
    else:
        # A diameter given in micrometres has to reach the segmenter in pixels, which is what it
        # measures in. Mesmer needs the scale itself whether or not a diameter was given: it
        # resizes the input to the resolution it was trained at, and with no value it assumes the
        # image already is at that resolution.
        opt = {"model": seg.get("nuclei_model"), "gpu": bool(cfg.get("gpu_device"))}
        scale, ref = um_per_pixel(sdata, cfg, key)
        if scale:
            opt["mpp"] = scale
            log(f"image scale {scale:.4f} um/pixel")
        else:
            log("could not read the image scale; Mesmer will assume its own training resolution "
                "and a diameter in micrometres cannot be converted")
        if seg.get("nuclei_diameter_um") and scale:
            opt["diameter_px"] = float(seg["nuclei_diameter_um"]) / scale
        py = segmenter_env(a.prefix.expanduser(), model, log_path, gpu=opt["gpu"])
        labels = run_segmenter(py, model, plane, opt, log_path)

    # The centroids come out of the segmenter in IMAGE PIXELS, and the obvious move -- hand them
    # the image's own transformation -- is wrong wherever that transformation is not the one that
    # reaches the cell-type map. On a Xenium store spatialdata_io gives morphology_focus Identity
    # while the transcripts carry Scale(1/0.2125), so pixel coordinates went in as though they were
    # micrometres: 7059 px of tissue declared to be 7059 um, of which the 1500 um map covered the
    # first 3.6%. Every segmenter then died in `segment` with "markers from 'ssaft_nuclei' do not
    # land on the cell-type map in either frame", which points at the frame and not at this.
    # So when a points element gave the scale, the nuclei are written the way THAT element is
    # written -- intrinsic in micrometres, its transformations attached -- and they land wherever
    # it lands. With no such element (a count platform) the image IS the lattice and its own
    # transformation is the right one. Measured on Xenium 2026-12-05: 3.6% before, 99.9% after.
    xy = centroids(labels)
    if ref and scale:
        xy = xy * scale
        frame, tr_of = f"{ref} (micrometres)", sdata.points[ref]
    else:
        frame, tr_of = f"{key} (image pixels)", sdata.images[key]
    bx, by = (xy[:, 0].min(), xy[:, 0].max()), (xy[:, 1].min(), xy[:, 1].max())
    log(f"nuclei written in the frame of {frame}: "
        f"x [{bx[0]:.1f}, {bx[1]:.1f}] y [{by[0]:.1f}, {by[1]:.1f}]")
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    sdata.points[a.out_points] = PointsModel.parse(
        df, coordinates={"x": "x", "y": "y"},
        transformations=dict(get_transformation(tr_of, get_all=True)))

    # spatialdata will not overwrite an element inside the store it was read from
    with_disk = set(sdata.elements_paths_on_disk())
    if any(p.endswith("/" + a.out_points) or p == a.out_points for p in with_disk):
        sdata.delete_element_from_disk(a.out_points)
    sdata.write_element(a.out_points, overwrite=True)

    print(json.dumps({"ok": True, "nuclei": int(xy.shape[0]), "image": key, "frame": frame,
                      "um_per_pixel": scale,
                      "model": "labels-npy" if a.labels_npy else model,
                      "points": a.out_points}, indent=1))


if __name__ == "__main__":
    main()
