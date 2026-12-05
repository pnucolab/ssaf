#!/usr/bin/env python3
"""Identify the platform of a raw dataset directory and what it contains, without loading it.

Standard library only (h5py-free, no spatialdata): run it with any python3.

    inspect_dataset.py <dataset_path> [--gpus]

Prints JSON:
  platform      xenium | merscope | cosmx | visiumhd | stereoseq | unknown
  supported     false when the layout cannot be read by spatialdata_io (with 'problem')
  dimensions    the dimensions this platform can run in
  zstack        true when a morphology z-stack was found, which is what the 2D/3D question needs
  files         the platform files that decide the questions (images, z-stack, nuclei, ...)
  hints         pre-filled answers (dataset_id, fullres image, FOV count, stains, ...)
  size_gb       total size of the directory
  gpus          (with --gpus) from nvidia-smi; note that CUDA device order in PyTorch can differ
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path


def _size_gb(p: Path) -> float:
    tot = 0
    for f in p.rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                tot += f.stat().st_size
        except OSError:
            pass
    return round(tot / 2**30, 2)


def _first(p: Path, *patterns):
    for pat in patterns:
        hit = sorted(p.glob(pat))
        if hit:
            return hit[0]
    return None


def xenium(p: Path) -> dict | None:
    if not (p / "experiment.xenium").exists():
        return None
    stack = p / "morphology.ome.tif"
    focus = [str(x.relative_to(p)) for x in sorted(p.glob("morphology_focus*"))]
    exp = {}
    try:
        exp = json.loads((p / "experiment.xenium").read_text())
    except Exception:  # noqa: BLE001
        pass
    return dict(platform="xenium", supported=True, dimensions=[2, 3],
                zstack=stack.exists(),
                files=dict(transcripts=str(_first(p, "transcripts.parquet", "transcripts.csv.gz") or ""),
                           morphology_focus=focus, zstack=str(stack) if stack.exists() else None,
                           nucleus_boundaries=(p / "nucleus_boundaries.parquet").exists()),
                hints=dict(panel=exp.get("panel_name"), region=exp.get("region_name"),
                           analysis_sw_version=exp.get("analysis_sw_version")))


def merscope(p: Path) -> dict | None:
    tx = _first(p, "detected_transcripts.csv", "detected_transcripts.csv.gz")
    if tx is None:
        return None
    imgs = sorted((p / "images").glob("mosaic_*_z*.tif")) if (p / "images").is_dir() else []
    stains, planes = set(), set()
    for f in imgs:
        m = re.match(r"mosaic_(.+)_z(\d+)\.tif$", f.name)
        if m:
            stains.add(m.group(1)); planes.add(int(m.group(2)))
    return dict(platform="merscope", supported=True, dimensions=[2, 3],
                zstack=len(planes) > 1,
                files=dict(transcripts=str(tx), images=[f.name for f in imgs][:40],
                           cell_boundaries=bool(_first(p, "cell_boundaries.parquet"))),
                hints=dict(stains=sorted(stains), planes=sorted(planes),
                           region_name=p.name, slide_name=p.parent.name,
                           dataset_id_guess=f"{p.parent.name}_{p.name}",
                           z_plane_um=1.5))


def cosmx(p: Path) -> dict | None:
    tx = _first(p, "*_tx_file.csv", "*_tx_file.csv.gz")
    fovf = _first(p, "*fov_positions_file.csv", "*fov_positions_file.csv.gz")
    if tx is None or fovf is None:
        return None
    dataset_id = tx.name.split("_tx_file")[0]
    n_fov, fovs = None, []
    try:
        with open(fovf, newline="") as fh:
            rows = list(csv.DictReader(fh))
        fovs = sorted({int(float(r.get("fov") or r.get("FOV"))) for r in rows})
        n_fov = len(fovs)
    except Exception:  # noqa: BLE001
        pass
    header = []
    try:
        with open(tx, newline="") as fh:
            header = next(csv.reader(fh))
    except Exception:  # noqa: BLE001
        pass
    return dict(platform="cosmx", supported=True, experimental=True, dimensions=[2, 3],
                zstack=False,
                files=dict(transcripts=str(tx), fov_positions=str(fovf),
                           cell_composite=(p / "CellComposite").is_dir(),
                           cell_labels=(p / "CellLabels").is_dir()),
                hints=dict(dataset_id=dataset_id, n_fov=n_fov, fovs=fovs[:50],
                           transcript_columns=header, px_um_candidates=[0.12028, 0.18],
                           note="3D needs a per-FOV morphology z-stack, which the flat-file export does not contain"))


def visiumhd(p: Path) -> dict | None:
    b = p / "binned_outputs"
    if not b.is_dir():
        if (p / "outs" / "binned_outputs").is_dir():
            return dict(platform="visiumhd", supported=False,
                        problem=f"point the dataset path at {p / 'outs'}")
        return None
    bins = sorted(x.name for x in b.glob("square_*um"))
    fullres = sorted(str(x) for x in list(p.glob("*.btf")) + list(p.glob("*tissue_image*.tif*"))
                     + list(p.parent.glob("*.btf")))
    return dict(platform="visiumhd", supported="square_002um" in bins, dimensions=[2], zstack=False,
                problem=None if "square_002um" in bins else "no binned_outputs/square_002um",
                files=dict(bins=bins, fullres_image_candidates=fullres),
                hints=dict(fullres_image_file=fullres[0] if fullres else None,
                           nuclei="none shipped: a nucleus segmentation (e.g. StarDist/ENACT) is needed for segmentation"))


def stereoseq(p: Path) -> dict | None:
    legacy = (p / "03.register").is_dir() and (p / "04.tissuecut").is_dir()
    flat_gef = sorted(p.glob("*.tissue.gef")) + sorted(p.glob("*.cellbin.gef"))
    if not legacy and not flat_gef:
        return None
    if not legacy:
        return dict(platform="stereoseq", supported=False,
                    problem="SAW output with every file in one directory (*.tissue.gef, *_regist.tif). "
                            "spatialdata_io.stereoseq reads only the numbered SAW layout "
                            "(02.count/, 03.register/, 04.tissuecut/, 041.cellcut/, 051.cellcluster/).",
                    files=dict(gef=[x.name for x in flat_gef]))
    need = {"03.register": "*_regist.tif", "04.tissuecut": "*.gef", "041.cellcut": "*.cellbin.gef",
            "051.cellcluster": "*cell.cluster.h5ad"}
    missing = [f"{d}/{pat}" for d, pat in need.items() if not list((p / d).glob(pat))]
    regist = sorted(x.name for x in (p / "03.register").glob("*_regist.tif"))
    gef = sorted((p / "04.tissuecut").glob("*.gef"))
    return dict(platform="stereoseq", supported=not missing,
                problem=("missing " + ", ".join(missing)) if missing else None,
                dimensions=[2], zstack=False,
                files=dict(regist=regist, tissuecut=[x.name for x in gef]),
                hints=dict(dataset_id=(gef[0].name.split(".")[0] if gef else None),
                           ssdna=[r for r in regist if "HE_" not in r],
                           he=[r for r in regist if "HE_" in r]))


# The detectors, in the order they are tried, defined once. make_batch.py walks a tree with the
# same set and used to carry its own copy of this tuple, which is one list for a new platform to be
# added to and one for it to be forgotten in.
DETECTORS = (xenium, merscope, cosmx, visiumhd, stereoseq)


def detect_at(p: Path) -> dict | None:
    for fn in DETECTORS:
        try:
            rep = fn(p)
        except Exception:  # noqa: BLE001
            rep = None
        if rep:
            return rep
    return None


def gpus() -> list:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        out = []
        for line in r.stdout.strip().splitlines():
            i, name, tot, used, util = [x.strip() for x in line.split(",")]
            out.append(dict(nvidia_smi_index=int(i), name=name, total_mib=int(tot), used_mib=int(used),
                            util_pct=int(util)))
        return out
    except Exception:  # noqa: BLE001
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--gpus", action="store_true")
    ap.add_argument("--no-size", action="store_true", help="skip the directory size walk")
    a = ap.parse_args()
    p = a.path.expanduser().resolve()
    if not p.is_dir():
        print(json.dumps({"platform": "unknown", "supported": False, "problem": f"{p} is not a directory"}))
        sys.exit(1)
    rep = detect_at(p)
    # A dataset that arrived as a zip usually sits one directory below the path the user gives:
    # unzipping x.zip makes x/x/, and a zip made on macOS leaves a __MACOSX/ beside it. Nothing
    # about that is the user's mistake, and "no layout recognised" is a poor answer to it -- so
    # look one level down before giving up. Every later stage takes its dataset path from the
    # `path` field below, so correcting it here corrects the whole run.
    nested = []
    if not rep:
        try:
            subs = [d for d in sorted(p.iterdir())
                    if d.is_dir() and d.name != "__MACOSX" and not d.name.startswith(".")]
        except OSError:
            subs = []
        nested = [(d, r) for d in subs for r in (detect_at(d),) if r]
    if len(nested) == 1:
        d, rep = nested[0]
        rep["given_path"] = str(p)
        rep["note"] = (f"the path given holds no dataset of its own; the vendor files are one "
                       f"level down, in {d.name}/. This report is for that directory, and every "
                       f"path in it -- `path` included -- is the one to use from here on.")
        p = d
    rep = rep or {"platform": "unknown", "supported": False,
                  "problem": "no Xenium / MERSCOPE / CosMx / Visium HD / Stereo-seq layout recognised"
                             + (f", here or in any one subdirectory ({len(nested)} of them hold a "
                                f"dataset each, so this path is a COLLECTION, not a dataset -- "
                                f"make_batch.py is what runs several)" if len(nested) > 1 else ""),
                  "listing": sorted(x.name for x in p.iterdir())[:60]}
    if len(nested) > 1:
        rep["datasets_below"] = [str(d) for d, _ in nested]
    rep["path"] = str(p)
    if not a.no_size:
        rep["size_gb"] = _size_gb(p)
    if a.gpus:
        rep["gpus"] = gpus()
        rep["gpu_note"] = ("CUDA device numbers in PyTorch follow PCI bus order and may differ from "
                           "nvidia-smi's. `bootstrap.py --check --json` lists torch's own order, and "
                           "that is the numbering the GPU question must offer.")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
