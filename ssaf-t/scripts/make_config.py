#!/usr/bin/env python3
"""Build a run's configuration, and resolve the questions that produce it.

Standard library only: run it with any python3.

    make_config.py --questions --inspect inspect.json [--answers answers.json]
                   [--phase STAGE]
    make_config.py --inspect inspect.json --answers answers.json --out RUN_DIR/run.json
    make_config.py --modules [--species mouse]

--questions   the question rounds to put to the user, already resolved against this dataset: the
              ones with no meaning in this configuration dropped, the ones ALREADY PUT TO THE USER
              (answers.json '_asked') dropped, EVERY OTHER QUESTION ASKED, and OPTION 1 OF EVERY
              QUESTION READ OUT OF THE CONFIGURATION THAT WOULD ACTUALLY RUN. questions.json holds
              no defaults of its own for exactly this reason -- there is no second copy of a value
              to fall out of step with platform_defaults.json.
              --phase names the STAGE: each stage's questions are put to the user immediately
              before that stage runs, so an answer is given with the previous stage's result in
              front of them -- the anchor figure before clustering, the label counts before
              segmentation. Some questions cannot be asked any earlier anyway, segment's
              exclude_celltypes among them: its options are the annotation's own labels.
--out         merge the answers over the platform defaults, validate, and write run.json. Exit 2 on
              invalid answers, with the reasons on stdout.
--modules     the knowledge-graph modules the annotation can serve, for the tissue question.

answers.json holds only what the user chose; anything absent keeps its platform default. Keys:

  run_dir, python, dimension (2|3), species, organ, condition, gpu_device ("cuda:0" | null = CPU),
  ncores, and per-section overrides, each a dict merged over the default section:
  load, zstack, tile, image, panel, vf, downsample, cluster, annotate, map, filter, segment
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULTS = json.loads((HERE / "platform_defaults.json").read_text())
QUESTIONS = json.loads((HERE / "questions.json").read_text())
SECTIONS = ("load", "zstack", "tile", "image", "panel", "vf", "downsample", "cluster", "annotate",
            "map", "filter", "segment")
# Nucleus segmenters segment_nuclei.py can install and run. Baysor is deliberately absent: it
# segments cells from transcripts and yields no nuclei, so it cannot seed this watershed.
SEGMENTERS = ("cellpose", "stardist", "mesmer")
NUCLEI_SOURCES = ("vendor", *SEGMENTERS, "file", "none")


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def dig(cfg: dict, dotted: str):
    """A dotted key as the question files write it ('downsample.n_samples'), or None when the run
    carries no such value -- which is how a question that names no configuration key (the tissue, the
    platform-specific input group) is recognised."""
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None, False
        node = node[part]
    return node, True


# ------------------------------------------------------------------------------------------- build
def build(inspect: dict, answers: dict) -> dict:
    plat = inspect["platform"]
    if plat not in DEFAULTS["platforms"]:
        raise ValueError(f"unsupported platform {plat!r}")
    P = DEFAULTS["platforms"][plat]
    dim = int(answers.get("dimension", P["default_dimension"]))
    run_dir = answers.get("run_dir")
    cfg = {
        "platform": plat,
        "regime": P["regime"],
        "dimension": dim,
        "dataset_path": inspect["path"],
        "run_dir": str(Path(run_dir).expanduser().resolve()) if run_dir else "",
        "python": answers.get("python", ""),
        "species": answers.get("species", ""),
        "organ": answers.get("organ", ""),
        "condition": answers.get("condition", "normal"),
        "gpu_device": answers.get("gpu_device", "cuda:0"),
        "ncores": int(answers.get("ncores", DEFAULTS["common"]["ncores"])),
        "ssaft_requires": DEFAULTS["ssaft_requires"],
        "cellman_server": DEFAULTS["cellman_server"],
        # Recorded, never inferred: `udir` reads this and nothing else decides it. A CosMx slide
        # that happened to hold one FOV would otherwise be laid out differently from the next one.
        "units_dir": plat == "cosmx",
    }
    for s in SECTIONS:
        base = merge(DEFAULTS["common"].get(s, {}), P.get(s, {}))
        # A section may write its defaults per dimension, under "2" / "3" keys alongside the ones
        # that do not vary. Only `stages` and `downsample` do; tiling does not, and is off by
        # default in both dimensions.
        if any(k.isdigit() for k in base):
            base = merge({k: v for k, v in base.items() if not k.isdigit()},
                         base.get(str(dim)) or base.get(str(P["default_dimension"])) or {})
        cfg[s] = merge(base, answers.get(s, {}))
    # The z-stack source has to reach ssaft as a path it can open. The platform defaults name it
    # relative to the dataset ("morphology.ome.tif"), which reads naturally and is wrong by the
    # time ssaft gets it: ssaft does not join it to the dataset directory, so a run started from
    # anywhere else dies with FileNotFoundError in the zstack stage having written nothing.
    # inspect.json already measured the real path, so prefer that and fall back to joining.
    src = cfg.get("zstack", {}).get("source")
    if src and not Path(src).is_absolute():
        found = (inspect.get("files") or {}).get("zstack")
        if found and "{" not in src:          # a pattern like mosaic_{stain}_z*.tif is not a file
            cfg["zstack"]["source"] = str(found)
        else:
            cfg["zstack"]["source"] = str(Path(inspect["path"]) / src)

    if cfg["regime"] == "count" and "bin_size" in cfg["load"]:
        cfg["vf"]["bin_um"] = float(cfg["load"]["bin_size"])      # the blur raster is the bin grid

    # segment.nuclei_source is the question; these follow from it, so that the one answer settles
    # whether cells are cut at all, what seeds them, and whether a nucleus segmentation has to run.
    seg = cfg["segment"]
    src = seg.get("nuclei_source", "vendor")
    seg["enabled"] = src != "none"
    if src in SEGMENTERS:
        seg["nuclei"] = "ssaft_nuclei"                 # what segment_nuclei.py writes
        seg.setdefault("nuclei_model", None)
    elif src == "file":
        seg["nuclei"] = "file"
    elif src == "vendor":
        seg["nuclei"] = P.get("segment", {}).get("nuclei", "auto")

    stages = list(P["stages"].get(str(dim)) or P["stages"][str(P["default_dimension"])])
    if "tile" in stages and not cfg["tile"].get("enabled"):
        stages.remove("tile")
    if "segment" in stages and not cfg["segment"].get("enabled", True):
        stages.remove("segment")
    if "segment" in stages and src in SEGMENTERS:
        stages.insert(stages.index("segment"), "nuclei")   # its own stage: its own log, and re-runnable
    cfg["stages"] = stages
    return cfg


# ---------------------------------------------------------------- the run directory's layout
# THE definition of where a unit's files are. A dozen call sites used to assemble this path
# themselves -- and two of them were missed on the first sweep for spelling it with single quotes,
# which is the point: the way that fails is quiet. A missed one reads a directory that does not
# exist, finds no *_annotated.h5ad, and reports a finished stage as not yet run.
#
# A unit is one section. Only CosMx has more than one -- one per FOV, named by the data -- so only
# CosMx needs a `units/` namespace to keep FOV names away from run.json, state.json and cellman/.
# Everywhere else the run has exactly one unit and naming it buys nothing, so its files sit in the
# run directory itself.


def udir(cfg: dict, unit: str = "sample") -> Path:
    """The directory holding one unit's files. Creates nothing."""
    root = Path(cfg["run_dir"])
    nested = root / "units" / unit
    # A run started under the older layout keeps it: the scripts are updated by `git pull` while a
    # run is in progress, and a resumed run must not go looking in a directory it never wrote.
    return nested if cfg.get("units_dir") or nested.exists() else root


def unit_dirs(run_dir: Path) -> list[Path]:
    """Every directory that could hold a unit's files, for callers that have no run.json in hand
    and must glob across units they cannot name."""
    run_dir = Path(run_dir)
    nested = sorted(d for d in (run_dir / "units").glob("*") if d.is_dir()) \
        if (run_dir / "units").is_dir() else []
    return nested or [run_dir]


def cls_h5ad(cfg: dict, unit: str = "sample") -> Path:
    """The clustered anchors the annotation reads."""
    return udir(cfg, unit) / f"{cfg['species']}_{cfg['organ']}_cls.h5ad"


# Run-directory size as a multiple of the dataset's own size. Only the Xenium 3D figure is a
# direct measurement -- a 1.10 GB crop produced a 5.48 GB run directory -- and the others are
# rough. They are multiples rather than constants because the constants they replaced (2.3 / 43 /
# 60 GB) were taken on full sections and quoted unchanged on crops, telling someone with a 3.3 GB
# input to find 60 GB of disk. inspect_dataset.py has always measured the real size and nothing
# read it; this is what reads it.
RUN_DIR_MULTIPLE = {("xenium", 2): 2.0, ("xenium", 3): 5.0, ("visiumhd", 2): 4.0}
RUN_DIR_MULTIPLE_DEFAULT = {2: 3.0, 3: 5.0}


def dir_size_gb(path: Path) -> float:
    """What the directory holds right now, in GB. Unreadable entries count as nothing."""
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total / 2**30


def disk_note(cfg: dict, inspect: dict) -> str | None:
    """One line about the space the run STILL needs, or None when it cannot be worked out.

    The estimate is the size of the FINISHED run directory, so what is already written comes off
    the estimate, not off the free space. Comparing the whole estimate with the free space at a
    later stage counts the finished stages twice and calls a run that fits NOT ENOUGH.
    """
    size = inspect.get("size_gb")
    if not size or not cfg.get("run_dir"):
        return None
    mult = RUN_DIR_MULTIPLE.get((cfg["platform"], cfg["dimension"]),
                                RUN_DIR_MULTIPLE_DEFAULT.get(cfg["dimension"], 3.0))
    need = size * mult
    run_dir = Path(cfg["run_dir"])
    written = dir_size_gb(run_dir) if run_dir.exists() else 0.0
    left = max(need - written, 0.0)
    where = run_dir
    while not where.exists() and where != where.parent:
        where = where.parent
    try:
        free = shutil.disk_usage(where).free / 2**30
    except OSError:
        return f"run directory: about {need:.0f} GB estimated ({size:.1f} GB dataset x {mult:g})"
    msg = f"run directory: about {need:.0f} GB estimated ({size:.1f} GB dataset x {mult:g})"
    if written >= 0.1:
        msg += f", {written:.1f} GB of it already written, so about {left:.0f} GB to go"
    msg += f", {free:.0f} GB free on {where}"
    if free < left:
        msg += ("  -- NOT ENOUGH. Choose another location, or free space before "
                + ("continuing." if written >= 0.1 else "starting."))
    return msg


def validate(cfg: dict, inspect: dict) -> list[str]:
    errs = []
    if not cfg["run_dir"]:
        errs.append("run_dir: no output directory was chosen")
    if not cfg["python"]:
        errs.append("python: no interpreter was chosen; run bootstrap.py first")
    if not cfg["species"] or not cfg["organ"]:
        errs.append("species / organ: the annotation needs a tissue")
    if cfg["dimension"] not in DEFAULTS["platforms"][cfg["platform"]]["dimensions"]:
        errs.append(f"dimension: {cfg['platform']} cannot run in {cfg['dimension']}D")
    if cfg["dimension"] == 3 and "zstack" in cfg["stages"]:
        # 3D is the default on every transcript platform, so this is the check that stops a run
        # the dataset cannot support. A platform default source ("morphology.ome.tif") is a
        # filename the loader resolves against the dataset, not evidence the file is there --
        # inspect's `zstack` flag is. A path the user typed is trusted even when inspect found
        # nothing, which is how CosMx (whose flat-file export ships no stack) runs in 3D.
        src = cfg["zstack"].get("source")
        if not src:
            errs.append("zstack.source: a 3D run needs the morphology z-stack")
        elif not inspect.get("zstack") and not Path(src).expanduser().is_file():
            errs.append(f"zstack.source: no morphology z-stack was found in this dataset and "
                        f"{src!r} is not a file, so it cannot run in 3D -- choose 2D, or give the "
                        f"path to a stack")
    seg = cfg["segment"]
    if seg.get("nuclei_source") not in NUCLEI_SOURCES:
        errs.append(f"segment.nuclei_source: {seg.get('nuclei_source')!r} is not one of "
                    f"{', '.join(NUCLEI_SOURCES)}")
    if seg.get("nuclei_file_frame") not in ("image", "um"):
        errs.append(f"segment.nuclei_file_frame: {seg.get('nuclei_file_frame')!r} is not image or um "
                    f"(which element's transformation a supplied polygon file is read in)")
    if seg.get("nuclei_frame") not in (None, "intrinsic", "global"):
        errs.append(f"segment.nuclei_frame: {seg.get('nuclei_frame')!r} is not intrinsic, global or "
                    f"null (ssaft's own frame override; null lets it pick)")
    ex = seg.get("exclude_celltypes")
    if ex is not None and not (isinstance(ex, list) and all(isinstance(v, (str, int)) for v in ex)):
        errs.append("segment.exclude_celltypes: a list of cell-type names or ids, or null")
    if "segment" in cfg["stages"] and seg.get("nuclei") == "file" and not seg.get("nuclei_file"):
        errs.append("segment.nuclei_file: this platform ships no nuclei, so segmentation needs a "
                    "polygon file (or switch segmentation off)")
    if seg.get("seed_rule") not in ("majority", "midplane", "all"):
        errs.append(f"segment.seed_rule: {seg.get('seed_rule')!r} is not majority / midplane / all")
    col = cfg["map"].get("column")
    if col not in ("cellman_annotation", "cellman_free_annotation"):
        errs.append(f"map.column: {col!r} is not cellman_annotation (the autonomous run) or "
                    f"cellman_free_annotation (what CeLLMan's interactive phase writes)")
    rev = cfg["map"].get("revision") or ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", rev):
        errs.append(f"map.revision: {rev!r} is not a plain directory name")
    ref = cfg["annotate"]
    if ref.get("reference_h5ad") and not ref.get("reference_column"):
        errs.append("annotate.reference_column: a reference h5ad needs the column holding its labels")
    if int(ref.get("replicates", 3)) == 2:
        errs.append("annotate.replicates: 2 judges have no majority. Use 3 (the default) or 1.")
    if cfg["dataset_path"] != inspect["path"]:
        errs.append("dataset_path: the inspection and the answers describe different datasets")
    return errs


def pending_stages(inspect: dict, answers: dict) -> set:
    """The stages that still have questions nobody has been asked yet.

    The summary table is shown before the run starts, when only the setup round has happened. Every
    other section in it is a platform default the user has not seen a question about, and printing
    those next to the settled ones reads as "all of this is decided" -- which is how someone ends up
    believing they chose a value they were never offered."""
    out = set()
    for ph in {q.get("phase", "setup") for q in QUESTIONS["questions"]} - {"setup"}:
        if any(r["questions"] for r in resolve_questions(inspect, answers, ph)["rounds"]):
            out.add(ph)
    return out


# The phases --phase accepts, read off questions.json rather than listed again here: a question
# given a new phase is otherwise rejected by argparse, which is how `map` was unreachable from the
# command line while every other part of the machinery already knew about it.
STAGE_ORDER = ["setup", "load", "zstack", "tile", "panel_vf", "downsample", "cluster", "annotate",
               "map", "filter", "nuclei", "segment"]
PHASES = sorted({q.get("phase", "setup") for q in QUESTIONS["questions"]},
                key=lambda ph: (STAGE_ORDER.index(ph) if ph in STAGE_ORDER else len(STAGE_ORDER), ph))


# Which config section each stage's questions write into, where the names differ.
STAGE_SECTIONS = {"downsample": ("downsample", "image", "vf", "panel"), "tile": ("tile",),
                  "cluster": ("cluster",), "filter": ("filter",), "annotate": ("annotate",),
                  "segment": ("segment",), "map": ("map",)}


def summary(cfg: dict, pending: set | None = None) -> str:
    rows = [("platform", f"{cfg['platform']} ({cfg['regime']}, {cfg['dimension']}D)"),
            ("dataset", cfg["dataset_path"]),
            ("run directory", cfg["run_dir"]),
            ("tissue", f"{cfg['species']}, {cfg['organ']}"
                       + (f", {cfg['condition']}" if cfg["condition"] != "normal" else "")),
            ("environment", cfg["python"]),
            ("device", cfg["gpu_device"] or "CPU"),
            ("stages", " -> ".join(cfg["stages"]))]
    held: set = set()
    for s in ("zstack", "tile", "panel", "vf", "downsample", "cluster", "map", "filter", "annotate",
              "segment"):
        if s not in cfg or (s in ("tile", "segment", "zstack") and s not in cfg["stages"]):
            continue
        # 'verified' records which published run a default block came from. It is provenance, not a
        # parameter, so it stays out of the table the user confirms.
        vals = {k: v for k, v in cfg[s].items()
                if not k.startswith("_") and not k.isdigit() and k != "verified"}
        if not vals:
            continue
        # A section whose questions have not been put to the user yet is NOT part of the
        # configuration they are about to approve, and printing its values here reads as though it
        # were -- someone sees `replicates=3` above a Start button and believes they chose it.
        # Name the stage instead, and show the values when the question is actually asked.
        if any(s in STAGE_SECTIONS.get(st, ()) for st in (pending or ())):
            held.add(s)
            continue
        rows.append((s, ", ".join(f"{k}={v}" for k, v in vals.items())))
    w = max(len(k) for k, _ in rows)
    out = "\n".join(f"  {k.ljust(w)}  {v}" for k, v in rows)
    if held:
        out += ("\n\n  Not settled yet: " + ", ".join(sorted(held))
                + ".\n  You are asked about each of those immediately before its stage runs.")
    return out


# --------------------------------------------------------------------------------------- questions
def applies(q: dict, cfg: dict) -> bool:
    for field, want in (q.get("ask_when") or {}).items():
        if field == "segment":
            got = ("segment" in cfg["stages"])
        else:
            got, _ = dig(cfg, field)
        if isinstance(want, list):
            if got not in want:
                return False
        elif got != want:
            return False
    return True


def _scale(default, factor):
    """An alternative written as a multiple of the default, which is how a question avoids repeating
    a per-platform value. Integers stay integers, rounded half up rather than to even so that the
    label a user sees does not depend on which way Python happens to break the tie."""
    if default is None or isinstance(default, bool) or not isinstance(default, (int, float)):
        return None
    v = default * factor
    return max(1, int(v + 0.5)) if isinstance(default, int) else round(v, 3)


def resolve_questions(inspect: dict, answers: dict, phase: str = "setup") -> dict:
    cfg = build(inspect, answers)
    base = DEFAULTS["docs_base"]
    out: dict[int, list] = {}
    # EVERY question is put to the user. What ends the loop is having ASKED a question, not having a
    # value for it: `_asked` lists the keys already put to them, and only those are dropped. An
    # answer that arrived any other way -- stated in the request, read off the dataset, carried by a
    # platform default -- becomes option 1 of the question, which is still asked. Suppressing those
    # is what used to make a run settle a frame or a tissue the user never saw a question about, and
    # a value nobody was shown is a value nobody agreed to.
    asked = set(answers.get("_asked") or [])

    for q in QUESTIONS["questions"]:
        key = q["key"]
        # Two questions may write the SAME answer key and still be two questions -- the nuclei source
        # settles whether a segmenter runs at all, and the follow-up settles which one. 'id' keeps
        # them apart in `_asked`, so answering one does not retire the other.
        qid = q.get("id", key)
        if q.get("phase", "setup") != phase:
            continue
        # `applies` is the one remaining reason a question does not appear, and it is not a skip:
        # ask_when encodes the questions that have no meaning in this configuration -- the 2D/3D
        # frame on a platform that only does 2D, the 3D watershed's seed plane in a 2D run, a size
        # cap in the unit of the other dimension, segmentation parameters when segmentation is off.
        # 'ask_after' is a hard ordering: this question may not share an AskUserQuestion call with
        # the one it names, because both write the same answer key and the later write would silently
        # overwrite the earlier. It appears only once that question has been asked and recorded.
        if q.get("ask_after") and q["ask_after"] not in asked:
            continue
        if qid in asked or not applies(q, cfg):
            continue
        default, is_cfg_key = dig(cfg, key)
        item = {"key": key, "header": q["header"], "title": q["title"],
                "doc_url": base + DEFAULTS["docs"][q["doc"]] if q.get("doc") else None}
        if qid != key:
            # The caller records what it asked under this, not under 'key': two questions share the
            # key, and recording the key would retire both and leave the second asked forever.
            item["id"] = qid
        if q.get("runtime"):
            item["runtime"] = q["runtime"]

        unit = (" " + q["unit"]) if q.get("unit") else ""
        options = []
        # Option 1 exists only where the run actually carries a value for this key. The tissue, the
        # environment, the output directory and the platform-specific input group name no settable
        # default -- their options are built from the dataset and the host, per 'runtime'.
        if is_cfg_key and default != "":
            # 'default_label' may be a map from the stringified value to its label, because several
            # of these defaults differ by platform or dimension (otsu_mult is None on Xenium 2D and
            # 0.6 on 3D; segment is on for Xenium and off for Visium HD). A label that did not
            # follow the value would read as a flat contradiction of it.
            lab = q.get("default_label")
            if isinstance(lab, dict):
                lab = lab.get(json.dumps(default), None)
            options.append({"value": default, "default": True, "why": q.get("default_why", ""),
                            "label": lab or f"{default}{unit}"})
        for alt in q.get("alternatives") or []:
            value = _scale(default, alt["factor"]) if "factor" in alt else alt.get("value")
            if "factor" in alt and value is None:
                continue                       # no numeric default to scale
            if options and value == options[0]["value"]:
                continue                       # the platform default already is this alternative
            o = {"value": value, "label": alt.get("label", f"{value}{unit}"), "why": alt["why"]}
            if alt.get("sets"):
                o["sets"] = alt["sets"]
            options.append(o)
        if options:
            item["options"] = options
        out.setdefault(int(q["round"]), []).append(item)

    # At most 4 questions per AskUserQuestion call, and otherwise as few calls as possible. `round`
    # orders the questions within the stage; it does NOT force a call boundary. It used to, from
    # when every question was asked before the run and the rounds were the whole conversation --
    # keeping that here would ask a stage's two remaining questions in two separate prompts.
    ordered = [q for n in sorted(out) for q in out[n]]
    rounds = [{"round": i + 1, "questions": ordered[i * 4:(i + 1) * 4]}
              for i in range((len(ordered) + 3) // 4)]
    return {"platform": cfg["platform"], "regime": cfg["regime"], "dimension": cfg["dimension"],
            "phase": phase, "rounds": rounds}


# ----------------------------------------------------------------------------------------- modules
def modules(server: str, species: str | None) -> dict:
    """The (species, organ) modules the knowledge graph serves, for the tissue question.

    The endpoint takes no parameters -- it returns every wing whatever is asked of it -- so --species
    filters here. This only lists what exists; turning a user's free text into a module is CeLLMan's
    job, and the skill asks `helper.py resolve-module` for that rather than guessing from this list.
    """
    with urllib.request.urlopen(server.rstrip("/") + "/modules", timeout=30) as r:
        payload = json.loads(r.read().decode())
    wings = payload.get("wings", payload) if isinstance(payload, dict) else payload
    if species:
        want = {"mouse": "mouse", "mus musculus": "mouse", "mm": "mouse",
                "human": "human", "homo sapiens": "human", "hs": "human"}.get(
                    species.strip().lower(), species.strip().lower())
        wings = [w for w in wings if str(w.get("species")) == want]
    wings.sort(key=lambda w: (str(w.get("species")), str(w.get("organ"))))
    return {"count": len(wings), "species": sorted({str(w.get("species")) for w in wings}),
            "wings": [{k: w.get(k) for k in ("species", "organ", "n_terms", "last_updated")}
                      for w in wings]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--questions", action="store_true")
    ap.add_argument("--phase", default="setup",
                    choices=PHASES,
                    help="the STAGE whose questions to return. They are asked immediately before "
                         "that stage runs, so each answer is given with the previous stage's result "
                         "already on screen. setup is what has to be settled before anything runs: "
                         "the environment, the output directory, the frame and the tissue "
                         "(species/organ is read by select_gene_panel during downsample, so it "
                         "cannot wait for the annotation)")
    ap.add_argument("--modules", action="store_true")
    ap.add_argument("--species")
    a = ap.parse_args()

    if a.modules:
        print(json.dumps(modules(DEFAULTS["cellman_server"], a.species), indent=1))
        return
    if not a.inspect:
        ap.error("--inspect is required")
    inspect = json.loads(a.inspect.read_text())
    answers = json.loads(a.answers.read_text()) if a.answers and a.answers.exists() else {}

    if a.questions:
        print(json.dumps(resolve_questions(inspect, answers, a.phase), indent=1))
        return

    cfg = build(inspect, answers)
    errs = validate(cfg, inspect)
    if errs:
        print("The answers are not yet a runnable configuration:")
        for e in errs:
            print(f"  - {e}")
        raise SystemExit(2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(cfg, indent=1))
    print(summary(cfg, pending_stages(inspect, answers)))
    note = disk_note(cfg, inspect)
    if note:
        print(note)


if __name__ == "__main__":
    main()
