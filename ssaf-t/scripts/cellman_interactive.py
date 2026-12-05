#!/usr/bin/env python3
"""Prepare a finalized annotation for another, user-directed round, and print the prompt for it.

Standard library only: run it with any python3.

    cellman_interactive.py --config RUN_DIR/run.json --unit sample --request "<what the user asked>"
    cellman_interactive.py --config RUN_DIR/run.json --unit sample --finish --request "<the same>"
    cellman_interactive.py --config RUN_DIR/run.json --unit sample --status

--finish runs AFTER the refinement and decides whether anything actually changed. Only then does it
allocate the next figure directory. Run that one with the SSAF-T environment's Python; the other two
need only the standard library.

CeLLMan's autonomous annotation ends at `finalize`, and everything after that is the **interactive
phase**: the user asks in their own words, and the same method (subcluster / re-judgement by R1-R8)
answers it. This script does the two things the orchestrator cannot guess, and then gets out of the
way.

**1. It restores the work files.** `finalize` packs the round profiles, `_annotate_state.json` and
`_annotate_decisions.json` into `annotation_artifacts.tar.gz` and DELETES the originals, so the
engine cannot run again until they are back. It unpacks only the files that are missing, and it
never re-archives: re-running `tar czf` over a finalized directory overwrites the archive with a
shell of itself (19 MB to 59 KB in the case this rule comes from), losing the per-round profiles and
with them any possibility of resuming.

**2. It says what a refinement costs downstream.** An interactive `finalize` writes
`cellman_free_annotation` and leaves `cellman_annotation` untouched, so nothing already computed is
destroyed -- but a map built from the old column no longer matches the new one. Mapping the refined
annotation means `map.column = cellman_free_annotation` in run.json and a re-run from `map`.

**3. It decides whether a refinement produced anything.** A request can legitimately end in "no, that
cell type is not there", and that is an answer, not a result: nothing moved, so there is nothing new
to draw. `--finish` compares the refined column against the annotation the last figures were drawn
from, and allocates `plots/revision_NN/` only when the labels actually differ. Each refinement that
changes something therefore gets exactly one directory, in order, and one that changes nothing gets
none.

It does NOT run the annotation. The orchestrator spawns `annotate-lead` with the prompt printed
here, in the FOREGROUND and in its own session. That is allowed where the autonomous run is not: the
autonomous run needs the lead to spawn three judges, which a subagent cannot do, whereas the
interactive phase has no judges -- they finished at finalize -- so nothing nests.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout, defined once

# What finalize archives and deletes. Anything missing from here is restored from the tarball.
WORK = ("_annotate_state.json", "_annotate_decisions.json", "_annotate_violations.json")
WORK_GLOBS = ("cluster_gene_profiles_round*.json",)
# What finalize leaves behind, and what the interactive phase reads before it asks anything.
RESULT = ("celltype_markers.yaml", "annotation_rationale.md", "expert_judgment_annotation.csv",
          "consensus_report.md", "celltype_confidence.csv")

PROMPT = """/annotate-mode Continue the finished annotation below. This is the INTERACTIVE PHASE (SKILL.md
section 8), not a new run: the autonomous rounds and the judges are done, `cellman_annotation` is
final, and you are answering ONE request from the user with targeted work.

- out            : {out}
- input          : {cls}
- annotated h5ad : {annotated}
- tissue         : {tissue}
- virtual env    : {venv}
- cluster column : cellman_annotation
- note           : {note}

The user asks, in their own words:

    {request}

Rules for this phase, from the skill:
- Read `annotation_rationale.md` and, where it exists, `consensus_report.md` BEFORE touching the
  engine. The consensus report is the list of leaves the three judges disagreed on, and a review
  starts there rather than at the biggest cluster.
- Every refinement is the same method -- `subcluster` (with `--candidates` when the user named the
  types) and re-judgement by R1-R8. Never force-fit, and never manufacture a positive to satisfy the
  request: if the type the user is asking about is not above background anywhere, say exactly that.
- Finalize with `--column cellman_free_annotation`. `cellman_annotation` stays as it is; the refined
  labels are a second column, so nothing already mapped is destroyed.
- The work files have been restored from `annotation_artifacts.tar.gz`. Do NOT re-archive the out
  directory -- `tar czf` over it would overwrite that archive with a shell of itself and make any
  further round impossible.
- Answer in English, however the request was written.

End with what changed: which leaves you touched, which labels moved and which did not, and anything
the evidence refused to support.
"""


def restore(out: Path) -> dict:
    """Put back only what is missing. Never writes the archive."""
    arc = out / "annotation_artifacts.tar.gz"
    present = {p.name for p in out.glob("*")}
    missing = [n for n in WORK if n not in present]
    if not any(out.glob(WORK_GLOBS[0])):
        missing.append(WORK_GLOBS[0])
    if not missing:
        return {"restored": [], "note": "the work files are already in place"}
    if not arc.exists():
        return {"restored": [], "error": f"{arc.name} is missing and so are {missing}; this run "
                                        f"cannot be continued, only annotated again from init"}
    got = []
    with tarfile.open(arc, "r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if not m.isfile():
                continue
            if name in WORK or name.startswith("cluster_gene_profiles_round"):
                if name in present:
                    continue
                m.name = name                      # flatten; the archive may carry a leading ./
                tar.extract(m, out, filter="data")
                got.append(name)
    return {"restored": got, "note": f"restored from {arc.name}; do not re-archive this directory"}


def label_sha(values) -> str:
    import hashlib
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def revisions(plots: Path) -> list[Path]:
    return sorted((d for d in plots.glob("revision_*") if (d / "revision.json").exists()),
                  key=lambda d: d.name)


def finish(cfg, udir: Path, out: Path, request: str | None) -> dict:
    """Did the refinement change the labels, and if so, where do its figures go?"""
    import anndata as ad
    h5 = sorted(out.glob("*_annotated.h5ad"))[0]
    adata = ad.read_h5ad(h5, backed="r")
    obs = adata.obs
    if "cellman_free_annotation" not in obs:
        return {"changed": False,
                "why": "the h5ad carries no cellman_free_annotation, so no interactive finalize has "
                       "written one; nothing to draw"}
    cur = [str(v) for v in obs["cellman_free_annotation"]]
    cur_sha = label_sha(cur)

    plots = udir / "plots"
    prev = revisions(plots)
    if prev:
        rec = json.loads((prev[-1] / "revision.json").read_text())
        base_sha, base_name = rec["sha256"], prev[-1].name
        base_counts = rec.get("counts", {})
    else:
        base = [str(v) for v in obs["cellman_annotation"]]
        base_sha, base_name = label_sha(base), "default_annotation"
        base_counts = {k: base.count(k) for k in set(base)}
        # Record the baseline once, so the chain of revisions is auditable from the directory alone.
        d = plots / "default_annotation"
        if d.is_dir() and not (d / "revision.json").exists():
            (d / "revision.json").write_text(json.dumps(
                {"revision": "default_annotation", "column": "cellman_annotation",
                 "sha256": base_sha, "counts": base_counts}, indent=1))

    if cur_sha == base_sha:
        return {"changed": False, "compared_with": base_name,
                "why": "the refined labels are identical to the ones the last figures were drawn "
                       "from; no new directory and nothing to redraw"}

    counts = {k: cur.count(k) for k in set(cur)}
    moved = {k: [base_counts.get(k, 0), counts.get(k, 0)]
             for k in set(counts) | set(base_counts) if base_counts.get(k, 0) != counts.get(k, 0)}
    n = len(prev) + 1
    rev = plots / f"revision_{n:02d}"
    rev.mkdir(parents=True, exist_ok=True)
    (rev / "revision.json").write_text(json.dumps(
        {"revision": rev.name, "column": "cellman_free_annotation", "previous": base_name,
         "request": request, "created": _now(), "sha256": cur_sha, "counts": counts,
         "moved": moved}, indent=1))
    return {"changed": True, "revision": rev.name, "revision_dir": str(rev),
            "compared_with": base_name, "moved": moved,
            "next": [f"$PY make_plots.py --config <run.json> --unit <unit> "
                     f"--what annotation,celltypes --revision {rev.name} "
                     f"--column cellman_free_annotation",
                     f"set run.json map.column = cellman_free_annotation and map.revision = "
                     f"{rev.name}, then re-run from the map stage to put the refined labels on the "
                     f"map as well"]}


def _now():
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unit", default="sample")
    ap.add_argument("--request", default=None, help="the user's request, in their own words")
    ap.add_argument("--status", action="store_true", help="report only; restore nothing")
    ap.add_argument("--finish", action="store_true",
                    help="after a refinement: did it change anything, and where do its figures go")
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    udir = mc.udir(cfg, a.unit)
    out = udir / "annotation_out"
    if not out.is_dir():
        raise SystemExit(json.dumps({"ok": False, "error": f"{out} does not exist; the annotation has "
                                                           f"not run for this unit"}))
    anno = sorted(out.glob("*_annotated.h5ad"))
    rep = {"ok": True, "unit": a.unit, "out": str(out),
           "annotated_h5ad": str(anno[0]) if anno else None,
           "results": {n: (out / n).exists() for n in RESULT},
           "mapped_column": cfg["map"]["column"],
           "downstream": ("A refinement finalizes to cellman_free_annotation. To map it, set "
                          "map.column to cellman_free_annotation in run.json and re-run from the map "
                          "stage; the filter, nuclei and segment stages follow from it. Nothing "
                          "before map is affected, and cellman_annotation is never overwritten.")}
    if anno is None or not anno:
        raise SystemExit(json.dumps({**rep, "ok": False,
                                     "error": "no annotated h5ad: the annotation did not finalize"}))

    if a.finish:
        rep["finish"] = finish(cfg, udir, out, a.request)
        print(json.dumps(rep, indent=1))
        return
    if a.status:
        rep["work_files_present"] = all((out / n).exists() for n in WORK[:2])
        print(json.dumps(rep, indent=1))
        return
    rep["restore"] = restore(out)
    if rep["restore"].get("error"):
        raise SystemExit(json.dumps({**rep, "ok": False}))

    if a.request:
        cls = mc.cls_h5ad(cfg, a.unit)
        tissue = f"{cfg['species']}, {cfg['organ']}" + (
            f", {cfg['condition']}" if cfg.get("condition") not in (None, "normal") else "")
        note = (f"input anchors are an SSAF-T spatial vector field ({cfg['platform']}, "
                f"{cfg['dimension']}D), normalised and log1p-transformed")
        if cfg.get("gpu_device"):
            note += f"; use GPU {cfg['gpu_device']}"
        rep["prompt"] = PROMPT.format(out=out, cls=cls, annotated=anno[0], tissue=tissue,
                                      venv=str(Path(cfg["python"]).parent.parent), note=note,
                                      request=a.request.strip())
    print(json.dumps(rep, indent=1))
    if a.request:
        print("\n----- spawn annotate-lead with the prompt below -----\n")
        print(rep["prompt"])


if __name__ == "__main__":
    main()
