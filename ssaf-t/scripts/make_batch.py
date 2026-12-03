#!/usr/bin/env python3
"""Prepare a batch of datasets for run_batch.py.

Standard library only.

    make_batch.py draft --batch BATCH_DIR (--root DIR [--depth 3] | --paths LIST.txt) [--species mouse]
    make_batch.py build --batch BATCH_DIR --defaults BATCH_DIR/defaults.json

draft   finds the datasets (every directory under --root that inspect_dataset.py recognises, or the
        paths listed one per line), inspects each and writes BATCH_DIR/manifest.tsv: one row per
        dataset, in run order, with the detected platform and a guessed species/organ. Rows the user
        must look at are flagged in the 'check' column (unsupported layout, organ not guessed, ...).
        Nothing is loaded; this takes seconds per dataset.

build   turns every manifest row into BATCH_DIR/runs/<name>/run.json with make_config.py (defaults.json
        = the answers shared by all datasets; manifest columns override them per dataset; the optional
        'overrides' column holds a JSON object merged last). Prints one line per row: ok, or the
        validation errors. Rows with errors get no run.json and are skipped by run_batch.py.
        --runs-root DIR puts each run directory at DIR/<name> instead (remembered in BATCH_DIR/batch.json).

manifest.tsv columns (tab-separated; edit freely, keep the header):
  order  name  path  platform  species  organ  dimension  condition  overrides  check
Rows are run in 'order'. Delete a row, or set order to '-', to leave a dataset out.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inspect_dataset as insp        # noqa: E402
import make_config as mc              # noqa: E402

COLS = ["order", "name", "path", "platform", "species", "organ", "dimension", "condition", "overrides", "check"]
DETECTORS = (insp.xenium, insp.merscope, insp.cosmx, insp.visiumhd, insp.stereoseq)


def detect(p: Path):
    for fn in DETECTORS:
        try:
            rep = fn(p)
        except Exception:  # noqa: BLE001
            rep = None
        if rep:
            rep["path"] = str(p.resolve())
            return rep
    return None


def find_datasets(root: Path, depth: int) -> list[Path]:
    found, stack = [], [(root, 0)]
    while stack:
        d, k = stack.pop()
        if detect(d):
            found.append(d)
            continue                      # a dataset's own subdirectories are not datasets
        if k < depth:
            try:
                subs = sorted(x for x in d.iterdir() if x.is_dir() and not x.name.startswith("."))
            except OSError:
                continue
            stack.extend((s, k + 1) for s in reversed(subs))
    return found


def guess_tissue(path: str, modules: list[dict], species_default: str | None):
    toks = [t for t in re.split(r"[^a-z0-9]+", path.lower()) if t]
    joined = "_".join(toks)
    species = next((s for s in ("human", "mouse") if s in toks), None)
    if species is None and any(t in toks for t in ("hs", "hsa", "homo")):
        species = "human"
    if species is None and any(t in toks for t in ("mm", "mmu", "mus")):
        species = "mouse"
    species = species or species_default
    hits = []
    for m in modules:
        if species and m["species"] != species:
            continue
        org = m["organ"]
        if org in toks or (("_" in org) and org in joined):
            hits.append(m["organ"])
    hits = sorted(set(hits), key=lambda o: -len(o))        # 'small_intestine' before 'intestine'
    return species, (hits[0] if len(hits) == 1 else None), hits


def unique_name(base: str, used: set) -> str:
    n = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("_")[:80] or "dataset"
    out, k = n, 2
    while out in used:
        out, k = f"{n}_{k}", k + 1
    used.add(out)
    return out


def draft(a):
    batch = a.batch.resolve()
    batch.mkdir(parents=True, exist_ok=True)
    if a.root:
        paths = find_datasets(a.root.resolve(), a.depth)
    else:
        paths = [Path(l.strip()) for l in a.paths.read_text().splitlines() if l.strip() and not l.startswith("#")]
    try:
        # mc.modules returns {'wings': [...], 'count': n}; guess_tissue wants the list.
        # Passing the whole dict iterates its KEYS, so the first m['species'] raises
        # TypeError -- which is what the previous version did on every draft.
        modules = mc.modules(a.server, None)["wings"]
    except Exception as e:  # noqa: BLE001
        print(f"warning: module list unavailable ({e}); organs are not guessed", file=sys.stderr)
        modules = []
    used, rows = set(), []
    for i, p in enumerate(paths, 1):
        rep = detect(p) if p.is_dir() else None
        check = []
        if rep is None:
            rep = {"platform": "unknown", "supported": False, "problem": "not a recognised dataset"}
        if not rep.get("supported"):
            check.append("UNSUPPORTED: " + str(rep.get("problem")))
        if rep.get("experimental"):
            check.append("experimental platform")
        species, organ, hits = guess_tissue(str(p), modules, a.species)
        if not species:
            check.append("species?")
        if not organ:
            check.append("organ? " + ("candidates " + "/".join(hits) if hits else "no module name in path"))
        name = unique_name(p.name if p.name not in ("outs", "output") else f"{p.parent.name}_{p.name}", used)
        (batch / "inspect").mkdir(exist_ok=True)
        (batch / "inspect" / f"{name}.json").write_text(json.dumps(rep, indent=1))
        rows.append(dict(order=i, name=name, path=str(p), platform=rep["platform"], species=species or "",
                         organ=organ or "", dimension="", condition="normal", overrides="",
                         check="; ".join(check)))
    with open(batch / "manifest.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    by_plat = {}
    for r in rows:
        by_plat[r["platform"]] = by_plat.get(r["platform"], 0) + 1
    print(json.dumps({"manifest": str(batch / "manifest.tsv"), "datasets": len(rows), "platforms": by_plat,
                      "need_attention": [{"name": r["name"], "check": r["check"]} for r in rows if r["check"]]},
                     indent=1))


def runs_root(batch: Path) -> Path:
    """Directory holding one run directory per dataset: BATCH_DIR/batch.json "runs_root", else BATCH_DIR/runs."""
    cfg = batch / "batch.json"
    if cfg.exists():
        r = json.loads(cfg.read_text()).get("runs_root")
        if r:
            return Path(r)
    return batch / "runs"


def read_manifest(batch: Path) -> list[dict]:
    with open(batch / "manifest.tsv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")]
    rows = [r for r in rows if (r.get("order") or "").strip() not in ("", "-")]
    return sorted(rows, key=lambda r: float(r["order"]))


def build(a):
    batch = a.batch.resolve()
    if a.runs_root:
        meta = json.loads((batch / "batch.json").read_text()) if (batch / "batch.json").exists() else {}
        meta["runs_root"] = str(a.runs_root.resolve())
        (batch / "batch.json").write_text(json.dumps(meta, indent=1))
    root = runs_root(batch)
    defaults = json.loads(a.defaults.read_text())
    results = []
    for r in read_manifest(batch):
        name = r["name"]
        ip = batch / "inspect" / f"{name}.json"
        inspect = json.loads(ip.read_text()) if ip.exists() else (detect(Path(r["path"])) or
                                                                   {"platform": "unknown", "supported": False})
        answers = json.loads(json.dumps(defaults))
        answers["run_dir"] = str(root / name)
        for k in ("species", "organ", "condition"):
            if r.get(k):
                answers[k] = r[k]
        if r.get("dimension"):
            answers["dimension"] = int(r["dimension"])
        elif str(inspect.get("platform")) in defaults.get("dimension_by_platform", {}):
            answers["dimension"] = int(defaults["dimension_by_platform"][inspect["platform"]])
        if r.get("overrides"):
            answers = mc.merge(answers, json.loads(r["overrides"]))
        out = root / name / "run.json"
        try:
            cfg = mc.build(inspect, answers)
            errs = mc.validate(cfg, inspect)
        except Exception as e:  # noqa: BLE001
            cfg, errs = None, [f"{type(e).__name__}: {e}"]
        if errs:
            if out.exists():
                out.unlink()
            results.append({"name": name, "ok": False, "errors": errs})
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / "inspect.json").write_text(json.dumps(inspect, indent=1))
        (out.parent / "answers.json").write_text(json.dumps(answers, indent=1))
        out.write_text(json.dumps(cfg, indent=1))
        results.append({"name": name, "ok": True, "platform": cfg["platform"], "dimension": cfg["dimension"],
                        "tissue": f"{cfg['species']}/{cfg['organ']}", "stages": len(cfg["stages"])})
    (batch / "build_report.json").write_text(json.dumps(results, indent=1))
    ok = sum(r["ok"] for r in results)
    for r in results:
        print(("ok   " if r["ok"] else "FAIL ") + r["name"] + ("" if r["ok"] else ": " + " | ".join(r["errors"])))
    print(f"\n{ok}/{len(results)} datasets ready; report: {batch / 'build_report.json'}")
    sys.exit(0 if ok == len(results) else 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--batch", required=True, type=Path)
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", type=Path)
    g.add_argument("--paths", type=Path)
    d.add_argument("--depth", type=int, default=3)
    d.add_argument("--species", default=None, help="species when the path does not say")
    d.add_argument("--server", default=mc.DEFAULTS["cellman_server"])
    b = sub.add_parser("build")
    b.add_argument("--batch", required=True, type=Path)
    b.add_argument("--defaults", required=True, type=Path)
    b.add_argument("--runs-root", type=Path, default=None,
                   help="put each dataset's run directory here instead of BATCH_DIR/runs (remembered)")
    a = ap.parse_args()
    draft(a) if a.cmd == "draft" else build(a)


if __name__ == "__main__":
    main()
