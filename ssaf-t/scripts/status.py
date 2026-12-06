#!/usr/bin/env python3
"""Report where a run stands, for the orchestrator's monitoring loop.

Standard library only.

    status.py --run RUN_DIR [--tail 15]

Prints JSON:
  stages        per unit: stage -> status (pending / running / done / failed), seconds, summary
  running       stages marked running whose process is gone are reported as 'died' (a crash
                without a traceback: out of memory, killed)
  failed        stage, error, and the last lines of its log
  annotation    caller process alive?, pending relay questions, per unit whether the annotated h5ad
                and celltype_markers.yaml exist, and whether the ensemble left a consensus report;
                'annotate' is set done in state.json once every unit has both outputs
  next          what the orchestrator should do now: run_stage --next | launch_cellman | answer questions
                | wait | fix <stage> | finished
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout, defined once


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def tail(path, n):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return []
    return [l[-300:] for l in lines[-n:]]


def caller_result(path: Path) -> str | None:
    # Parse complete JSONL records before truncating display text. Cutting a JSON record to
    # 300 characters first discarded most Claude results and every long Codex message.
    result = None
    try:
        with path.open(errors="replace") as stream:
            for line in stream:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "result":
                    result = str(ev.get("result", ""))
                elif ev.get("type") == "item.completed":
                    item = ev.get("item") or {}
                    if item.get("type") == "agent_message":
                        result = item.get("text", "")
                elif ev.get("type") in ("error", "turn.failed"):
                    error = ev.get("error") or ev.get("message") or ev
                    result = error.get("message", str(error)) if isinstance(error, dict) else str(error)
    except OSError:
        pass
    return result[-2000:] if result else None


def report(run: Path, tail_n: int = 15) -> dict:
    """The status of one run as a dict (what main() prints). Also marks 'annotate' done in state.json
    once every unit has its annotation outputs."""
    run = Path(run).resolve()
    cfg = json.loads((run / "run.json").read_text())
    stp = run / "state.json"
    st = json.loads(stp.read_text()) if stp.exists() else {"units": {}}
    units = st.get("unit_list") or (["sample"] if cfg["platform"] != "cosmx" else [])
    plan = cfg["stages"]

    rep = {"platform": cfg["platform"], "dimension": cfg["dimension"], "units": units, "stages": {},
           "running": [], "failed": []}
    all_units = (["*"] if cfg["platform"] == "cosmx" else []) + units
    for u in all_units:
        rec = st["units"].get(u, {})
        rows = {}
        for s in plan:
            if (u == "*") != (s == "load" and cfg["platform"] == "cosmx"):
                continue
            r = rec.get(s, {})
            status = r.get("status", "pending")
            if status == "running" and s != "annotate" and not alive(r.get("pid")):
                status = "died"
            rows[s] = {k: v for k, v in dict(status=status, seconds=r.get("seconds"), summary=r.get("summary"),
                                             error=r.get("error")).items() if v is not None}
            if status in ("running",):
                rep["running"].append({"unit": u, "stage": s, "log_tail": tail(r.get("log", ""), 3)})
            if status in ("failed", "died"):
                rep["failed"].append({"unit": u, "stage": s, "error": r.get("error"),
                                      "log": r.get("log"), "log_tail": tail(r.get("log", ""), tail_n)})
        rep["stages"][u] = rows

    # annotation
    cdir = run / "cellman"
    ann = None
    if "annotate" in plan:
        pid = (cdir / "caller.pid").read_text().strip() if (cdir / "caller.pid").exists() else None
        qs = []
        for q in sorted((cdir / "questions").glob("*.json")) if cdir.exists() else []:
            if not (cdir / "answers" / q.name).exists():
                qs.append(json.loads(q.read_text()))
        per = {}
        for u in units:
            out = mc.udir(cfg, u) / "annotation_out"
            anno = sorted(out.glob("*_annotated.h5ad")) if out.exists() else []
            # consensus_report.md and celltype_confidence.csv exist only when the run was an
            # ensemble (replicates > 1). They are what records where the judges disagreed, so the
            # orchestrator should offer them rather than leave them in the output directory.
            per[u] = {"annotated_h5ad": str(anno[0]) if anno else None,
                      "markers": (out / "celltype_markers.yaml").exists(),
                      "consensus_report": str(out / "consensus_report.md")
                      if (out / "consensus_report.md").exists() else None,
                      "confidence": str(out / "celltype_confidence.csv")
                      if (out / "celltype_confidence.csv").exists() else None}
        caller_alive = bool(pid) and alive(pid)
        ann = {"caller_pid": pid, "caller_alive": caller_alive, "pending_questions": qs, "units": per,
               "caller_result": caller_result(cdir / "caller.jsonl")}
        complete = units and all(v["annotated_h5ad"] and v["markers"] for v in per.values())
        if complete:
            with open(run / ".state.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                st2 = json.loads(stp.read_text()) if stp.exists() else {"units": {}}
                for u in units:
                    rec = st2["units"].setdefault(u, {}).setdefault("annotate", {})
                    if rec.get("status") != "done":
                        rec.update(status="done", finished=datetime.now().isoformat(timespec="seconds"))
                    rep["stages"].setdefault(u, {})["annotate"] = {"status": "done"}
                stp.write_text(json.dumps(st2, indent=1))
                fcntl.flock(lock, fcntl.LOCK_UN)
        elif (cdir / "caller.jsonl").exists() and not caller_alive:
            # caller.jsonl exists, so a caller ran; it is gone now with the outputs incomplete. This holds
            # when caller.pid was cleaned up as well: without it the next action stays 'wait' for ever
            # while state.json still says the annotation is running.
            for u in units:
                rep["stages"].setdefault(u, {})["annotate"] = {"status": "died",
                                                              "error": "caller session ended without every output"}
            wrote = [u for u, v in per.items() if v["annotated_h5ad"]]
            rep["failed"].append({
                "unit": "all", "stage": "annotate", "error": "caller session ended",
                "caller_result": ann["caller_result"], "log": str(cdir / "caller.jsonl"),
                "units_with_output": wrote,
                # Saying it ended is not enough to act on. The common case by far is a host whose
                # CLI cannot run a headless session at all -- it dies in seconds, before writing
                # anything -- and the answer to that one is not to launch it again.
                "fix": ("read caller_result and the log first. If the session died at once and "
                        "wrote nothing, this host cannot run a headless CLI session (an execution "
                        "VM or sandbox whose login lives on the host machine is the usual cause); "
                        "re-running launch_cellman.py will now say so outright. In that case do "
                        "the annotation in your own session: spawn `annotate-lead` in the "
                        "foreground with the prompt from `launch_cellman.py --in-session`, and tell "
                        "the user it is running here and that its questions will reach them "
                        "directly. If instead it got some way in, the log says where.")})
    rep["annotation"] = ann

    # next action
    nxt = "finished"
    if rep["failed"]:
        f = rep["failed"][0]
        nxt = f"fix {f['stage']} ({f['unit']})"
    elif ann and ann["pending_questions"]:
        nxt = "answer questions"
    elif rep["running"] or (ann and ann["caller_alive"]):
        nxt = "wait"
    else:
        for s in plan:
            us = ["*"] if (s == "load" and cfg["platform"] == "cosmx") else (units or ["sample"])
            if any(rep["stages"].get(u, {}).get(s, {}).get("status") != "done" for u in us):
                nxt = "launch_cellman" if s == "annotate" else f"run_stage --next (from {s})"
                break
    rep["next"] = nxt
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--tail", type=int, default=15)
    a = ap.parse_args()
    print(json.dumps(report(a.run, a.tail), indent=1, default=str))


if __name__ == "__main__":
    main()
