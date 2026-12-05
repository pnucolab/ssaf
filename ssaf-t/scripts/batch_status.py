#!/usr/bin/env python3
"""Where a batch stands: counts, the dataset running now, open questions, failures.

Standard library only.

    batch_status.py --batch BATCH_DIR [--json]

Text output (default) is a short report for the user; --json gives everything, including each
open question's relay directory and id for relay.py answer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_batch    # noqa: E402
import make_config as mc    # noqa: E402  -- the run directory's layout
import status as st  # noqa: E402


def alive(pidf: Path) -> bool:
    try:
        os.kill(int(pidf.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, type=Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    batch = a.batch.resolve()
    rows = make_batch.read_manifest(batch)
    sp = batch / "batch_state.json"
    state = json.loads(sp.read_text())["datasets"] if sp.exists() else {}

    import shutil
    raw_state = json.loads(sp.read_text()) if sp.exists() else {}
    out_extra = {"stopped_reason": raw_state.get("stopped_reason"),
                 "disk_free_gb": round(shutil.disk_usage(batch).free / 2**30)}
    pidfiles = sorted(batch.glob("batch*.pid"))
    out = {"runner_alive": any(alive(p) for p in pidfiles),
           "runners": {p.stem: alive(p) for p in pidfiles},
           "stop_requested": (batch / "STOP").exists(), "total": len(rows), "counts": {}, "current": None,
           "questions": [], "failed": [], "done": []}
    out.update(out_extra)
    out["prepared"] = []
    for r in rows:
        name = r["name"]
        s = state.get(name, {})
        status = s.get("status") or ("pending" if (make_batch.runs_root(batch) / name / "run.json").exists() else "not built")
        out["counts"][status] = out["counts"].get(status, 0) + 1
        run_dir = make_batch.runs_root(batch) / name
        if status in ("running", "waiting_answer"):
            rep = st.report(run_dir, 5)
            cur = {"name": name, "status": status, "started": s.get("started"),
                   "stages": {u: {k: v.get("status") for k, v in d.items()} for u, d in rep["stages"].items()},
                   "running": [{"stage": x["stage"], "log_tail": x["log_tail"]} for x in rep["running"]]}
            if s.get("started"):
                cur["elapsed_h"] = round((datetime.now() - datetime.fromisoformat(s["started"])).total_seconds() / 3600, 2)
            out.setdefault("running_all", []).append(cur)
            out["current"] = cur
            for q in (rep.get("annotation") or {}).get("pending_questions", []):
                out["questions"].append({"dataset": name, "relay_dir": str(run_dir / "cellman"), **q})
        elif status == "failed":
            out["failed"].append({"name": name, "error": s.get("error"), "log": s.get("log")})
        elif status == "done":
            out["done"].append({"name": name, "hours": s.get("hours")})
        elif status == "prepared":
            out["prepared"].append({"name": name, "hours": s.get("hours"),
                                    "cls_h5ad": str(next((p for d in mc.unit_dirs(make_batch.runs_root(batch) / name)
                                                       for p in d.glob("*_cls.h5ad")), ""))})
    hours = [d["hours"] for d in out["done"] if d.get("hours")] or \
        [d["hours"] for d in out["prepared"] if d.get("hours")]
    if hours:
        left = out["counts"].get("pending", 0) + len(out.get("running_all", []))
        out["mean_hours_per_dataset"] = round(sum(hours) / len(hours), 2)
        out["estimated_hours_left"] = round(left * sum(hours) / len(hours), 1)

    if a.json:
        print(json.dumps(out, indent=1, default=str))
        return
    print(f"runner {'running' if out['runner_alive'] else 'NOT running'}"
          + ("  (STOP requested)" if out["stop_requested"] else "")
          + (f"  stopped: {out['stopped_reason']}" if out.get("stopped_reason") else "")
          + f"  | disk free {out['disk_free_gb']} GB")
    print("datasets: " + ", ".join(f"{k} {v}" for k, v in sorted(out["counts"].items())) + f"  (total {out['total']})")
    if "estimated_hours_left" in out:
        print(f"mean {out['mean_hours_per_dataset']} h per dataset, about {out['estimated_hours_left']} h left")
    if len(out["runners"]) > 1:
        print("lanes: " + ", ".join(f"{k}={'up' if v else 'down'}" for k, v in out["runners"].items()))
    for c in out.get("running_all", []):
        print(f"now: {c['name']} [{c['status']}] {c.get('elapsed_h', '?')} h")
        for u, stages in list(c["stages"].items())[:3]:
            print(f"  {u}: " + " ".join(f"{k}={v}" for k, v in stages.items()))
    for q in out["questions"]:
        print(f"QUESTION {q['dataset']} id={q['id']}: {q['text']}")
        if q.get("options"):
            print(f"  options: {q['options']}")
    for f in out["failed"]:
        print(f"FAILED {f['name']}: {f['error']}")


if __name__ == "__main__":
    main()
