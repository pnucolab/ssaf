#!/usr/bin/env python3
"""Keep a long batch from taking the machine down.

Standard library only (reads /proc and nvidia-smi). Start it next to run_batch.py:

    setsid nohup python3 watchdog.py --batch BATCH_DIR [--min-avail-gb 60] [--interval 20] \
        > BATCH_DIR/_monitor/watchdog.out 2>&1 < /dev/null &

Every --interval seconds it samples host memory, load, GPU memory and the stage process the batch is
running (the run_stage.py tree under the runner in BATCH_DIR/batch.pid), and appends one row per
minute to BATCH_DIR/_monitor/resources.tsv.

Guard: when MemAvailable falls below --min-avail-gb, it terminates the running stage's process tree
(SIGTERM, then SIGKILL after 30 s) - never the runner itself and never anything outside the batch.
The stage is then reported 'died', the runner marks that dataset failed and moves on, and the machine
(shared with other users, no swap) stays up. Every such action, and warnings at twice the threshold,
go to BATCH_DIR/_monitor/alerts.log, one line each.

It exits when the runner has been gone for 10 minutes.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path


def now():
    return datetime.now().isoformat(timespec="seconds")


def meminfo():
    """The watchdog is for the shared Linux host and reads /proc throughout -- MemAvailable here,
    and each process's statm below. There is no portable stand-in for per-process RSS, so rather
    than half-work elsewhere it says plainly that it cannot run."""
    if not Path("/proc/meminfo").exists():
        raise SystemExit("watchdog.py needs /proc, so it runs on Linux only. It guards a shared "
                         "host against a batch exhausting its memory; a single run does not need "
                         "it, and run_stage.py does its own memory gating on every platform.")
    m = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0]) / 2**20          # GiB
    return m


def procs():
    """pid -> (ppid, rss_gib, cmdline)."""
    out = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            # PSS, not RSS: a stage's worker processes share memory-mapped arrays (joblib), and
            # summing RSS counts those pages once per worker -- 24 workers made a 3D segment look
            # like 267 GiB and got it killed. PSS splits each shared page among its users.
            rss = None
            try:
                for line in (d / "smaps_rollup").read_text().splitlines():
                    if line.startswith("Pss:"):
                        rss = int(line.split()[1]) / 2**20
                        break
            except OSError:
                pass
            if rss is None:
                rss = int((d / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            out[int(d.name)] = (ppid, rss, cmd)
        except (OSError, ValueError, IndexError):
            continue
    return out


def tree(root, ps):
    kids, stack = [], [root]
    while stack:
        p = stack.pop()
        kids.append(p)
        stack.extend(c for c, (pp, _, _) in ps.items() if pp == p)
    return kids


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return ";".join("/".join(x.strip() for x in l.split(",")) for l in r.stdout.strip().splitlines())
    except Exception:  # noqa: BLE001
        return ""


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, type=Path)
    ap.add_argument("--min-avail-gb", type=float, default=60)
    ap.add_argument("--interval", type=float, default=20)
    ap.add_argument("--max-batch-gb", type=float, default=0,
                    help="kill the largest stage when all stages together use more than this (0 = off)")
    a = ap.parse_args()
    batch = a.batch.resolve()
    mon = batch / "_monitor"
    mon.mkdir(exist_ok=True)
    alerts, res = mon / "alerts.log", mon / "resources.tsv"
    (mon / "watchdog.pid").write_text(str(os.getpid()))
    if not res.exists():
        res.write_text("time\tmem_avail_gib\tmem_total_gib\tload1\tstage_rss_gib\tdataset\tstage\tgpu(idx/used/total/util)\n")

    def alert(msg):
        with open(alerts, "a") as fh:
            fh.write(f"[{now()}] {msg}\n")

    alert(f"watchdog started (min available {a.min_avail_gb} GiB)")
    last_row, gone_since, warned = 0.0, None, False
    peak = {}
    while True:
        runners = []
        for pf in batch.glob("batch*.pid"):
            try:
                pid = int(pf.read_text())
                if alive(pid):
                    runners.append(pid)
            except (OSError, ValueError):
                pass
        runner = runners[0] if runners else None
        if not runners:
            gone_since = gone_since or time.time()
            if time.time() - gone_since > 600:
                alert("runner gone for 10 min; watchdog exits")
                break
        else:
            gone_since = None
        m = meminfo()
        avail, total = m.get("MemAvailable", 0), m.get("MemTotal", 0)
        ps = procs()
        stage_pids = []
        if runners:
            stage_pids = [p for p, (pp, _, cmd) in ps.items() if pp in runners and "run_stage.py" in cmd]
        rss = sum(ps[q][1] for p in stage_pids for q in tree(p, ps) if q in ps)
        per = {}                                  # stage pid -> (dataset, tree rss)
        for sp in stage_pids:
            cmd = ps[sp][2].split()
            cfg = cmd[cmd.index("--config") + 1] if "--config" in cmd else ""
            per[sp] = (Path(cfg).parent.name, sum(ps[q][1] for q in tree(sp, ps) if q in ps))
        dataset = stage = ""
        try:
            st = json.loads((batch / "batch_state.json").read_text())["datasets"]
            cur = [(k, v) for k, v in st.items() if v.get("status") in ("running", "waiting_answer")]
            if cur:
                dataset = "+".join(k for k, _ in cur)
                stage = "+".join((v.get("step") or "") for _, v in cur)
        except (OSError, ValueError, KeyError):
            pass
        for ds, r in per.values():
            peak[ds] = max(peak.get(ds, 0), r)

        if avail < 2 * a.min_avail_gb and not warned:
            alert(f"WARN memory available {avail:.0f} GiB (stage tree {rss:.0f} GiB, {dataset} {stage})")
            warned = True
        if avail >= 3 * a.min_avail_gb:
            warned = False
        over_budget = a.max_batch_gb and rss > a.max_batch_gb
        if over_budget and not warned:
            alert(f"WARN batch stages use {rss:.0f} GiB > budget {a.max_batch_gb:.0f} GiB")
        if (avail < a.min_avail_gb or over_budget) and stage_pids:
            # only the largest stage: with several lanes the others may be what fits
            big = max(per, key=lambda k: per[k][1])
            victims = tree(big, ps)
            dataset, r_big = per[big]
            why = (f"batch uses {rss:.0f} GiB > budget {a.max_batch_gb:.0f}" if over_budget
                   else f"memory available {avail:.0f} GiB < {a.min_avail_gb}")
            alert(f"KILL {why}: terminating the largest stage "
                  f"tree {victims} ({dataset}, {r_big:.0f} GiB of {rss:.0f} GiB in all stages)")
            for q in victims:
                try:
                    os.kill(q, signal.SIGTERM)
                except OSError:
                    pass
            t0 = time.time()
            while time.time() - t0 < 30 and any(alive(q) for q in victims):
                time.sleep(1)
            for q in victims:
                if alive(q):
                    try:
                        os.kill(q, signal.SIGKILL)
                    except OSError:
                        pass
            alert(f"KILL done; {dataset} will be marked failed by the runner")

        if time.time() - last_row >= 60:
            load1 = os.getloadavg()[0]
            with open(res, "a") as fh:
                fh.write(f"{now()}\t{avail:.0f}\t{total:.0f}\t{load1:.1f}\t{rss:.1f}\t{dataset}\t{stage}\t{gpu()}\n")
            (mon / "peak_rss_gib.json").write_text(json.dumps({k: round(v, 1) for k, v in peak.items()}, indent=1))
            last_row = time.time()
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
