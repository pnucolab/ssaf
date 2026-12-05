#!/usr/bin/env python3
"""Run a batch of datasets one after another, each from load to segment, unattended.

Standard library only. Start it detached so it outlives the chat session:

    setsid nohup python3 run_batch.py --batch BATCH_DIR [--prefix DIR]
                 [--host claude|codex] [--poll 60] [--retry-failed] [--stop-on-fail]
                 [--prepare-only] [--min-free-gb 200]
                 > BATCH_DIR/batch.log 2>&1 < /dev/null &

--prepare-only  stop every dataset right before the annotation (after clustering): the CeLLMan input
                <species>_<organ>_cls.h5ad is ready and the dataset is marked 'prepared'. A later run
                without --prepare-only continues prepared datasets from the annotation.
--min-free-gb   do not start a new dataset while the batch directory's disk has less free space than
                this (default 200 GB); the runner stops and says so. 0 disables the check.

For every dataset in manifest order that has a runs/<name>/run.json (make_batch.py build), it loops on
status.py's 'next' until the dataset is finished or failed:
    run_stage --next  ->  run_stage.py --next      (load ... cluster, later map ... segment)
    launch_cellman    ->  launch_cellman.py         (the headless CeLLMan caller)
    wait              ->  sleep --poll seconds
    answer questions  ->  the dataset waits for the user (batch_status.py lists the question;
                          answer it with relay.py); nothing else runs meanwhile
    fix <stage>       ->  the dataset is marked failed and the batch moves on (--stop-on-fail: stops)
Then the next dataset starts immediately. Finished datasets are skipped, so restarting the command
resumes where it stopped; failed ones are skipped too unless --retry-failed.

Parallel lanes: several runners can work on one batch at once, each on its own subset, e.g.
    run_batch.py --batch B --lane xen0 --platforms xenium --parity 0/2 --gpu cuda:0
    run_batch.py --batch B --lane xen1 --platforms xenium --parity 1/2 --gpu cuda:1
--platforms keeps rows of those platforms, --parity k/n keeps every n-th of them (k-th), --gpu overrides
run.json's device for this lane (SSAFT_GPU_DEVICE). Each lane has its own batch.<lane>.pid; the state
file is shared and updated under a lock.

Control files in BATCH_DIR:
  batch.pid           this process (a second runner refuses to start); batch.<lane>.pid with --lane
  batch_state.json    per dataset: status (pending / running / waiting_answer / done / failed),
                      current step, start / end, error
  STOP                create it to stop after the current dataset (the file is removed on exit)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_batch    # noqa: E402
import make_config as mc    # noqa: E402  -- the run directory's layout
import status as st  # noqa: E402


def now():
    return datetime.now().isoformat(timespec="seconds")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


class BatchState:
    """batch_state.json, shared by every lane: each write re-reads the file under a lock and merges
    only this runner's changes, so concurrent lanes never overwrite each other."""

    def __init__(self, batch: Path):
        self.path = batch / "batch_state.json"
        self.lock = batch / ".batch_state.lock"
        self.data = self._read()

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {"datasets": {}}

    def get(self, name):
        return self._read()["datasets"].get(name, {})

    def set(self, name, **kw):
        self._update(lambda d: d["datasets"].setdefault(name, {}).update(kw))

    def claim(self, name, lane, retry_failed, prepare_only) -> bool:
        """Take `name` for this runner unless another live runner has it or it needs nothing."""
        got = {}

        def fn(d):
            s = d["datasets"].get(name, {})
            st = s.get("status")
            owner = s.get("runner_pid")
            if st in ("running", "waiting_answer") and owner and owner != os.getpid() and _alive(owner):
                return
            if st == "done" or (st == "failed" and not retry_failed) or (st == "prepared" and prepare_only):
                return
            d["datasets"].setdefault(name, {}).update(status="running", runner_pid=os.getpid(), lane=lane,
                                                      started=now(), finished=None, error=None)
            got["ok"] = True
        self._update(fn)
        return bool(got)

    def save(self, **top):
        self._update(lambda d: d.update(top))

    def _update(self, fn):
        import fcntl
        with open(self.lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            d = self._read()
            fn(d)
            d["updated"] = now()
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(d, indent=1))
            tmp.replace(self.path)
            self.data = d
            fcntl.flock(lk, fcntl.LOCK_UN)


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _drop_annotate_record(run_dir: Path):
    """Forget an unfinished 'annotate' record so the annotation can be launched again."""
    import fcntl
    sp = run_dir / "state.json"
    if not sp.exists():
        return
    with open(run_dir / ".state.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.loads(sp.read_text())
        for stages in st.get("units", {}).values():
            if stages.get("annotate", {}).get("status") != "done":
                stages.pop("annotate", None)
        sp.write_text(json.dumps(st, indent=1))
        fcntl.flock(lk, fcntl.LOCK_UN)


def reset_interrupted(run_dir: Path):
    """Forget stage records that cannot be resumed as they are: 'failed', and 'running' whose process
    is gone (killed, or the runner was restarted). The stage then runs again from its start; stages
    marked done are kept. The CeLLMan annotation record is left alone.

    A dead caller's caller.pid is removed: while it is there every status report of an unfinished
    annotation reads 'caller session ended' and the dataset fails again the moment it is retried,
    without ever relaunching."""
    import fcntl
    cdir = run_dir / "cellman"
    pidf, jsonl = cdir / "caller.pid", cdir / "caller.jsonl"
    if pidf.exists() or jsonl.exists():
        try:
            dead = not (pidf.exists() and _alive(int(pidf.read_text().strip())))
        except ValueError:
            dead = True
        anno = [p for d in mc.unit_dirs(run_dir) for p in d.glob("annotation_out/*_annotated.h5ad")]
        if dead and not anno:
            pidf.unlink(missing_ok=True)
            # the log and the 'running' annotate record are what a status report reads: left in place
            # they say "a caller ran and died" for ever, and the dataset can never be retried
            if jsonl.exists():
                n = len(list(cdir.glob("caller.*.jsonl"))) + 1
                jsonl.rename(cdir / f"caller.{n}.jsonl")
            _drop_annotate_record(run_dir)
            # its unanswered questions would otherwise hold the next run in 'waiting_answer' for ever
            stale = [q for q in (run_dir / "cellman" / "questions").glob("*.json")
                     if not (run_dir / "cellman" / "answers" / q.name).exists()]
            for q in stale:
                q.rename(q.with_suffix(".json.stale"))
            log(f"{run_dir.name}: cleared the record of a caller that died before finishing"
                + (f" and {len(stale)} unanswered question(s)" if stale else ""))
    sp = run_dir / "state.json"
    if not sp.exists():
        return
    with open(run_dir / ".state.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.loads(sp.read_text())
        dropped = []
        for unit, stages in st.get("units", {}).items():
            for stage in list(stages):
                r = stages[stage]
                if stage == "annotate":
                    continue
                if r.get("status") == "failed" or (r.get("status") == "running" and not _alive(r.get("pid"))):
                    stages.pop(stage)
                    dropped.append(f"{unit}:{stage}")
        if dropped:
            sp.write_text(json.dumps(st, indent=1))
            log(f"{run_dir.name}: resetting interrupted/failed stages {dropped}")
        fcntl.flock(lk, fcntl.LOCK_UN)


def run_one(name, run_dir: Path, cfg: dict, a, state: BatchState, batch: Path) -> str:
    runner_log = run_dir / "batch_runner.log"
    py = cfg["python"]
    reset_interrupted(run_dir)
    launched = False
    last_wait_note = 0.0
    while True:
        rep = st.report(run_dir)
        nxt = rep["next"]
        if nxt == "finished":
            return "done"
        if nxt.startswith("fix"):
            f = rep["failed"][0] if rep["failed"] else {}
            state.set(name, error=f"{f.get('stage')}: {f.get('error')}", log=f.get("log"))
            return "failed"
        if nxt.startswith("run_stage"):
            stage = nxt.split("from ")[-1].rstrip(")")
            state.set(name, status="running", step=stage)
            log(f"{name}: run_stage --next (from {stage})")
            env = dict(os.environ)
            if a.gpu:
                env["SSAFT_GPU_DEVICE"] = a.gpu
            # a dataset that only fits on the bigger card pins itself: run.json's gpu_device_pin wins
            # over the lane's card (XEN046's downsample asks for 22.8 GiB, which no 24 GiB card has)
            pin = json.loads((run_dir / "run.json").read_text()).get("gpu_device_pin")
            if pin:
                env["SSAFT_GPU_DEVICE"] = pin
                log(f"{name}: pinned to {pin}")
            with open(runner_log, "a") as fh:
                subprocess.run([py, str(HERE / "run_stage.py"), "--config", str(run_dir / "run.json"), "--next"],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=run_dir, env=env)
            continue
        if nxt == "launch_cellman" and a.prepare_only:
            return "prepared"
        if nxt == "launch_cellman":
            if launched:                      # launched but never produced outputs and is gone
                state.set(name, error="annotation caller ended without outputs")
                return "failed"
            state.set(name, status="running", step="annotate")
            cmd = [sys.executable, str(HERE / "launch_cellman.py"),
                   "--config", str(run_dir / "run.json")]
            if a.prefix:
                cmd += ["--prefix", str(a.prefix)]
            if a.host:
                cmd += ["--host", a.host]
            log(f"{name}: launching the CeLLMan caller")
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=batch)
            if r.returncode != 0:
                state.set(name, error=f"launch_cellman: {(r.stdout + r.stderr)[-800:]}")
                return "failed"
            launched = True
            continue
        if nxt == "answer questions":
            qs = rep["annotation"]["pending_questions"]
            if state.get(name).get("status") != "waiting_answer":
                log(f"{name}: waiting for the user to answer {len(qs)} question(s)")
            state.set(name, status="waiting_answer", step="annotate",
                      questions=[{"id": q["id"], "text": q["text"][:500]} for q in qs])
        else:                                 # wait
            if state.get(name).get("status") == "waiting_answer":
                state.set(name, status="running", questions=[])
            if time.time() - last_wait_note > 1800:
                log(f"{name}: {rep['running'][0]['stage'] if rep['running'] else 'annotate'} still running")
                last_wait_note = time.time()
        time.sleep(a.poll)


def mem_available_gb() -> float:
    """Available memory in GiB, or inf when it cannot be measured. /proc/meminfo is Linux-only --
    reading it unguarded on macOS raises FileNotFoundError out of the caller -- and sysconf is the
    portable fallback. It counts only free pages, not reclaimable cache, so it reads low."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, type=Path)
    ap.add_argument("--prefix", type=Path, default=None,
                    help="where bootstrap.py installed, when it is not ~/.ssaf-t")
    ap.add_argument("--host", choices=["claude", "codex"], default=None)
    ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=200)
    ap.add_argument("--post-cmd", default=None,
                    help="shell command run after a dataset finishes ({name} and {run_dir} are filled in), e.g. "
                         "an export or a publish step; a non-zero exit marks the dataset failed")
    ap.add_argument("--min-mem-gb", type=float, default=0,
                    help="wait before starting a dataset until the host has this much memory available")
    ap.add_argument("--lane", default=None, help="name of this runner when several share the batch")
    ap.add_argument("--platforms", default=None, help="comma-separated platforms this runner takes")
    ap.add_argument("--parity", default=None, help="k/n: take every n-th selected dataset, starting at k")
    ap.add_argument("--gpu", default=None, help="CUDA device for this runner (overrides run.json)")
    a = ap.parse_args()
    batch = a.batch.resolve()

    pidf = batch / (f"batch.{a.lane}.pid" if a.lane else "batch.pid")
    if pidf.exists():
        try:
            os.kill(int(pidf.read_text()), 0)
            raise SystemExit(f"a batch runner is already running (pid {pidf.read_text().strip()})")
        except (ProcessLookupError, ValueError):
            pass
    pidf.write_text(str(os.getpid()))
    stopf = batch / "STOP"
    state = BatchState(batch)
    def selected_rows():
        rows = make_batch.read_manifest(batch)
        if a.platforms:
            keep = {p.strip() for p in a.platforms.split(",")}
            rows = [r for r in rows if r.get("platform") in keep]
        if a.parity:
            k, n = (int(x) for x in a.parity.split("/"))
            rows = [r for i, r in enumerate(rows) if i % n == k]
        return rows

    rows = selected_rows()
    if a.lane:
        log(f"lane {a.lane}: platforms={a.platforms} parity={a.parity} gpu={a.gpu}")
    log(f"batch {batch}: {len(rows)} datasets in the manifest"
        + (" (prepare only: stopping each before the annotation)" if a.prepare_only else ""))
    tried = set()          # datasets this runner has taken: each at most once per run
    stop = False
    try:
        while not stop:
            # re-read every time: the manifest order may have been changed while the batch runs
            rows = selected_rows()
            ran = False
            for i, r in enumerate(rows, 1):
                name = r["name"]
                if name in tried:
                    continue
                run_dir = make_batch.runs_root(batch) / name
                cfgp = run_dir / "run.json"
                prev = state.get(name).get("status")
                if not cfgp.exists():
                    if prev != "skipped":
                        state.set(name, status="skipped", error="no run.json (make_batch.py build reported errors)")
                    continue
                if prev == "done" or (prev == "failed" and not a.retry_failed):
                    continue
                if prev == "prepared" and a.prepare_only:
                    continue
                if stopf.exists():
                    log("STOP file found; stopping before " + name)
                    stop = True
                    break
                free_gb = shutil.disk_usage(batch).free / 2**30
                if a.min_free_gb and free_gb < a.min_free_gb:
                    log(f"only {free_gb:.0f} GB free (< --min-free-gb {a.min_free_gb:.0f}); stopping before {name}")
                    state.save(stopped_reason=f"low disk: {free_gb:.0f} GB free before {name}")
                    stop = True
                    break
                cfg = json.loads(cfgp.read_text())
                if a.min_mem_gb:
                    waited = False
                    while mem_available_gb() < a.min_mem_gb and not stopf.exists():
                        if not waited:
                            log(f"{mem_available_gb():.0f} GiB memory available (< --min-mem-gb {a.min_mem_gb:.0f}); "
                                f"waiting before {name}")
                            waited = True
                        time.sleep(a.poll)
                t0 = time.time()
                if not state.claim(name, a.lane, a.retry_failed, a.prepare_only):
                    continue                      # another lane has it, or it needs nothing
                tried.add(name)
                state.set(name, index=i)
                log(f"[{i}/{len(rows)}] {name} ({cfg['platform']} {cfg['dimension']}D, {cfg['species']}/{cfg['organ']})")
                try:
                    result = run_one(name, run_dir, cfg, a, state, batch)
                except Exception as e:  # noqa: BLE001
                    result = "failed"
                    state.set(name, error=f"runner: {type(e).__name__}: {e}")
                if result == "done" and a.post_cmd and not state.get(name).get("post_done"):
                    cmd = a.post_cmd.format(name=name, run_dir=run_dir)
                    state.set(name, status="running", step="post")
                    log(f"{name}: post: {cmd}")
                    with open(run_dir / "post.log", "a") as fh:
                        rc = subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=run_dir).returncode
                    if rc != 0:
                        result = "failed"
                        state.set(name, error=f"post-cmd exited {rc} (see {run_dir / 'post.log'})")
                    else:
                        state.set(name, post_done=True)
                state.set(name, status=result, finished=now(), hours=round((time.time() - t0) / 3600, 2), step=None)
                log(f"{name}: {result} in {(time.time() - t0) / 60:.0f} min")
                if result == "failed" and a.stop_on_fail:
                    log("--stop-on-fail: stopping")
                    stop = True
                ran = True
                break                             # scan the (re-read) manifest again from the top
            if not ran:
                break
    finally:
        pidf.unlink(missing_ok=True)
        stopf.unlink(missing_ok=True)
    counts = {}
    for d in state.data["datasets"].values():
        counts[d.get("status")] = counts.get(d.get("status"), 0) + 1
    log(f"batch finished: {counts}")


if __name__ == "__main__":
    main()
