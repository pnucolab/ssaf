#!/usr/bin/env python3
"""File-based question relay between the headless CeLLMan caller and the SSAF-T orchestrator.

The caller runs as a separate, non-interactive session, so it cannot ask the user anything. When
annotate-mode needs a user decision (module confirmation, reference labels, ...) it posts the
question here and blocks; the orchestrator, which is talking to the user, answers it.

Standard library only.

Caller side:
    relay.py ask  --dir RUN_DIR/cellman --id module --text "..." [--options '["a","b"]']
        writes questions/<id>.json, then waits up to --timeout seconds (default 540, under a tool
        call's 10-minute limit) for answers/<id>.json and prints the answer.
    relay.py wait --dir RUN_DIR/cellman --id module [--timeout 540]
        keeps waiting for an already-posted question.
    Both exit 3 with {"waiting": true} when the answer has not come yet: call wait again. The user may
    take hours; keep waiting.

Orchestrator side:
    relay.py pending --dir RUN_DIR/cellman          # JSON list of unanswered questions
    relay.py answer  --dir RUN_DIR/cellman --id module --text "use mouse/kidney"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path


def _now():
    return datetime.now().isoformat(timespec="seconds")


def ask(d: Path, qid: str, text: str, options, timeout: float, poll: float) -> int:
    (d / "questions").mkdir(parents=True, exist_ok=True)
    (d / "answers").mkdir(parents=True, exist_ok=True)
    q = {"id": qid, "text": text, "options": options, "asked": _now()}
    tmp = d / "questions" / f".{qid}.tmp"
    tmp.write_text(json.dumps(q, indent=1))
    tmp.replace(d / "questions" / f"{qid}.json")
    return wait(d, qid, timeout, poll)


def wait(d: Path, qid: str, timeout: float, poll: float) -> int:
    if not (d / "questions" / f"{qid}.json").exists():
        print(json.dumps({"id": qid, "error": "no such question; post it with ask"}))
        return 2
    ans = d / "answers" / f"{qid}.json"
    t0 = time.time()
    while not ans.exists():
        if time.time() - t0 > timeout:
            print(json.dumps({"id": qid, "waiting": True, "next": f"relay.py wait --dir {d} --id {qid}"}))
            return 3
        time.sleep(poll)
    time.sleep(0.2)
    print(ans.read_text())
    return 0


def pending(d: Path) -> list:
    out = []
    for q in sorted((d / "questions").glob("*.json")):
        if not (d / "answers" / q.name).exists():
            out.append(json.loads(q.read_text()))
    return out


def answer(d: Path, qid: str, text: str) -> None:
    (d / "answers").mkdir(parents=True, exist_ok=True)
    tmp = d / "answers" / f".{qid}.tmp"
    tmp.write_text(json.dumps({"id": qid, "answer": text, "answered": _now()}, indent=1))
    tmp.replace(d / "answers" / f"{qid}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("ask")
    a1.add_argument("--dir", required=True, type=Path)
    a1.add_argument("--id", required=True)
    a1.add_argument("--text", required=True)
    a1.add_argument("--options", default="[]")
    a1.add_argument("--timeout", type=float, default=540)
    a1.add_argument("--poll", type=float, default=5)
    aw = sub.add_parser("wait")
    aw.add_argument("--dir", required=True, type=Path)
    aw.add_argument("--id", required=True)
    aw.add_argument("--timeout", type=float, default=540)
    aw.add_argument("--poll", type=float, default=5)
    a2 = sub.add_parser("pending")
    a2.add_argument("--dir", required=True, type=Path)
    a3 = sub.add_parser("answer")
    a3.add_argument("--dir", required=True, type=Path)
    a3.add_argument("--id", required=True)
    a3.add_argument("--text", required=True)
    a = ap.parse_args()
    if a.cmd == "ask":
        sys.exit(ask(a.dir, a.id, a.text, json.loads(a.options), a.timeout, a.poll))
    if a.cmd == "wait":
        sys.exit(wait(a.dir, a.id, a.timeout, a.poll))
    if a.cmd == "pending":
        print(json.dumps(pending(a.dir), indent=1))
    else:
        answer(a.dir, a.id, a.text)
        print(json.dumps({"ok": True}))


if __name__ == "__main__":
    main()
