#!/usr/bin/env python3
"""Everything that must be true before this repository is published, checked in one run.

Standard library only:

    python3 tools/check_publish.py            # the whole repository
    python3 tools/check_publish.py ssaf-t     # one tool directory
    python3 tools/check_publish.py --json

It lives under `tools/` on purpose. A cone-mode sparse checkout pulls the repository's root FILES
but not its subdirectories, so `git sparse-checkout set ssaf-t` gives a user the tool and not this.

The checks are the ones that were being run by hand while the repository was written, which is
exactly why they belong in a script: a leak or a dead link is found by whoever looks, and nobody
looks every time.

  secrets      internal absolute paths, home directories, private IPv4 ranges, anything shaped like
               a credential. A four-part version string ("10.1.2.3") reads as a 10.x address and is
               reported; the output is for a person to read, so leave it rather than reshaping the
               pattern until it stops seeing real addresses. A public skill repository that names a lab's filesystem tells a reader
               where to look and tells the lab's users a path that will not exist for them.
  private      links to repositories that are not public: a 404 for every reader outside the org.
  ascii        AGENTS.md's rule. GUIDE.md is fetched by arbitrary clients and SKILL.md read by
               arbitrary hosts, so non-ASCII punctuation buys nothing and renders as '???' somewhere.
  links        relative markdown links that resolve to a file that exists.
  scripts      every `*.py` a document names exists, under scripts/ or as a known external.
  json         every .json parses.
  python       every .py compiles.
  layout       a tool directory is self-contained (AGENTS.md), and the root stays small.

Exit code 0 when everything passes, 1 otherwise. A finding is printed as `path:line  check  detail`.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paths and hosts that must never reach a public tree. The lab's own filesystem is the common one:
# it is harmless to read but useless to a user, and it says which machine wrote the file.
SECRETS = [
    (r"/bce/[A-Za-z0-9_./-]+", "an internal filesystem path"),
    (r"/home/[a-z][a-z0-9_]{2,}/", "a home directory"),
    # One entry per prefix length. A single alternation of '192.168' and '10' cannot work: the
    # first needs two more octets and the second three, and sharing one tail silently matched
    # neither 192.168.101.31 nor anything else useful.
    (r"\b192\.168\.\d{1,3}\.\d{1,3}\b", "a private IPv4 address"),
    (r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "a private IPv4 address"),
    (r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b", "a private IPv4 address"),
    (r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*\S{1,24}", "a credential"),
    (r"(?i)\b(?:bolt|neo4j|postgres(?:ql)?|mysql|redis)://[^\s`\"']*:[^\s`\"'@]+@", "a URI with a password"),
    (r"\bghp_[A-Za-z0-9]{16,}\b", "a GitHub token"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "a private key"),
]

# Repositories a reader outside the organisation cannot open. Keep this list honest: a repository
# that becomes public should come off it, and `ssaf` itself has to be public for the guide's raw URL
# to resolve at all.
PRIVATE_REPOS = ["SSAF-T_web"]

# Scripts a document may name without this repository carrying them.
EXTERNAL_PY = {"helper.py", "app.py", "cellman_kg_mcp.py", "setup.py", "slice_spatialdata.py"}

SKIP_DIRS = {".git", "__pycache__", ".ruff_cache", ".pytest_cache", "node_modules"}
TEXT_SUFFIX = {".md", ".py", ".json", ".txt", ".toml", ".yaml", ".yml", ".cfg", ".sh"}


def walk(base: Path):
    for p in sorted(base.rglob("*")):
        if any(d in SKIP_DIRS for d in p.parts):
            continue
        if p.is_file():
            yield p


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def check(base: Path) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []

    def add(p, line, kind, detail):
        found.append((f"{rel(p)}:{line}" if line else rel(p), kind, detail))

    md_files, py_files, json_files = [], [], []
    for p in walk(base):
        if p.suffix == ".md":
            md_files.append(p)
        elif p.suffix == ".py":
            py_files.append(p)
        elif p.suffix == ".json":
            json_files.append(p)
        if p.suffix not in TEXT_SUFFIX:
            continue

        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            add(p, 0, "ascii", "not valid UTF-8")
            continue
        for n, line in enumerate(text.splitlines(), 1):
            # This script's own patterns are what it is looking for, so it exempts itself.
            if p.resolve() != Path(__file__).resolve():
                for pat, what in SECRETS:
                    m = re.search(pat, line)
                    if m:
                        add(p, n, "secrets", f"{what}: {m.group(0)[:70]}")
                for repo in PRIVATE_REPOS:
                    if repo in line:
                        add(p, n, "private", f"links a private repository: {repo}")
            bad = [c for c in line if ord(c) > 127]
            if bad:
                add(p, n, "ascii", "non-ASCII: " + " ".join(f"U+{ord(c):04X} {c!r}" for c in bad[:4]))

    for p in md_files:
        for label, target in re.findall(r"\[([^\]]+)\]\((?!https?:|mailto:)([^)#]+)(?:#[^)]*)?\)",
                                        p.read_text()):
            if not (p.parent / target).exists():
                add(p, 0, "links", f"[{label}] -> {target} does not exist")
        have = {q.name for q in (ROOT / "ssaf-t" / "scripts").glob("*.py")} | EXTERNAL_PY \
            | {q.name for q in walk(ROOT) if q.suffix == ".py"}
        for name in sorted(set(re.findall(r"\b([a-z_]+\.py)\b", p.read_text()))):
            if name not in have:
                add(p, 0, "scripts", f"names {name}, which this repository does not carry")

    for p in json_files:
        try:
            json.loads(p.read_text())
        except ValueError as e:
            add(p, 0, "json", f"does not parse: {e}")

    for p in py_files:
        try:
            ast.parse(p.read_text(), filename=str(p))
        except SyntaxError as e:
            add(p, e.lineno or 0, "python", f"does not parse: {e.msg}")

    # Layout, only when checking the whole repository.
    if base == ROOT:
        allowed_root = {"README.md", "AGENTS.md", "LICENSE", ".gitignore"}
        for p in ROOT.iterdir():
            if p.is_file() and p.name not in allowed_root:
                add(p, 0, "layout", "an unexpected file at the repository root, which every sparse "
                                    "checkout pulls down")
        for tool in sorted(d for d in ROOT.iterdir()
                           if d.is_dir() and d.name not in SKIP_DIRS
                           and d.name not in (".claude-plugin", "tools")):
            for q in walk(tool):
                if q.suffix != ".py":
                    continue
                for other in sorted(d.name for d in ROOT.iterdir()
                                    if d.is_dir() and d.name != tool.name
                                    and d.name not in SKIP_DIRS):
                    if re.search(rf"\.\./{re.escape(other)}/", q.read_text()):
                        add(q, 0, "layout", f"reads out of {other}/; a tool directory has to stand "
                                            f"alone, because a user checks out one of them")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=None, help="a subdirectory (default: the repository)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    base = (ROOT / a.path).resolve() if a.path else ROOT
    if not base.exists():
        raise SystemExit(f"{base} does not exist")

    found = check(base)
    if a.json:
        print(json.dumps({"ok": not found, "base": rel(base),
                          "findings": [{"where": w, "check": c, "detail": d} for w, c, d in found]},
                         indent=1))
    elif found:
        width = max(len(w) for w, _, _ in found)
        for where, kind, detail in found:
            print(f"{where.ljust(width)}  {kind:<8} {detail}")
        kinds = sorted({c for _, c, _ in found})
        print(f"\n{len(found)} finding(s) in {rel(base)}: {', '.join(kinds)}", file=sys.stderr)
    else:
        print(f"{rel(base)}: clean -- no secrets, no private links, ASCII only, links and scripts "
              f"resolve, JSON and Python parse")
    raise SystemExit(1 if found else 0)


if __name__ == "__main__":
    main()
