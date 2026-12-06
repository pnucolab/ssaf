#!/usr/bin/env python3
"""Start the CeLLMan annotation of a run's units as a separate, headless caller session.

Standard library only: run it with any python3.

    launch_cellman.py --config RUN_DIR/run.json [--prefix DIR] [--host claude|codex]
                      [--model M] [--dry-run]

Why a separate session: the annotation runs for hours and the SSAF-T orchestrator is talking to
someone. Holding that conversation open for the whole run, with the ensemble's logs going through
it, is the cost this avoids -- not a limit on nesting, since an agent can spawn further agents.
This starts a headless caller, whose only job is to spawn one annotation agent per dataset and wait.

Where a headless session cannot run at all -- an execution VM or container whose CLI has never been
logged in, the credentials being on the user's own machine -- this script refuses before it starts
anything and says so, and the orchestrator does the annotation in its own session instead. See
FALLBACK below.

**The prompt names no agent, on purpose.** `/annotate-mode` means `annotate-lead`, which spawns three
`annotate-expert` judges and adjudicates them per cell type. Naming an agent in the prompt overrides
that and silently turns the ensemble off -- which is what the previous version of this script did, so
every run it ever made was a single judgment. A single judgment is asked for with
`annotate.replicates: 1` in run.json, and it is then stated in the prompt as `replicates : 1`.

Writes RUN_DIR/cellman/:
  prompt.md      the prompt the caller was given, for the record
  caller.jsonl   the session's event stream (claude: stream-json; codex: --json)
  caller.pid     while it runs
  questions/ answers/   the relay (relay.py)

and marks 'annotate' running for every unit in state.json. status.py reports completion: a unit is
done once its annotation_out/ holds an *_annotated.h5ad and celltype_markers.yaml.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_config as mc    # noqa: E402  -- the run directory's layout, defined once
from host_runtime import codex_command, codex_paths, in_codex

HERE = Path(__file__).resolve().parent

AUTONOMY = """
## Where CeLLMan is

The helper is {helper}. Use that path, and give it to every agent you spawn. Do NOT search for it:
the data directories hold millions of files and a `find` over them does not finish.

## You are headless, and you hold your turn open

**Spawn every agent with `run_in_background: false`.** Agents run in the background by default, and a
background agent does not hold your turn open: the session would end with the agent still working,
the runtime would kill it minutes later, and the dataset would fail with nothing written. Your turn
must not end until the agent has returned its result. Do not spawn and report "the agent is running",
do not poll a background task, and do not end your turn early. One turn: spawn in the foreground,
wait, report what came back.

## Asking, when you are genuinely blocked

Nobody reads this session, but a relay reaches the person who started the run:

    python3 {relay} ask  --dir {cdir} --id <short-id> --text "<the question>" [--options '["a","b"]']
    python3 {relay} wait --dir {cdir} --id <short-id>

`ask` blocks for up to nine minutes and prints the answer. Exit code 3 with `{{"waiting": true}}`
means it has not come yet -- call `wait` again, as often as it takes. A person may take hours; keep
waiting rather than deciding for them.

Write every question and every option in English, and never put an emoji in one -- a relayed
question is shown to the person as you wrote it.

Use it for a decision the evidence cannot settle, and above all for **which knowledge-graph module to
annotate against** when the tissue is ambiguous. Guessing a module silently produces an annotation
that looks finished and is wrong, and nobody finds out.

Everything else is yours to decide. Where annotate-mode would otherwise consult the user -- what to do
with the result after finalize, whether to explore something further -- take the best-supported option
on the evidence, say in one line what you chose and why, and carry on. Finalize the annotation as it
stands: no optional extra exploration rounds, no recovery passes, no relabelling beyond the method's
own rules. STOP only if the input itself is unusable (a missing h5ad, no module for the tissue at
all) and report that as FAILED.

## When you finish

End with one line per dataset:
    DONE <input h5ad> -> <annotated h5ad>
or, for one that stopped:
    FAILED <input h5ad>: <reason>
"""


def unit_names(run_dir: Path) -> list[str]:
    st = run_dir / "state.json"
    units = json.loads(st.read_text()).get("unit_list") if st.exists() else None
    return units or ["sample"]


def find_helper(prefix: Path, override: Path | None) -> Path:
    """CeLLMan's helper, from the installation record. It lives inside the SSAF-T checkout, as the
    submodule bootstrap.py pinned, so there is exactly one of it."""
    if override:
        return override.resolve()
    record = prefix / "install.json"
    if not record.exists():
        raise SystemExit(json.dumps({"ok": False, "error": f"no {record}; run bootstrap.py first, or "
                                                           f"pass --helper"}))
    helper = Path(json.loads(record.read_text())["source"]) / "CeLLMan" / "scripts" / "helper.py"
    if not helper.exists():
        raise SystemExit(json.dumps({"ok": False, "error": f"{helper} is missing; run bootstrap.py to "
                                                           f"restore the CeLLMan submodule"}))
    return helper


IN_SESSION = """
## Where CeLLMan is

The helper is {helper}. Use that path, and give it to every agent you spawn. Do NOT search for it:
the data directories hold millions of files and a `find` over them does not finish.

## This is NOT a headless session

You are running inside the conversation with the person who started this run, because this machine
could not start a separate one. Two things follow.

**Spawn every agent with `run_in_background: false`** and do not end your turn until it has
returned. A background agent does not hold the turn open, and the dataset would fail with nothing
written.

**There is no relay here -- ask the person.** Do not write to questions/ and do not wait on
answers/: nothing polls them in this mode, and the one human who could answer is reading what you
write. Ask them directly, in English, and carry on with their answer.
"""


CODEX_WAIT = """
Use Codex's agent spawn and wait tools. Wait for every agent to finish before ending your turn.
For the caller's two read-only KG lookups, use helper.py modules and resolve-module with the
provided environment's Python. Native MCP tools may require interactive approval even when
approval_policy is never; this headless session cannot supply it. The CLI helper is the skill's
supported equivalent. Pass the resolved server URL and module to the lead and its judges.
Keep the lead and its judges alive across rounds; send follow-up work to the same judges.
Do not use Claude's run_in_background argument. Respect the available concurrency limit: queue
datasets as needed so each lead has room for its judges. Agent names come from their TOML name
fields: annotate_lead and annotate_expert. If a custom type is unavailable, read the corresponding
agent instructions and pass them to a generic agent; keep the same ownership and judging method.
"""


def host_instructions(text: str, host: str) -> str:
    if host != "codex":
        return text
    start = text.index("**Spawn every agent with")
    end = text.index("\n\n", start)
    return text[:start] + CODEX_WAIT.strip() + text[end:]


def build_prompt(cfg: dict, run_dir: Path, host: str, helper: Path, units: list[str],
                 in_session: bool = False) -> str:
    ann = cfg["annotate"]
    ref = ann.get("reference_h5ad")
    skill = "annotate-reference-mode" if ref else "annotate-mode"
    head = ("/" if host == "claude" else "$") + skill + " "
    tissue = f"{cfg['species']}, {cfg['organ']}" + (f", {cfg['condition']}"
                                                    if cfg.get("condition") not in (None, "normal") else "")
    venv = str(Path(cfg["python"]).parent.parent)
    note = [f"input anchors are an SSAF-T spatial vector field ({cfg['platform']}, "
            f"{cfg['dimension']}D), normalised and log1p-transformed"]
    if cfg.get("gpu_device"):
        note.append(f"use GPU {cfg['gpu_device']}")
    if ann.get("note"):
        note.append(ann["note"])

    def cls(u):
        return mc.cls_h5ad(cfg, u)

    lines = []
    if len(units) == 1:
        u = units[0]
        lines += [f"{head}Annotate the h5ad file below.", "",
                  f"- input          : {cls(u)}",
                  f"- tissue         : {tissue}",
                  f"- virtual env    : {venv}",
                  f"- cluster column : leiden",
                  f"- out            : {mc.udir(cfg, u) / 'annotation_out'}"]
    else:
        lines += [f"{head}Annotate the h5ad files below.",
                  "Run each dataset as an INDEPENDENT agent IN PARALLEL -- one agent per dataset, each",
                  "with its OWN out directory.",
                  "Do NOT annotate, read any out directory, or run helper.py yourself -- only spawn the",
                  "agents and wait for their results; each out directory belongs to its agent alone.",
                  "Settle the knowledge-graph module for EVERY dataset first -- ask ONCE, through the",
                  "relay, about all the tissues that need confirmation -- and only then start them all.",
                  "", "Datasets:"]
        for i, u in enumerate(units, 1):
            lines += [f"  [{i}] input  : {cls(u)}",
                      f"      tissue : {tissue}",
                      f"      out    : {mc.udir(cfg, u) / 'annotation_out'}"]
        lines += ["", "Common:",
                  f"- virtual env    : {venv}",
                  "- cluster column : leiden"]

    if ann.get("disease"):
        lines.append(f"- disease        : {ann['disease']}")
    if ref:
        lines += [f"- reference h5ad   : {ref}",
                  f"- reference column : {ann.get('reference_column')}",
                  f"- reference scope  : {ann.get('reference_scope', 'strict')}"]
    # Said only when it is not the default. The default IS the ensemble, and the way to keep it is to
    # say nothing about agents at all.
    if int(ann.get("replicates", 3)) != 3:
        lines.append(f"- replicates     : {int(ann['replicates'])}")
    lines.append(f"- note           : {'; '.join(note)}")
    if in_session:
        # The skill invocation is dropped: in this mode the caller IS the session reading this, and
        # it either spawns annotate-lead or follows the agent's own instructions.
        lines[0] = lines[0][len(head):]
        return "\n".join(lines) + "\n" + host_instructions(IN_SESSION, host).format(helper=helper)
    return "\n".join(lines) + "\n" + host_instructions(AUTONOMY, host).format(
        helper=helper, relay=HERE / "relay.py", cdir=run_dir / "cellman")


FALLBACK = (
    "Do the annotation in your own session instead: spawn the `annotate-lead` agent in the "
    "FOREGROUND with the prompt from `launch_cellman.py --in-session` (not --dry-run, whose "
    "prompt tells its reader to put questions through a relay nobody is watching), wait for it, "
    "then carry on. This is the same work by the same agent -- what is "
    "missing here is only a second session to run it in, so nothing about the annotation changes. "
    "Tell the user that the run is happening in this conversation and will take a while, and that "
    "its questions will come to them directly rather than through the relay."
)


def resolve_host(explicit: str | None, cfg: dict, prefix: Path) -> tuple[str, str]:
    """Which agent CLI runs the annotation, and what said so.

    run.json carries null unless the user chose one, because a configuration file written on one
    machine cannot know what is installed on this one. The install record is asked next -- it names
    the host the skills were actually wired for, which is the host whose session can load them --
    and only then this process's own environment. The order matters: a wrong answer here starts a
    CLI that is not there, or one whose config directory holds none of the skills.

    `bootstrap.detect_host` is the authority on the environment tests; this repeats only the two
    that cost nothing, and falls back to claude exactly as it does."""
    if explicit:
        return explicit, "--host"
    chosen = (cfg.get("annotate") or {}).get("host")
    if chosen:
        return chosen, "run.json"
    try:
        info = json.loads((prefix / "install.json").read_text())
    except (OSError, ValueError):
        info = {}
    recorded = info.get("host") or (info.get("wiring") or {}).get("host")
    if recorded:
        return recorded, "install.json"
    if os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude", "CLAUDECODE"
    if in_codex():
        return "codex", "this session is Codex"
    if shutil.which("codex") and not shutil.which("claude"):
        return "codex", "codex is on PATH and claude is not"
    return "claude", "nothing identified the host"


def skill_dir(host: str) -> Path:
    """Where the headless session will look for its skills.

    The session inherits this process's environment, so the config directory it reads is the one
    named here -- not necessarily ~/.claude. A host application may redirect it (Qoka points every
    Claude it starts at ~/.qoka/claude)."""
    if host == "claude":
        cfg = os.environ.get("CLAUDE_CONFIG_DIR")
        return (Path(cfg).expanduser() if cfg else Path.home() / ".claude") / "skills"
    return codex_paths()[0]


def headless_works(exe: str, host: str, run_dir: Path | None = None,
                   model: str | None = None) -> tuple[bool, str]:
    """Can this machine actually run a headless session? Asks it to, which is the only honest test.

    Checked rather than assumed because the failure it catches is silent: the launch succeeds, the
    session dies on a login prompt, and nothing downstream notices."""
    cmd = ([exe, "-p", "Reply with exactly: READY", "--output-format", "text"] if host == "claude"
           else codex_command(exe, run_dir or Path.cwd(), "Reply with exactly: READY",
                              model=model, json_output=False))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False, "the probe session did not answer within 180 s"
    except OSError as e:
        return False, f"{type(e).__name__}: {e}"
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 and "READY" in (r.stdout or ""):
        return True, "READY"
    # Startup warnings often come AFTER the real API/auth error. Keep error records ahead of
    # the log tail, otherwise an unsupported model looks like a harmless file-watcher warning.
    errors = [line for line in out.splitlines()
              if any(w in line.lower() for w in ("error", "unauthorized", "not supported", "requires a newer"))]
    detail = "\n".join(errors) if errors else out.strip()
    return False, f"exit {r.returncode}: {detail[-4000:]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--prefix", type=Path, default=Path.home() / ".ssaf-t",
                    help="where bootstrap.py installed (default: ~/.ssaf-t)")
    ap.add_argument("--helper", type=Path, default=None, help="CeLLMan scripts/helper.py, if not the "
                                                              "one the installation records")
    ap.add_argument("--host", choices=["claude", "codex"], default=None)
    ap.add_argument("--in-session", action="store_true",
                    help="print the prompt for running the annotation in the calling session "
                         "instead of a headless one, and start nothing")
    ap.add_argument("--no-probe", action="store_true",
                    help="skip the check that a headless session can actually start here")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and the command, start nothing")
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    run_dir = Path(cfg["run_dir"])
    host, host_why = resolve_host(a.host, cfg, a.prefix.expanduser())
    cdir = run_dir / "cellman"
    (cdir / "questions").mkdir(parents=True, exist_ok=True)
    (cdir / "answers").mkdir(parents=True, exist_ok=True)

    units = unit_names(run_dir)
    missing = [u for u in units if not mc.cls_h5ad(cfg, u).exists()]
    if missing:
        raise SystemExit(json.dumps({"ok": False, "error": f"clustering output missing for {missing}"}))

    pidf = cdir / "caller.pid"
    if pidf.exists():
        try:
            os.kill(int(pidf.read_text()), 0)
            raise SystemExit(json.dumps({"ok": False,
                                         "error": f"a caller is already running (pid {pidf.read_text()})"}))
        except (ProcessLookupError, ValueError):
            pass

    helper = find_helper(a.prefix.expanduser(), a.helper)
    if a.in_session:
        # Just print the prompt for a caller that will run the annotation itself. Nothing is
        # started and no state is touched, so this is safe to call at any point.
        print(build_prompt(cfg, run_dir, host, helper, units, in_session=True))
        return
    prompt = build_prompt(cfg, run_dir, host, helper, units)
    if not a.dry_run:
        (cdir / "prompt.md").write_text(prompt)

    if host == "claude":
        # NOT just which("claude"): inside the Claude Code VS Code extension the binary belongs to
        # the extension and is never put on PATH -- the session exports its path instead. Asking
        # PATH alone fails to launch the annotation on a machine that is running Claude Code.
        exe = os.environ.get("CLAUDE_CODE_EXECPATH")
        exe = exe if exe and Path(exe).exists() else shutil.which("claude")
        if not exe:
            # A host application may keep its own CLI outside PATH. Qoka's sits beside the config
            # directory it sets CLAUDE_CONFIG_DIR to, so derive it from that rather than deciding
            # there is no Claude on a machine that is running one.
            cfg = os.environ.get("CLAUDE_CONFIG_DIR")
            for name in ("claude", "claude.exe") if cfg else ():
                cand = Path(cfg).expanduser().parent / "bin" / name
                if cand.exists():
                    exe = str(cand)
                    break
        # Agent spawns the lead; SendMessage is how the lead reaches its judges. Without SendMessage
        # the lead cannot run its ensemble at all.
        cmd = [exe or "claude", "-p", prompt, "--output-format", "stream-json", "--verbose",
               "--permission-mode", "acceptEdits",
               "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep,Agent,SendMessage,Skill,mcp__cellman-kg",
               "--add-dir", str(run_dir)]
        if a.model:
            cmd += ["--model", a.model]
    else:
        exe = shutil.which("codex")
        cmd = codex_command(exe or "codex", run_dir, prompt, model=a.model)
    if exe is None:
        raise SystemExit(json.dumps(
            {"ok": False, "error": f"the {host} executable was not found "
                                   f"(not on PATH, and no CLAUDE_CODE_EXECPATH)",
             "fallback": FALLBACK}))

    # The binary existing is not the same as a headless session being able to run. On a machine
    # where the CLI has never been logged in -- an execution VM or sandbox whose credentials live
    # on the host, which is the normal shape of a hosted runner -- `claude -p` exits immediately
    # asking to log in. Without this probe the launch "succeeds", state.json says annotate is
    # running, and the run sits there forever having done nothing: `status.py` does not even check
    # liveness for this stage. One cheap turn is worth that.
    # The prompt opens by invoking a skill. If that skill is not in the directory the session
    # will read, the session starts, reports "Unknown command", and exits in milliseconds -- and
    # the launch looks successful. A filesystem check costs nothing and catches exactly that;
    # it is the install being wired to the wrong config directory, not a problem with this run.
    sk = skill_dir(host) / ("annotate-reference-mode" if cfg["annotate"].get("reference_h5ad")
                            else "annotate-mode") / "SKILL.md"
    if not sk.is_file():
        raise SystemExit(json.dumps(
            {"ok": False, "error": f"the headless session would not find its skill: {sk} does not "
                                   f"exist",
             "detail": f"this host reads {skill_dir(host).parent}, and the annotation skill is not "
                       f"wired into it. The session would start and exit at once with 'Unknown "
                       f"command'.",
             "fix": "run bootstrap.py --rewire with the same --prefix and --host: it wires into the directory this host actually reads "
                    "(CLAUDE_CONFIG_DIR / CODEX_HOME when they are set). Do not symlink the skill "
                    "by hand -- the installer owns the wiring, and an install.json that disagrees "
                    "with the filesystem is the thing that caused this."}))

    if not a.no_probe and not a.dry_run:        # --dry-run starts nothing, so it costs nothing
        ok, detail = headless_works(exe, host, run_dir=run_dir, model=a.model)
        if not ok:
            raise SystemExit(json.dumps(
                {"ok": False, "error": f"{exe} cannot run a headless session here",
                 "detail": detail, "fallback": FALLBACK}))

    if a.dry_run:
        # By VALUE, not by position: the prompt is argv[2] for claude and the LAST argument for
        # codex, so hiding index 2 printed a codex command with its `-C` replaced by "<prompt>"
        # and the real prompt still in it -- a command that was never the one about to run.
        shown = ["<prompt>" if c == prompt else c for c in cmd]
        print(json.dumps({"ok": True, "dry_run": True, "host": host, "host_why": host_why,
                          "units": units, "helper": str(helper),
                          "replicates": cfg["annotate"].get("replicates", 3),
                          "cmd": shown}, indent=1))
        print("\n" + prompt)
        return

    env = dict(os.environ)
    # print mode ends the session 600 s after the turn ends if anything is still running in the
    # background; an annotation runs for hours, so wait however long it takes
    env["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] = "0"
    out = open(cdir / "caller.jsonl", "ab")
    proc = subprocess.Popen(cmd, cwd=run_dir, stdout=out, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    pidf.write_text(str(proc.pid))

    now = datetime.now().isoformat(timespec="seconds")
    state_p = run_dir / "state.json"
    with open(run_dir / ".state.lock", "w") as lock:     # shared with run_stage.py and status.py
        fcntl.flock(lock, fcntl.LOCK_EX)
        st = json.loads(state_p.read_text()) if state_p.exists() else {"units": {}}
        for u in units:
            st["units"].setdefault(u, {})["annotate"] = {
                "status": "running", "started": now, "pid": proc.pid,
                "log": str(cdir / "caller.jsonl"), "host": host}
        state_p.write_text(json.dumps(st, indent=1))
        fcntl.flock(lock, fcntl.LOCK_UN)

    print(json.dumps({"ok": True, "pid": proc.pid, "host": host, "units": units,
                      "replicates": cfg["annotate"].get("replicates", 3),
                      "log": str(cdir / "caller.jsonl"), "relay": str(cdir)}, indent=1))


if __name__ == "__main__":
    main()
