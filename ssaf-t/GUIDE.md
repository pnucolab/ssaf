<!--
  This file's URL is a published contract. The prompt on the SSAF-T site's Getting started page
  sends users to

      https://raw.githubusercontent.com/pnucolab/ssaf/main/ssaf-t/GUIDE.md

  so this path and this filename cannot move: a user who pasted that prompt last month still fetches
  this exact URL. Everything that needs to change about how a run is set up changes HERE, in the body
  below, precisely so that the published prompt never has to.
-->

# Guide: set up and run SSAF-T

> **Read the text of this page, not a summary of it.** If you fetched it with a tool that
> summarises what it reads, commands are missing from what you have -- one install was run from a
> summary that had dropped the `--check` and `--repair` paths entirely, so it reinstalled from
> scratch. Get the file itself and read that:
>
> ```bash
> curl -fsSL https://raw.githubusercontent.com/pnucolab/ssaf/main/ssaf-t/GUIDE.md
> ```

You are reading this because the user asked you to run SSAF-T on a dataset. Start with **First:
is this machine already set up?** below, then follow the four numbered steps in order. Do not
improvise around them: step 2 does the whole installation, and step 4 hands the run to a skill
that knows the pipeline far better than this page does.

That first section is not optional and it is not only for new machines. On one that already has
SSAF-T it is the whole of the update -- it pulls the skill, which is where fixes arrive. Jumping
straight to step 1 leaves the user running the skill as it was the day they installed it, however
long ago that was.

Write to the user in English, and keep commands, paths and file contents as written here. English
is the default: do not switch because the user wrote to you in another language, only because they
asked you to.

Never use an emoji, anywhere -- not in a message, a heading, or a status marker. This holds for
every step below and for the skill you hand the run to.

---

## First: is this machine already set up?

Select the host running this conversation, not whichever CLI happens to be installed. On Codex,
append `--host codex` to EVERY bootstrap command below, including `--check`, `--repair` and
`--rewire`. On Claude Code, use `--host claude`. Keep a non-default `--prefix` on every call too.
The installer also detects session identifiers, but an explicit host works in wrappers that hide
those identifiers.

Steps 1 and 2 are the installation, and on most runs it has already happened -- the user pastes the
same prompt for every dataset, and only the first one installs anything. One command tells you which
run this is:

```bash
cat ~/.ssaf-t/install.json
```

**If that file exists**, an install finished here. It records absolute paths -- `bootstrap`,
`python`, `scripts`, `skill_md` -- so you need neither a fresh clone nor a reinstall. Update the
checkout those paths point into, then verify:

```bash
git -C "$(dirname "$(dirname "<its "bootstrap" value>")")" pull --ff-only
python3 "<its "bootstrap" value>" --check
```

The `pull` is not optional and it is not the same thing as reinstalling. The skill and the stage
scripts are **symlinked** out of that checkout and read from it on every run, so a pull is how a
fix reaches this machine -- and skipping it leaves the user running whatever was current the day
they first installed, which is exactly how a bug that was fixed weeks ago bites someone again. It
costs a second and touches no package.

It updates the skill and the scripts; the SSAF-T package stays at the commit it was installed at,
which `--check` prints. Do not re-run the installer just to move it.

If the `pull` itself fails, do not reinstall and do not start repairing the checkout. A
`--ff-only` pull refuses for two ordinary reasons: there is no network right now, or someone edited
that checkout by hand so the branch has diverged. Neither is a reason to throw the environment
away. Go on to `--check`, and if that says the environment is fine, run the dataset on the code
already on disk -- then tell the user, in one line, that this machine is running the version it was
installed with and the pull could not update it, with the git error. They can fix the checkout when
they want to; it is not this run's problem.

On `INSTALLED`, **skip steps 1 and 2 and go straight to step 3.** That is the whole of a repeat
run's setup: three commands, a couple of seconds. Reinstalling "to be safe" costs minutes and
changes nothing the pull did not already.

If the `pull` reports that the skill files changed, say so in one line: the session you are in
may still hold previously loaded instructions. Re-read `skill_md` now and continue with the updated
instructions; stage scripts are read fresh on each invocation.

**If `--check` reports that packages differ from the verified lock**, that is the one problem with
its own quick fix -- a CPU-only install resolves package versions freely and can land on a
combination nobody has run. Run the repair it names and carry on; it takes seconds and reinstalls
nothing else:

```bash
python3 "<its "bootstrap" value>" --repair
```

Then go to step 3. Tell the user which packages moved, in one line. Do not reinstall from scratch
for this, and never hand them a `pip install` to paste -- the installer owns package versions, which
is the whole point of there being a lock.

**If `--check` reports an incomplete skill/agent bundle**, run the same bootstrap with `--rewire`
and the selected host, then `--check` again. This registers the existing environment with a new
host or repairs missing links without updating source or reinstalling any Python package.

**If the file does not exist**, or `--check` reports anything else, this is a first install or a
broken one: start at step 1. (A different `--prefix` on the original install puts the record
elsewhere; if the user mentions one, look there instead.)

---

## 1. Get the skill

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/pnucolab/ssaf.git
cd ssaf && git sparse-checkout set ssaf-t
```

This pulls only `ssaf-t/` -- the repository carries other tools' skills too and you do not need
them. If the directory is already there from an earlier run, `git pull` instead.

Clone it somewhere durable, not a temporary directory: step 2 reads `bootstrap.py` from this
checkout, and so does every later run.

> On Claude Code the user may instead install the plugin, which is the same files by the host's own
> mechanism:
>
> ```text
> /plugin marketplace add https://github.com/pnucolab/ssaf
> /plugin install ssaf-t@ssaf
> ```
>
> That registers the `run-ssaft` skill and nothing else. Step 2 is still required -- a plugin cannot
> build a CUDA environment, clone SSAF-T or register an MCP server -- so clone as above anyway, or
> run `bootstrap.py` from wherever the plugin put its files.

## 2. Install

You are here because there was no `install.json`, or `--check` found a problem with it.

```bash
python3 ssaf-t/bootstrap.py --dataset <the dataset path the user gave>
```

Any `python3` runs it; it uses the standard library only. It takes several minutes, almost all of it
downloading the GPU stack, so run it in the background and report progress rather than waiting
silently.

It creates a Python 3.11 environment, clones SSAF-T with its CeLLMan submodule, installs both,
registers the `run-ssaft` skill and CeLLMan's annotation skills and agents with your host, and
verifies the result. It is safe to re-run, and re-running is also how it updates -- but it is not
free: it re-fetches the source and rebuilds SSAF-T's compiled extension every time, minutes of work
on an install that was already fine. That is why the check above comes first. Run it again without `--check`
only to install, to repair what `--check` reported, or because the user asked to update.

If it exits non-zero it prints exactly one thing to fix -- a missing `uv`, an explicit `--gpu` on
a machine with no driver, a dataset path it cannot read. Tell the user that one thing, in English,
and stop. Do not try to install the pieces by hand, and do not work around a version conflict by
picking versions yourself: SSAF-T's results depend on the combination in `requirements-lock.txt`,
and an environment you assembled to get past an error is one whose output nobody has checked and
the user cannot reproduce. A failure you report is recoverable; a run on an unverified environment
looks like it worked.

A missing **build prerequisite** is a different thing from a package version, and the two are
yours to different degrees. `git`, `uv` and a C++ compiler are not in the lock and affect no
result -- without them nothing installs at all, but which one you end up with changes no number
in the output. Package versions are the opposite: they decide the output, which is why the lock
exists and why you never choose one.

So preflight hands you no command to relay for any of them. **A missing `git`, `uv` or C++
compiler is installed**, from conda-forge into `~/.ssaf-t/toolchain`, no root, nothing touched
outside the prefix. That path is verified on Linux x86_64, so let it run first rather than
reaching for something of your own.

**When it fails, the problem is yours, not the user's.** The script will have run out of what it
was taught -- an architecture it has no package name for, no network to conda-forge, a macOS with
no Command Line Tools -- and it says so, with a `facts` block: the platform and machine, which
compilers and package managers are actually on PATH, what it tried, and the tail of the log. Work
from those facts. Install a compiler however this machine allows, put it under the prefix rather
than in the system, prove it works by compiling something trivial with it, then re-run the script
with `CXX` set to it and carry on. Tell the user what you did in one line; do not stop and ask
them to run it for you.

### Where this has actually been run

Say which of these you are on if something goes wrong, because they are not equally proven.

| platform | state |
|---|---|
| Linux x86_64 | **verified end to end** -- install, every stage, both GPU and CPU paths |
| Linux aarch64 | the pinned set resolves (137 packages); nothing has been run on one |
| macOS arm64 | the pinned set resolves (137 packages); nothing has been run on one |
| macOS x86_64 | resolves on **macOS 14 or newer only**. Below that `opencv-python-headless` has no wheel for Intel and the install stops saying so -- it is not a bug to work around, and unpinning it is the one thing not to do |
| a host app with its own config dir (Qoka and the like) | the install follows `CLAUDE_CONFIG_DIR` / `CODEX_HOME`, checked against a simulated one |
| a host app that runs the agent and the code on **different** machines -- Qoka on Windows is one: the agent is on Windows, the code runs in a WSL distribution | **run, and it installs.** But it installs into the execution machine's home, and the agent cannot read that: inside WSL there is no `CLAUDE_CONFIG_DIR` to follow and no `claude` executable at all. The installer detects this and ends with a `SEPARATE AGENT AND EXECUTION MACHINE` block naming what to copy where. Do what it says -- see step 3 |
| a small VM (around 3 GB of RAM) | one install was **killed** part-way, during step 5, leaving no error of its own. There is no verified minimum; what is known is that this size has failed. Preflight now reports memory and free disk on every run and warns below 4 GB |

Nothing in that table is a reason not to try -- a platform that has not been run is not a platform
known to fail, and every failure above stops with its reason rather than producing a wrong number.

Two boundaries on that freedom, and they are the whole point of the distinction above. Solving a
build prerequisite never means touching `requirements-lock.txt`, and never means installing a
Python package to get past an error -- that is the other kind of problem, it does change results,
and it is not yours. And on macOS with no Command Line Tools the script will already have opened
Apple's installer dialog: if that is on screen, the user clicking Install is the fastest route and
there is no need to invent one.

Useful flags, only when the situation calls for one:

| flag | when |
|---|---|
| `--no-gpu` | **not normally needed.** With no flag the installer asks `nvidia-smi` itself and builds whichever stack fits, so pass this only to force a CPU-only environment on a machine that does have a GPU. Full datasets are impractically slow that way; say so. |
| `--prefix DIR` | the environment and the clone go somewhere other than `~/.ssaf-t` |
| `--ssaft-source DIR` | SSAF-T is already checked out locally and should be installed from there |
| `--check` | verify an existing installation without changing anything |
| `--rewire` | register an existing environment with the selected host without rebuilding packages |

## 3. Load the skill's instructions

Either way you get the same instructions; which one applies depends on whether the skill was on disk
before this session started.

**If `run-ssaft` is among the skills you can invoke** -- the usual case once the machine is set up,
and the case whenever step 2 said `INSTALLED` -- invoke it with the dataset path and nothing else:

```text
# Claude Code
/run-ssaft Run SSAF-T on <the dataset path>
# Codex
$run-ssaft Run SSAF-T on <the dataset path>
```

**If it is not** -- the usual case right after a first install -- read the skill file instead and
follow it. Step 2 printed its absolute path (`skill` on the `INSTALLED` line, or the `READY` block's
first entry), and `install.json` keeps it as `skill_md`. Take it from there rather than guessing:
it is `~/.claude/skills/run-ssaft/SKILL.md` only on Claude Code with no `CLAUDE_CONFIG_DIR`. On
codex it is `~/.agents/skills/` or `$CODEX_HOME/skills/`, and a host application redirects either.

**If the installer ended with a `SEPARATE AGENT AND EXECUTION MACHINE` block**, read the skill
file as above and then do what that block says as well. It means the host you are is not on the
machine the install went onto, which is what a host application with its own run environment looks
like from inside. The skill and the annotation agents are on disk in a config directory nothing you
run reads, so `/run-ssaft` will not appear in a later session either, and the annotation cannot
start a second session of its own. The block names the two directories and the fix is to copy their
contents into your own config directory; the skill's own fallback ladder covers the annotation
either way.

Hosts differ in when they refresh installed skills. Codex can detect new skills automatically;
other clients may need a new session. If the shortcut is unavailable, read `skill_md` directly
and continue in this session. The file contains the same procedure; a missing shortcut is not a
reason to stop or reinstall.

Whichever way you got there: the file names other files under `references/`, in that same directory.
Read each one when it tells you to. Read, do not skim -- it is the whole procedure, and improvising
it from this guide's summary will get the run wrong.

## 4. Hand the run over

From here those instructions are in charge. They inspect the dataset, ask the user every run decision
in a few rounds before anything starts, then run the stages, start the CeLLMan annotation in its own
session, and report the outputs.

Your job for the rest of the run is to pass questions and answers through faithfully. Do not answer a
question on the user's behalf, do not change a value they chose, and do not annotate anything
yourself.
