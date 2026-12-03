<!--
  This file's URL is a published contract. The prompt on the SSAF-T site's Getting started page
  sends users to

      https://raw.githubusercontent.com/pnucolab/ssaf/main/ssaf-t/GUIDE.md

  so this path and this filename cannot move: a user who pasted that prompt last month still fetches
  this exact URL. Everything that needs to change about how a run is set up changes HERE, in the body
  below, precisely so that the published prompt never has to.
-->

# Guide: set up and run SSAF-T

You are reading this because the user asked you to run SSAF-T on a dataset. Follow the four steps
below in order. Do not improvise around them: step 2 does the whole installation, and step 4 hands
the run to a skill that knows the pipeline far better than this page does.

Speak the user's own language in everything you say to them. Commands, paths and file contents stay
as written here.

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

```bash
python3 ssaf-t/bootstrap.py --dataset <the dataset path the user gave>
```

Any `python3` runs it; it uses the standard library only. It takes several minutes, almost all of it
downloading the GPU stack, so run it in the background and report progress rather than waiting
silently.

It creates a Python 3.11 environment, clones SSAF-T with its CeLLMan submodule, installs both,
registers the `run-ssaft` skill and CeLLMan's annotation skills and agents with your host, and
verifies the result. It is safe to re-run: that is also how it updates.

If it exits non-zero it prints exactly one thing to fix -- a missing `uv`, no NVIDIA driver, a
dataset path it cannot read. Tell the user that one thing in their language and stop. Do not try to
install the pieces by hand.

Useful flags, only when the situation calls for one:

| flag | when |
|---|---|
| `--no-gpu` | the host has no NVIDIA GPU. Full datasets are impractically slow this way; say so. |
| `--prefix DIR` | the environment and the clone go somewhere other than `~/.ssaf-t` |
| `--ssaft-source DIR` | SSAF-T is already checked out locally and should be installed from there |
| `--check` | verify an existing installation without changing anything |

## 3. Load the skill's instructions -- by reading the file

`bootstrap.py` ends with a `READY` block. It names the installed skill file, as an absolute path:

```text
  <home>/.claude/skills/run-ssaft/SKILL.md
```

**Read that file and follow it. Do it in this session, now.**

Do not look for `/run-ssaft` in your skill list and do not wait for it to appear. It will not appear:
a host freezes its skill registry when the session starts, and the skill was installed after that.
This is not a failure and it is not a reason to stop, send the user away, or ask them to restart --
the slash command is only a shortcut, and reading the file gives you the same instructions it would.

The file names other files under `references/`. They sit in that same directory; read each one when
the file tells you to, by the same absolute path. Read, do not skim: it is the whole procedure, and
improvising it from this guide's summary will get the run wrong.

(`/run-ssaft Run SSAF-T on <the dataset path>` does work in any LATER session, and that is the
shortcut to give the user for next time -- one line, at the end, not instead of running now.)

## 4. Hand the run over

From here those instructions are in charge. They inspect the dataset, ask the user every run decision
in a few rounds before anything starts, then run the stages, start the CeLLMan annotation in its own
session, and report the outputs.

Your job for the rest of the run is to pass questions and answers through faithfully. Do not answer a
question on the user's behalf, do not change a value they chose, and do not annotate anything
yourself.
