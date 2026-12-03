# ssaf-t

The agent skill that runs [SSAF-T](https://github.com/pnucolab/SSAF-T) end to end, and everything
needed to get it onto a user's machine. This directory is self-contained: a sparse checkout of it
alone is a working installation.

```text
GUIDE.md                    what a user's LLM fetches and follows; the entry point
README.md                   what a developer needs + the maintenance rules
bootstrap.py                environment, sources, host wiring, verification -- idempotent
.claude-plugin/plugin.json  the skills the ssaf-t plugin ships
skills/run-ssaft/           the orchestrator skill: SKILL.md + references/
scripts/                    the pipeline drivers the skill calls
```

## How a run reaches the skill

```text
the SSAF-T site's Getting started page
  publishes a four-line prompt whose only instruction is to fetch GUIDE.md
        ->  GUIDE.md, fetched by the user's LLM
        ->  bootstrap.py, which installs and wires everything
        ->  /run-ssaft, which asks the questions and runs the stages
```

Each layer is thinner than the one below it, and the published prompt is the thinnest: it names a URL
and nothing else, so it never has to be re-published. A Claude Code user may take the skill from the
plugin instead of the checkout (`/plugin install ssaf-t@ssaf`), which changes that first step and
nothing after it -- `bootstrap.py` still has to run.

Why the prompt's text is not kept here, and why `ssaf-t/GUIDE.md` cannot be renamed:
[`../AGENTS.md`](../AGENTS.md), "Published contracts".

## What bootstrap installs

It clones **SSAF-T with `--recurse-submodules`** and installs from that checkout. CeLLMan is the
submodule, so it arrives pinned to the commit SSAF-T was tested against. Nothing from CeLLMan is
copied into this repository, which is the whole point: the previous version of these skills vendored
a copy of CeLLMan's bundle, never synced it, and shipped five empty files.

Two consequences worth knowing:

- **The agents are whatever CeLLMan currently ships.** Annotation is a 3-judge ensemble because
  CeLLMan says so, not because anything here configures it. All four assets are wired --
  `annotate-mode`, `annotate-reference-mode`, `annotate-lead`, `annotate-expert` -- and the caller
  prompt names no agent, which is what keeps the ensemble on.
- **CeLLMan's `requirements.txt` is not applied on top of SSAF-T's.** It pins `pynndescent<0.6`
  while SSAF-T's verified GPU lock pins `==0.6.0`, so installing both in sequence silently
  downgrades part of the stack. `bootstrap.py` installs SSAF-T first and then only the CeLLMan
  imports that are genuinely absent, never a downgrade.

## Maintenance rules

The repository-wide rules are in [`../AGENTS.md`](../AGENTS.md). These are this tool's own, and each
one corresponds to a way the previous version of these skills rotted.

1. **Parameter values live in `scripts/questions.json`, once.** `SKILL.md` holds the rendering rules,
   not the values. The two drifted before and shipped a retired kernel as a user choice.
2. **Documentation links name a page, never an anchor.** Anchors do not survive a docs
   reorganisation; all 25 of the previous version's links were dead.
3. **The skill declares the `ssaft` version it drives, and asserts it at startup.** Otherwise an API
   move is found by a user, mid-run.
4. **Output names match the published notebooks** (`ssaft_sdata.zarr`, `ssaft_store`).
5. **The CeLLMan caller prompt names no agent.** Naming one turns the ensemble off.

## Development

```bash
python3 bootstrap.py --ssaft-source /path/to/local/SSAF-T --prefix /tmp/ssaf-t-dev --no-gpu
python3 bootstrap.py --check --prefix /tmp/ssaf-t-dev --json
```

`--copy` installs copies instead of symlinks. `--scope project --workdir DIR` keeps the wiring out of
the home directory, which is for a test fixture and little else.
