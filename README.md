# SSAF agent skills

Agent skills that run the SSAF family of tools for you. Each tool has its own self-contained
directory here: the guide prompt a user's LLM reads, the bootstrap that installs the tool, and the
skill that drives it.

| directory | tool | what the skill does |
|---|---|---|
| [`ssaf-t/`](ssaf-t/) | [SSAF-T](https://github.com/pnucolab/SSAF-T) | runs the segmentation-free spatial cell-type mapping pipeline end to end on a Xenium, MERSCOPE, CosMx, Visium HD or Stereo-seq dataset, with CeLLMan annotation in the middle |

## Getting one of them

Check out only the directory you need -- the repository holds every tool's skills, and you do not
want the rest of them:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/pnucolab/ssaf.git
cd ssaf
git sparse-checkout set ssaf-t
```

Then follow that directory's `GUIDE.md`. `git pull` updates it.

On Claude Code the same skills install as a plugin:

```text
/plugin marketplace add https://github.com/pnucolab/ssaf
/plugin install ssaf-t@ssaf
```

That registers the skill files and nothing more. Every tool here also needs a Python environment and
its own source tree, which a plugin cannot build, so the tool's `bootstrap.py` still has to run --
`GUIDE.md` says when.

## Adding a tool

One directory, `ssaf-<tool>/`, plus one entry in
[`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json). The directory holds at least:

```text
GUIDE.md                    what a user's LLM reads and follows; the entry point
README.md                   what a developer needs
bootstrap.py                installs the tool and registers the skill with the LLM host
.claude-plugin/plugin.json  the skills this plugin ships
skills/<name>/SKILL.md
```

[`AGENTS.md`](AGENTS.md) has the rules that keep this working -- self-contained tool directories, a
small root, home-directory install targets, and `GUIDE.md`'s path as a published contract.
