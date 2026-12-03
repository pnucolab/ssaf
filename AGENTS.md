# Repository instructions

Rules for anyone -- person or agent -- changing this repository. Rules specific to one tool live in
that tool's own `README.md`; these apply everywhere.

## Layout

- One directory per tool, named after the tool (`ssaf-t/`, not `ssaf-t-skills/`). Inside it:
  `GUIDE.md`, `README.md`, `bootstrap.py`, `.claude-plugin/plugin.json`, `skills/<name>/SKILL.md`,
  `scripts/`.
- **A tool directory is self-contained.** It must never read a file from another tool's directory or
  from a shared `_common/`, because a user checks out exactly one of them. Code worth sharing is
  copied, or split out as its own installable package -- nothing in between.
- **The repository root carries only what every checkout needs**: `README.md`, `AGENTS.md`,
  `LICENSE`, `.gitignore`, `.claude-plugin/marketplace.json`. A sparse checkout always pulls the
  root FILES down -- but not its subdirectories -- so the root stays small and anything for
  maintainers alone goes in `tools/`, which a user checking out one tool never receives. `tools/` is
  not a skill set and never will be.
- Adding a tool means one new directory and one new entry in `.claude-plugin/marketplace.json`.

## Published contracts

- `<tool>/GUIDE.md` is fetched by raw URL from a prompt published on that tool's own site. **Its path
  and filename cannot change.** Everything about how a run is set up changes inside the file, which
  is the whole reason the published prompt can stay a fixed four lines.
- The prompt's text is **not** kept in this repository. It belongs to the site that publishes it; a
  copy here that nothing reads would be a second thing to keep in step with no mechanism keeping it
  there. What this repository owes the site is the path.

## Installing a skill

- Claude Code: `~/.claude/skills/<name>` and `~/.claude/agents/<name>.md`.
- Codex and other agents-compatible hosts: `~/.agents/skills/<name>` and `~/.codex/agents/<name>.toml`.
- **Do not create repository-local `.claude/` or `.agents/` directories** to install into, unless
  someone explicitly asks for a repo-local test fixture. A tool's `bootstrap.py` installs to the
  home-directory locations above by default; `--scope project` is the opt-in exception.
- Host differences are absorbed by the install destination, not by the repository layout. There is no
  per-host copy of a skill, and no Codex equivalent of `plugin.json` to maintain.

## Two install paths, one set of files

`.claude-plugin/` registers the skill files with Claude Code. `bootstrap.py` builds the Python
environment, clones the tool, and registers its MCP servers -- which a plugin cannot do. They are not
alternatives: the plugin delivers the skill, and the skill's first step runs `bootstrap.py`. Both
point at the same directory, so there is nothing to keep in sync.

## Never vendor another repository's files

Fetch them at install time. Copying someone else's bundle in and promising to sync it is how the
first version of `ssaf-t` came to ship five empty files.

## Before publishing

```bash
python3 tools/check_publish.py            # the whole repository
python3 tools/check_publish.py ssaf-t     # one tool directory
```

Run it before any push that goes public, and read every finding rather than silencing it. It checks
what was being checked by hand while this repository was written -- which is the reason it exists, as
a leak or a dead link is caught by whoever happens to look, and nobody looks every time:

| check | what it would have caught |
|---|---|
| `secrets` | an absolute path into the lab's own filesystem, a home directory, a private IPv4 address, anything shaped like a credential |
| `private` | a link to a repository a reader outside the organisation cannot open, which is a 404 for them |
| `ascii` | the rule below |
| `links` | a relative markdown link to a file that is not there |
| `scripts` | a document naming a `*.py` this repository does not carry |
| `json` / `python` | a file that does not parse |
| `layout` | a stray file at the root, or a tool directory reading out of another one |

A `.gitignore` is not a way to keep something private. It makes a file absent, not hidden, and one
`git add -f` publishes it. Anything that must not be published lives outside this tree.

## Text

Files here are plain ASCII. `GUIDE.md` is fetched and rendered by arbitrary clients, and `SKILL.md`
by arbitrary hosts, so non-ASCII punctuation buys nothing and renders as `???` somewhere. Write `--`,
not an em dash.
