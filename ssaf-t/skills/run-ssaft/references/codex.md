# Codex execution

Use the same pipeline and question catalogue as on Claude Code. Only the host calls differ.

- Pass `--host codex` to bootstrap and annotation launch commands. Keep the chosen `--prefix`
  on bootstrap and launch calls. Set `annotate.host` to `codex` in this run's answers so an older
  Claude installation record cannot switch the annotation back to Claude.
- Invoke `$run-ssaft`, `$annotate-mode` or `$annotate-reference-mode`, not Claude slash commands.
  If a skill is not yet discoverable, read its SKILL.md directly. Do not reinstall for a missing
  shortcut. Missing installed files are repaired with `bootstrap.py --rewire` and checked again.
- Ask every required question with `request_user_input`, which renders the options as a list the
  user picks from by pressing a digit. Respect its question/option limits by splitting a round
  into consecutive calls without skipping or reordering questions. It is always available in Plan
  mode; in Default mode it is gated behind `[features] default_mode_request_user_input = true`,
  which `bootstrap.py --host codex` writes. Never enter Plan mode solely to reach it.
- **`--check` reports `choice_prompt`. On `not set`, run `--rewire --host codex` with the same
  `--prefix`, then carry on** -- it writes the flag, costs seconds and reinstalls nothing. Do this
  before asking the first round, not after. An install made before the flag existed never passes
  through the installer's wiring again, because the update path is `git pull` plus `--check`, so
  this is the only thing that turns the tool on for a machine that is otherwise healthy. The flag
  is read at startup, so say in one line that the clickable list arrives next session. On
  `disabled by the user`, leave it alone and use the written fallback below.
- The user can also turn it on for one session without any of this:
  `codex -c features.default_mode_request_user_input=true`. That is the quickest way to tell a
  missing flag apart from a Codex build too old to know the key -- an unknown key is only logged
  as a warning and otherwise ignored.
- **If the tool is genuinely absent**, write the round out -- but write it so it can be ANSWERED.
  Number the OPTIONS, not only the questions, and say how to reply. Asking the user to "answer by
  number" above a list of bullets gives them no number to send:

  ```text
  1. Map in 3D or 2D?
       1) 3D  (recommended)
       2) 2D
  2. Species and organ?
       1) mouse/kidney  (recommended)
       2) other -- reply `2.2 <species>/<organ>`
  Reply with one choice per question, in order -- `1 1 1 1` -- or `default` to take every
  recommendation. For an "other", give the value after the number as shown.
  ```

  Keep the question text, the option text and the order exactly as the resolver gave them; the
  numbering is the only thing added.
- For a long stage, retain the command's session ID and resume/wait that same session. Codex
  exec has no `run_in_background` flag. Keep the turn active while work is running; a final
  message does not arrange a future notification. Check status at a reasonable interval and
  bring relay questions to the user immediately. Never start duplicate stages or watchers.
- Spawn and wait with Codex's agent tools; there is no `run_in_background: false` argument.
  The CeLLMan TOML files declare `annotate_lead` and `annotate_expert` (underscores). Read
  `install.json.agent_md`, falling back to `wiring.agent_md`, to locate them. If custom types
  cannot be selected, pass the TOML's `developer_instructions` to generic agents. Preserve
  independent judges and exclusive ownership of each output directory. Queue datasets to fit
  the host's concurrency limit; do not silently reduce the requested replicate count.
- `launch_cellman.py` enables KG network access for its Codex child session only. It does not
  change the global sandbox policy. The headless child cannot obtain human approvals, so it uses
  `approval_policy="never"` inside the workspace sandbox. Managed permissions still apply. A network/authentication
  failure must be reported from the probe or caller log, not treated as a missing dataset.
  The headless caller uses the helper's read-only `modules` and `resolve-module` commands;
  native MCP tools can require interactive approval independently of shell sandbox settings.
  Interactive Codex sessions can still use the registered MCP server.
- If the probe says the configured model requires a newer Codex, update the CLI in a user-owned
  location and retry with that executable. Do not silently switch models or reinstall SSAF-T.
- A refinement uses the same host and network setting. The Codex headless command in SKILL.md
  names `annotate_lead`; read the annotation skill if a copied prompt uses a Claude slash name.

The installer supports the default user layout, a redirected `CODEX_HOME`, and opt-in
`--scope project --workdir DIR` fixtures. Project installs require a trusted project and a caller
launched inside that project's scope; prefer user scope for runs whose outputs live elsewhere.
